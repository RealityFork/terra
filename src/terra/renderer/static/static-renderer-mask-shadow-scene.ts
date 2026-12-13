import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { GltfTextureTransformDocument } from '../../gltf/materials/gltf-texture-transform.ts';
import { prepareViewerCsmMaskCasters, VIEWER_CSM_MASK_VERTEX_STRIDE } from '../../viewer/lighting/viewer-csm-mask-casters.ts';
import { createViewerCsmMaskDepthEncoder, type ViewerCsmMaskDepthEncoder,
  type ViewerCsmMaskTextureResolver } from '../../viewer/lighting/viewer-csm-mask-depth.ts';
import { createTerraStaticShadowCasters, type TerraStaticShadowCasterDraw,
  type TerraStaticShadowCasterRange, type TerraStaticShadowCasterResult } from './static-renderer-shadow-casters.ts';

export interface TerraStaticMaskShadowSceneInput {
  readonly gpuLifetime?: StaticRendererGpuLifetime;
  readonly scene: StaticSceneGLB;
  readonly document: GltfTextureTransformDocument;
  readonly opaqueDraws: readonly TerraStaticShadowCasterDraw[];
  readonly lightMatrixLayout: GPUBindGroupLayout;
  /** Views and samplers are borrowed from the active scene until disposal completes. */
  readonly resolveTexture: ViewerCsmMaskTextureResolver;
  /** Bounds each logical CPU preparation peak and GPU caster allocation. */
  readonly maxCasterBytes: number;
  readonly isCurrent: () => boolean;
}

export type TerraStaticMaskShadowSceneResult =
  | Readonly<{
      state: 'ready';
      opaqueVertexBuffer: GPUBuffer;
      opaqueVertexCount: number;
      opaqueDrawRanges: readonly TerraStaticShadowCasterRange[];
      center: readonly [number, number, number];
      radius: number;
      encodeMask(pass: GPURenderPassEncoder, lightMatrixBindGroup: GPUBindGroup): void;
      dispose(): Promise<void>;
    }>
  | Readonly<{ state: 'fallback'; reason: string }>;

function fallback(reason: string): TerraStaticMaskShadowSceneResult {
  return Object.freeze({ state: 'fallback', reason });
}

/**
 * Scene-owned alpha-tested directional caster data. The caller must provide
 * only selected OPAQUE draws, reject unsupported BLEND/deformations/overrides,
 * and retain all borrowed MASK textures through the returned disposal fence.
 */
export async function createTerraStaticMaskShadowScene(
  device: GPUDevice,
  input: TerraStaticMaskShadowSceneInput,
): Promise<TerraStaticMaskShadowSceneResult> {
  const gpuLifetime = input.gpuLifetime ?? createStaticRendererGpuLifetime(device);
  if (!input || !input.scene || !input.document || !Array.isArray(input.opaqueDraws) ||
      typeof input.resolveTexture !== 'function' || typeof input.isCurrent !== 'function' ||
      !input.lightMatrixLayout || !Number.isSafeInteger(input.maxCasterBytes) || input.maxCasterBytes < 1) {
    return fallback('invalid MASK shadow scene input');
  }
  let opaque: Extract<TerraStaticShadowCasterResult, { state: 'ready' }> | undefined;
  let dummy: GPUBuffer | undefined;
  let mask: ViewerCsmMaskDepthEncoder | undefined;
  let committed = false;
  const release = async () => {
    await gpuLifetime.waitForSafeGpuRetirement();
    try { mask?.dispose(); } catch { /* Continue independent cleanup. */ }
    try { dummy?.destroy(); } catch { /* Device may already be lost. */ }
    try { await opaque?.dispose(); } catch { /* Continue independent cleanup. */ }
  };
  try {
    const alignment = device.limits.minUniformBufferOffsetAlignment;
    if (!Number.isSafeInteger(alignment) || alignment < 1) throw new Error('invalid MASK uniform alignment');
    const uniformStride = Math.ceil(64 / alignment) * alignment;
    const byMesh = new Map<number, typeof input.scene.primitives[number][]>();
    for (const primitive of input.scene.primitives) {
      const entries = byMesh.get(primitive.meshIndex) ?? [];
      entries.push(primitive);
      byMesh.set(primitive.meshIndex, entries);
    }
    let maskVertices = 0, maskDraws = 0, maskUvBytes = 0;
    for (const instance of input.scene.scene.meshInstances) {
      for (const primitive of byMesh.get(instance.meshIndex) ?? []) {
        const material = primitive.materialIndex === undefined ? undefined : input.scene.materials[primitive.materialIndex];
        if (material?.alphaMode !== 'MASK') continue;
        maskVertices += primitive.indices.length;
        maskUvBytes += primitive.positions.length / 3 * 8;
        maskDraws += 1;
      }
    }
    if (!Number.isSafeInteger(maskVertices) || !Number.isSafeInteger(maskUvBytes) ||
        !Number.isSafeInteger(maskDraws) || maskDraws < 1 || maskDraws > 4096) {
      return fallback('MASK draw count or geometry is unsupported');
    }
    let opaqueBytes = 0, largestOpaqueBytes = 0;
    for (const draw of input.opaqueDraws) {
      const bytes = draw.primitive.indices.length * 12;
      opaqueBytes += bytes;
      largestOpaqueBytes = Math.max(largestOpaqueBytes, bytes);
    }
    const maskBytes = maskVertices * VIEWER_CSM_MASK_VERTEX_STRIDE;
    const uniformBytes = maskDraws * uniformStride;
    const cpuBytes = opaqueBytes + largestOpaqueBytes + maskBytes * 2 + maskUvBytes + uniformBytes;
    const gpuBytes = Math.max(4, opaqueBytes) + maskBytes + uniformBytes;
    if (![opaqueBytes, maskBytes, uniformBytes, cpuBytes, gpuBytes].every(Number.isSafeInteger) ||
        cpuBytes > input.maxCasterBytes || gpuBytes > input.maxCasterBytes ||
        Math.max(4, opaqueBytes, maskBytes, uniformBytes) > device.limits.maxBufferSize) {
      return fallback('MASK shadow caster CPU, GPU or device budget exceeded');
    }
    if (!input.isCurrent()) return fallback('stale MASK shadow scene');
    const prepared = prepareViewerCsmMaskCasters(input.scene, input.document);
    if (prepared.draws.length !== maskDraws || prepared.vertexCount !== maskVertices) {
      return fallback('MASK caster mapping changed during preparation');
    }
    if (input.opaqueDraws.length) {
      const result = await createTerraStaticShadowCasters(device, {
        draws: input.opaqueDraws, maxCpuBytes: input.maxCasterBytes, maxGpuBytes: input.maxCasterBytes,
        isCurrent: input.isCurrent, gpuLifetime,
      });
      if (result.state !== 'ready') return fallback(result.reason);
      opaque = result;
    } else {
      dummy = device.createBuffer({ label: 'Terra static empty opaque shadow casters', size: 4,
        usage: GPUBufferUsage.VERTEX });
    }
    if (!input.isCurrent()) return fallback('stale MASK shadow scene');
    mask = await createViewerCsmMaskDepthEncoder(device, input.lightMatrixLayout, prepared, input.resolveTexture, { respectSidedness: true });
    if (!input.isCurrent()) return fallback('stale MASK shadow scene');
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    if (opaque) {
      for (let axis = 0; axis < 3; axis += 1) {
        min[axis] = opaque.center[axis]! - opaque.radius;
        max[axis] = opaque.center[axis]! + opaque.radius;
      }
    }
    for (let index = 0; index < prepared.vertices.length; index += 6) {
      for (let axis = 0; axis < 3; axis += 1) {
        const value = prepared.vertices[index + axis]!;
        min[axis] = Math.min(min[axis]!, value);
        max[axis] = Math.max(max[axis]!, value);
      }
    }
    const center = min.map((value, axis) => (value + max[axis]!) / 2) as [number, number, number];
    const radius = Math.hypot(max[0]! - min[0]!, max[1]! - min[1]!, max[2]! - min[2]!) / 2;
    if (!Number.isFinite(radius) || radius <= 0) return fallback('MASK shadow bounds are invalid');
    const ownedMask = mask;
    const vertexBuffer = opaque?.vertexBuffer ?? dummy!;
    let disposal: Promise<void> | undefined;
    committed = true;
    return Object.freeze({
      state: 'ready', opaqueVertexBuffer: vertexBuffer, opaqueVertexCount: opaque?.vertexCount ?? 0,
      opaqueDrawRanges: opaque?.drawRanges ?? Object.freeze([]),
      center: Object.freeze(center), radius,
      encodeMask(pass: GPURenderPassEncoder, group: GPUBindGroup) { ownedMask.encode(pass, group); },
      dispose() { return disposal ??= release(); },
    });
  } catch (error) {
    return fallback(error instanceof Error ? error.message : String(error));
  } finally {
    if (!committed) await release();
  }
}
