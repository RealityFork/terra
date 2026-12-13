import { maxSurfaceCoverTriangles } from '../../geometry/mesh-surface-cover-bound.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../../gltf/gltf-attribute-aware-lod-adapter.ts';
import { usesExtendedDirectMaterial } from './static-renderer-frame-input.ts';
import { popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import type { StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import { primitiveBounds } from './static-renderer-picking.ts';
import type { ActiveScene, DrawPrimitive } from './static-renderer-state.ts';
import { assessViewerAttributeAwareLodEligibility } from '../../viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { viewerAttributeAwareLodTargets } from '../../viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import {
  ViewerAttributeAwareLodWorkerUnsupportedTopologyError,
  estimateViewerAttributeAwareLodWorkerReservationBytes,
} from '../../viewer/geometry/viewer-attribute-aware-lod-worker.ts';

import { mixedGeometryKey, type MixedLodCache } from './static-renderer-mixed-lod-cache.ts';

export const mixedLodMaxLevels = 5;

export interface MixedLodLevel {
  readonly vertex: GPUBuffer;
  readonly index: GPUBuffer;
  readonly uv1Vertex?: GPUBuffer;
  readonly indexCount: number;
  readonly indexFormat: GPUIndexFormat;
  readonly objectSpaceErrorBound: number;
}

export interface MixedLodGeometry {
  readonly levels: readonly MixedLodLevel[];
  readonly bounds: readonly number[];
}

// Indexed procedural meshes may duplicate an entire vertex at a longitude or face boundary.
// Weld only identical position and attribute tuples in the worker input. The source draw keeps its original buffers.
function weldLodInput(input: ReturnType<typeof adaptStaticPrimitiveForAttributeAwareLod>) {
  const count = input.positions.length / 3;
  const streams = [input.positions, ...Object.values(input.attributes)];
  const widths = streams.map(stream => stream.length / count);
  const keys = new Map<string, number>();
  const representatives: number[] = [];
  const remap = new Uint32Array(count);
  for (let vertex = 0; vertex < count; vertex++) {
    const key = streams.map((stream, i) => stream.subarray(vertex * widths[i]!, (vertex + 1) * widths[i]!).join(',')).join('/');
    let index = keys.get(key);
    if (index === undefined) {
      index = representatives.length;
      keys.set(key, index);
      representatives.push(vertex);
    }
    remap[vertex] = index;
  }
  if (representatives.length === count) return input;
  function compact(stream: Float32Array) {
    const width = stream.length / count, output = new Float32Array(representatives.length * width);
    representatives.forEach((source, i) => output.set(stream.subarray(source * width, (source + 1) * width), i * width));
    return output;
  }
  return { positions: compact(input.positions), indices: input.indices.map(index => remap[index]!),
    attributes: Object.fromEntries(Object.entries(input.attributes).map(([name, data]) => [name, compact(data)])) };
}

// Only complete reductions are shared. A partial upload belongs to the asset that requested it.
export async function prepareMixedSceneLods(
  device: GPUDevice, scene: ActiveScene, lifetime: StaticRendererGpuLifetime,
  cache: MixedLodCache, maxGpuBytes: number, maxCpuBytes: number, signal?: AbortSignal,
) {
  const byDraw = new Map<DrawPrimitive, MixedLodGeometry>();
  let gpuBytes = 0;
  const startSharedBytes = cache.levels.gpuBytes;
  const maxRetainedBytes = Math.min(maxCpuBytes, cache.worker.maxRetainedBytes);
  const resident = cache.levels.open(scene);
  const standardLods = new Map<GPUBuffer, MixedLodGeometry>();
  const surfaceLods = new Map<GPUBuffer, MixedLodGeometry>();
  for (const draw of scene.draws) {
    signal?.throwIfAborted();
    if (usesExtendedDirectMaterial(draw) || draw.transmission || draw.blend) continue;
    const { primitive } = draw;
    const material = primitive.materialIndex === undefined ? scene.materialDescriptors.defaultMaterial :
      scene.materialDescriptors.materials[primitive.materialIndex];
    const targetTriangleCounts = viewerAttributeAwareLodTargets(draw.indexCount / 3, 'public-coarse');
    const localBounds = primitiveBounds(primitive);
    if (!material || !localBounds || !targetTriangleCounts.length) continue;
    const usesUv1 = Object.values(material.textures).some(info => info?.texCoord === 1);
    const { TEXCOORD_1: _unused, ...uv0 } = primitive.attributes;
    const candidate = usesUv1 || _unused === undefined ? primitive : { ...primitive, attributes: uv0 };
    const gate = assessViewerAttributeAwareLodEligibility({
      primitive: candidate, material, isStatic: true, hasAnimation: false, hasSkin: false, morphTargetCount: 0,
      sourceAttributesAreStable: true, requestedTargets: targetTriangleCounts, instanceCount: 1,
      ...(usesUv1 && draw.uv1Vertex ? { allowBaseOcclusionUv1: true, allowNormalUv1: true } : {}),
    });
    if (!gate.eligible) continue;
    // Surface-only errors are reserved for untextured opaque draws, even on a shared mesh.
    const surfaceEligible = !candidate.attributes.COLOR_0 && !Object.values(material.textures).some(Boolean) &&
      draw.indexCount <= maxSurfaceCoverTriangles * 3;
    const byVertex = surfaceEligible ? surfaceLods : standardLods;
    const shared = byVertex.get(draw.vertex);
    if (shared && !usesUv1 && shared.levels[0]!.index === draw.index && shared.levels[0]!.uv1Vertex === draw.uv1Vertex) {
      byDraw.set(draw, shared);
      continue;
    }
    const source: MixedLodLevel = { vertex: draw.vertex, index: draw.index, uv1Vertex: draw.uv1Vertex,
      indexCount: draw.indexCount, indexFormat: 'uint32', objectSpaceErrorBound: 0 };
    const key = mixedGeometryKey(candidate, surfaceEligible, !!draw.uv1Vertex);
    const cached = resident.find(key, candidate);
    if (cached) {
      if (cached.levels.length) {
        const geometry = { levels: [source, ...cached.levels], bounds: cached.bounds };
        byDraw.set(draw, geometry);
        if (!usesUv1) byVertex.set(draw.vertex, geometry);
      }
      continue;
    }
    const availableGpu = maxGpuBytes - gpuBytes - (cache.levels.gpuBytes - startSharedBytes);
    if (availableGpu <= 0 || maxRetainedBytes <= 0) continue;
    let cacheable = false;
    let result: Awaited<ReturnType<typeof cache.worker.prepare>>;
    try {
      const input = weldLodInput(adaptStaticPrimitiveForAttributeAwareLod(candidate));
      const options = { targetTriangleCounts: viewerAttributeAwareLodTargets(draw.indexCount / 3, 'surface-cover'),
        refineSurfaceError: true as const };
      const refine = surfaceEligible && estimateViewerAttributeAwareLodWorkerReservationBytes(input, options) <= maxRetainedBytes;
      const selected = refine ? options : { targetTriangleCounts };
      if (!refine && maxRetainedBytes < cache.worker.maxRetainedBytes &&
          estimateViewerAttributeAwareLodWorkerReservationBytes(input, selected) > maxRetainedBytes) continue;
      cacheable = !surfaceEligible || refine;
      result = await cache.worker.prepare(input, selected, signal);
    } catch (error) {
      signal?.throwIfAborted();
      if (cacheable && error instanceof ViewerAttributeAwareLodWorkerUnsupportedTopologyError) {
        resident.insert(key, candidate, { levels: [], bounds: [] }, [], 0);
      }
      continue;
    }
    try {
      signal?.throwIfAborted();
      const reduced = result.repacked.slice(1, mixedLodMaxLevels);
      const bounds = [...localBounds];
      const levels: MixedLodLevel[] = [source];
      const allocated: GPUBuffer[] = [];
      let stagedBytes = 0;
      const scopes: ErrorScopeStack = { count: 0 };
      function upload(label: string, data: Float32Array | Uint32Array | Uint16Array, usage: GPUBufferUsageFlags) {
        const buffer = device.createBuffer({ label: 'Terra mixed LOD ' + label,
          size: Math.ceil(data.byteLength / 4) * 4, usage, mappedAtCreation: true });
        allocated.push(buffer);
        new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
        buffer.unmap();
        return buffer;
      }
      if (!reduced.length) {
        if (cacheable) resident.insert(key, candidate, { levels: [], bounds: [] }, [], 0);
        continue;
      }
      try {
        device.pushErrorScope('out-of-memory'); scopes.count++;
        device.pushErrorScope('validation'); scopes.count++;
        for (const level of reduced) {
          const uv1Bytes = draw.uv1Vertex ? level.vertexCount * 8 : 0;
          const narrow = level.vertexCount <= 0x10000;
          const indexBytes = narrow ? Math.ceil(level.indexCount / 2) * 4 : level.indices.byteLength;
          const sizes = [level.vertices.byteLength, indexBytes, uv1Bytes];
          const bytes = sizes.reduce((sum, size) => sum + size, 0);
          if (sizes.some(size => size > device.limits.maxBufferSize) ||
              stagedBytes + bytes > availableGpu || (usesUv1 && !level.texcoord1Stream)) continue;
          const vertex = upload('vertices', level.vertices, GPUBufferUsage.VERTEX);
          const index = upload('indices', narrow ? Uint16Array.from(level.indices) : level.indices, GPUBufferUsage.INDEX);
          const uv1Vertex = uv1Bytes ? upload('UV1', level.texcoord1Stream ?? new Float32Array(uv1Bytes / 4), GPUBufferUsage.VERTEX) : undefined;
          levels.push({ vertex, index, uv1Vertex, indexFormat: narrow ? 'uint16' : 'uint32', indexCount: level.indexCount, objectSpaceErrorBound: level.objectSpaceErrorBound });
          stagedBytes += bytes;
          for (let i = 0; i < level.vertices.length; i += 16) for (let axis = 0; axis < 3; axis++) {
            bounds[axis] = Math.min(bounds[axis]!, level.vertices[i + axis]!);
            bounds[axis + 3] = Math.max(bounds[axis + 3]!, level.vertices[i + axis]!);
          }
        }
        const errors = await lifetime.raceDeviceLoss(popErrorScopes(device, scopes));
        signal?.throwIfAborted();
        if (errors.some(error => error !== null) || levels.length < 2) continue;
        if (cacheable && levels.length === reduced.length + 1) {
          resident.insert(key, candidate, { levels: levels.slice(1), bounds }, [...allocated], stagedBytes);
        } else {
          scene.buffers.push(...allocated);
          gpuBytes += stagedBytes;
        }
        allocated.length = 0;
        const geometry = { levels, bounds };
        byDraw.set(draw, geometry);
        if (!usesUv1) byVertex.set(draw.vertex, geometry);
      } catch (error) {
        if (signal?.aborted || lifetime.deviceLost) throw error;
        // The source remains resident if an optional reduced upload fails.
      } finally {
        if (scopes.count) await popErrorScopes(device, scopes).catch(() => undefined);
        for (const buffer of allocated) buffer.destroy();
      }
    } finally { result.release(); }
  }
  return { byDraw, gpuBytes };
}
