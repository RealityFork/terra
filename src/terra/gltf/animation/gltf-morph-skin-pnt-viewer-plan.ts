import type { GltfMaterialDescriptor, GltfTextureInfoDescriptor } from '../materials/gltf-materials.ts';
import type { PreparedGltfGpuMorphSkinPntPrimitive } from './gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  estimateGltfGpuMorphSkinPntFixedBufferBytes,
  type GltfGpuMorphSkinPntInstance,
  type GltfGpuMorphSkinPntMultiPassFrame,
  type GltfGpuMorphSkinPntDrawBuffers,
} from './gltf-morph-skin-pnt.ts';
import type { GltfSkinnedMeshInstance, GltfSkinnedPrimitive, ImportedGltfSkinnedScene } from './gltf-skinned-scene.ts';
import type { GltfMorphSkinPntScenePose } from './gltf-morph-skin-pnt-animation.ts';
import type { GltfGpuMorphPntPassSetup } from './gltf-morph-pnt-fail-closed.ts';
import { planViewerSkinnedPntNormalMap, type ViewerSkinnedPntNormalMapPlan } from '../../viewer/animation/viewer-skinning-pnt-normal-map-plan.ts';

export class GltfMorphSkinPntViewerPlanError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphSkinPntViewerPlanError';
  }
}

export type GltfMorphSkinPntViewerRenderPath = 'direct-pnt-normal-map' | 'uv1' | 'lod' | '224' | 'transparent';

export interface GltfMorphSkinPntViewerKey {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number;
}

export interface GltfMorphSkinPntViewerDrawRequest extends GltfMorphSkinPntViewerKey {
  /** Only the direct OPAQUE PNT normal-map pipeline has this composition ABI. */
  readonly renderPath: GltfMorphSkinPntViewerRenderPath;
}

export interface GltfMorphSkinPntViewerPlanOptions {
  /** Aggregate fixed deformer buffers for the newly planned scene. */
  readonly maxSceneGpuBufferBytes: number;
  /** Per-primitive fixed deformer buffer cap; defaults to the scene cap. */
  readonly maxPrimitiveGpuBufferBytes?: number;
  readonly maxDraws?: number;
}

type PntMaterialPlan = ReturnType<typeof planViewerSkinnedPntNormalMap>;

export interface GltfMorphSkinPntViewerPlanEntry<T extends PntMaterialPlan = ViewerSkinnedPntNormalMapPlan> {
  readonly key: GltfMorphSkinPntViewerKey;
  readonly prepared: PreparedGltfGpuMorphSkinPntPrimitive;
  readonly meshInstance: GltfSkinnedMeshInstance;
  readonly primitive: GltfSkinnedPrimitive;
  readonly material: GltfMaterialDescriptor;
  readonly normalMap: T;
  readonly fixedGpuBufferBytes: number;
}

export interface GltfMorphSkinPntViewerScenePlan<T extends PntMaterialPlan = ViewerSkinnedPntNormalMapPlan> {
  readonly entries: readonly GltfMorphSkinPntViewerPlanEntry<T>[];
  readonly fixedGpuBufferBytes: number;
  readonly maxPrimitiveGpuBufferBytes: number;
  readonly maxSceneGpuBufferBytes: number;
}

const DEFAULT_MAX_DRAWS = 128;

function integer(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfMorphSkinPntViewerPlanError(label + ' must be a non-negative safe integer');
  }
  return value;
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isSafeInteger(resolved) || resolved < 1) {
    throw new GltfMorphSkinPntViewerPlanError(label + ' must be a positive safe integer');
  }
  return resolved;
}

function keyOf(value: GltfMorphSkinPntViewerKey): string {
  return integer(value.meshIndex, 'meshIndex') + '/' +
    integer(value.primitiveIndex, 'primitiveIndex') + '/' +
    integer(value.nodeIndex, 'nodeIndex');
}

function supportedTexture(info: GltfTextureInfoDescriptor | null, label: string): void {
  if (!info) return;
  if (!Number.isSafeInteger(info.index) || info.index < 0 || info.texCoord !== 0) {
    throw new GltfMorphSkinPntViewerPlanError(label + ' must reference TEXCOORD_0');
  }
  if (info.textureTransform !== undefined) {
    throw new GltfMorphSkinPntViewerPlanError(label + ' texture transforms are unsupported in the PNT morph+skin path');
  }
}

/**
 * Validate an exact scene plan before GPU allocation. This plan admits only
 * OPAQUE, direct, UV0 PNT-normal-map draws. It rejects UV1, 224/LOD and
 * transparent paths instead of silently routing them through incompatible
 * geometry/pipeline ABIs. requests must enumerate every selected morph+skin
 * draw exactly once; prepared GLB adapters and requests are matched by the
 * complete (mesh, primitive, node) identity, so shared meshes keep independent
 * weights/instances.
 *
 * The GPU byte cap covers only fixed morph, skin and fail-closed gate buffers
 * for this plan. Caller geometry, material textures, CPU snapshots, driver
 * overhead and old/new scene overlap are not included.
 */
export function planGltfMorphSkinPntViewerScene(
  scene: ImportedGltfSkinnedScene,
  prepared: readonly PreparedGltfGpuMorphSkinPntPrimitive[],
  requests: readonly GltfMorphSkinPntViewerDrawRequest[],
  options: GltfMorphSkinPntViewerPlanOptions,
  allowMissingNormalTexture: true,
): GltfMorphSkinPntViewerScenePlan<PntMaterialPlan>;
export function planGltfMorphSkinPntViewerScene(
  scene: ImportedGltfSkinnedScene,
  prepared: readonly PreparedGltfGpuMorphSkinPntPrimitive[],
  requests: readonly GltfMorphSkinPntViewerDrawRequest[],
  options: GltfMorphSkinPntViewerPlanOptions,
): GltfMorphSkinPntViewerScenePlan;
export function planGltfMorphSkinPntViewerScene(
  scene: ImportedGltfSkinnedScene,
  prepared: readonly PreparedGltfGpuMorphSkinPntPrimitive[],
  requests: readonly GltfMorphSkinPntViewerDrawRequest[],
  options: GltfMorphSkinPntViewerPlanOptions,
  allowMissingNormalTexture = false,
): GltfMorphSkinPntViewerScenePlan<PntMaterialPlan> {
  if (!scene || !Array.isArray(scene.meshInstances) || !Array.isArray(prepared) || !Array.isArray(requests)) {
    throw new GltfMorphSkinPntViewerPlanError('scene, prepared primitives and draw requests are required');
  }
  const maxSceneBytes = positiveLimit(options?.maxSceneGpuBufferBytes, 1, 'maxSceneGpuBufferBytes');
  const maxPrimitiveBytes = positiveLimit(
    options?.maxPrimitiveGpuBufferBytes,
    maxSceneBytes,
    'maxPrimitiveGpuBufferBytes',
  );
  const maxDraws = positiveLimit(options?.maxDraws, DEFAULT_MAX_DRAWS, 'maxDraws');
  if (requests.length === 0 || requests.length > maxDraws || prepared.length !== requests.length) {
    throw new GltfMorphSkinPntViewerPlanError('request/prepared coverage is empty, over maxDraws, or mismatched');
  }

  const preparedByKey = new Map<string, PreparedGltfGpuMorphSkinPntPrimitive>();
  for (const item of prepared) {
    const key = keyOf(item);
    if (preparedByKey.has(key)) throw new GltfMorphSkinPntViewerPlanError('prepared primitive key is duplicated: ' + key);
    preparedByKey.set(key, item);
  }
  const seen = new Set<string>();
  const entries: GltfMorphSkinPntViewerPlanEntry<PntMaterialPlan>[] = [];
  let totalBytes = 0;

  for (const request of requests) {
    const key = keyOf(request);
    if (seen.has(key)) throw new GltfMorphSkinPntViewerPlanError('draw request key is duplicated: ' + key);
    seen.add(key);
    if (request.renderPath !== 'direct-pnt-normal-map') {
      throw new GltfMorphSkinPntViewerPlanError(
        'morph+skin is supported only by the direct-pnt-normal-map path; got ' + String(request.renderPath),
      );
    }
    const adapter = preparedByKey.get(key);
    if (!adapter) throw new GltfMorphSkinPntViewerPlanError('draw request has no prepared GLB adapter: ' + key);

    const matches = scene.meshInstances.filter((instance) =>
      instance.meshIndex === request.meshIndex && instance.nodeIndex === request.nodeIndex);
    if (matches.length !== 1) {
      throw new GltfMorphSkinPntViewerPlanError('draw request does not resolve to one selected-scene node/mesh instance: ' + key);
    }
    const meshInstance = matches[0]!;
    if (meshInstance.skinIndex !== adapter.skinIndex ||
        meshInstance.skin.jointNodeIndices.length !== adapter.jointNodeIndices.length ||
        meshInstance.skin.jointNodeIndices.some((nodeIndex: number, index: number) => nodeIndex !== adapter.jointNodeIndices[index])) {
      throw new GltfMorphSkinPntViewerPlanError('prepared skin does not match imported scene node/skin: ' + key);
    }
    const primitive = meshInstance.primitives[request.primitiveIndex];
    if (!primitive || primitive.meshIndex !== request.meshIndex ||
        primitive.primitiveIndex !== request.primitiveIndex ||
        primitive.vertexCount !== adapter.morph.vertexCount ||
        primitive.indices.length !== adapter.morph.indexCount) {
      throw new GltfMorphSkinPntViewerPlanError('prepared morph primitive does not match imported scene geometry: ' + key);
    }

    const material = primitive.material;
    if (material.parameters.alphaMode !== 'OPAQUE') {
      throw new GltfMorphSkinPntViewerPlanError('morph+skin viewer path accepts OPAQUE materials only');
    }
    supportedTexture(material.textures.baseColor, 'baseColorTexture');
    supportedTexture(material.textures.metallicRoughness, 'metallicRoughnessTexture');
    supportedTexture(material.textures.normal, 'normalTexture');
    supportedTexture(material.textures.occlusion, 'occlusionTexture');
    supportedTexture(material.textures.emissive, 'emissiveTexture');

    let normalMap: PntMaterialPlan;
    try {
      normalMap = allowMissingNormalTexture ? planViewerSkinnedPntNormalMap(primitive, true) : planViewerSkinnedPntNormalMap(primitive);
    } catch (error) {
      throw new GltfMorphSkinPntViewerPlanError(error instanceof Error ? error.message : String(error));
    }
    const fixedGpuBufferBytes = estimateGltfGpuMorphSkinPntFixedBufferBytes(
      adapter.morph.vertexCount,
      adapter.morph.targetCount,
      adapter.source.jointCount,
    );
    if (fixedGpuBufferBytes > maxPrimitiveBytes) {
      throw new GltfMorphSkinPntViewerPlanError('primitive fixed GPU buffers exceed maxPrimitiveGpuBufferBytes: ' + key);
    }
    if (totalBytes > Number.MAX_SAFE_INTEGER - fixedGpuBufferBytes) {
      throw new GltfMorphSkinPntViewerPlanError('scene fixed GPU buffer estimate exceeds safe integer range');
    }
    totalBytes += fixedGpuBufferBytes;
    entries.push(Object.freeze({
      key: Object.freeze({
        meshIndex: request.meshIndex,
        primitiveIndex: request.primitiveIndex,
        nodeIndex: request.nodeIndex,
      }),
      prepared: adapter,
      meshInstance,
      primitive,
      material,
      normalMap,
      fixedGpuBufferBytes,
    }));
  }

  if (preparedByKey.size !== seen.size || [...preparedByKey.keys()].some((key) => !seen.has(key))) {
    throw new GltfMorphSkinPntViewerPlanError('prepared GLB adapters contain unused or unrequested primitives');
  }
  if (totalBytes > maxSceneBytes) {
    throw new GltfMorphSkinPntViewerPlanError('scene fixed GPU buffers exceed maxSceneGpuBufferBytes');
  }

  return Object.freeze({
    entries: Object.freeze(entries),
    fixedGpuBufferBytes: totalBytes,
    maxPrimitiveGpuBufferBytes: maxPrimitiveBytes,
    maxSceneGpuBufferBytes: maxSceneBytes,
  });
}

type GltfMorphSkinPntViewerPose = Omit<GltfMorphSkinPntScenePose, 'animationIndex'> & {
  /** A layered pose comes from multiple clips and has no single source clip index. */
  readonly animationIndex: number | null;
};

export interface GltfMorphSkinPntViewerPoseSampler {
  sample(timeSeconds: number): GltfMorphSkinPntViewerPose;
}

export interface GltfMorphSkinPntViewerFrameItem {
  readonly plan: GltfMorphSkinPntViewerPlanEntry<PntMaterialPlan>;
  readonly instance: GltfGpuMorphSkinPntInstance;
  readonly controller: GltfMorphSkinPntViewerPoseSampler;
  readonly setupDrawState: SetupDrawState;
  readonly setupShadowDrawState?: SetupDrawState;
}

type SetupDrawState = (
  pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers, pose: GltfMorphSkinPntViewerPose,
) => void;

export interface GltfMorphSkinPntViewerSceneFrame {
  readonly animationIndex: number | null;
  readonly timeSeconds: number;
  encode(encoder: GPUCommandEncoder): void;
  draw(renderPass: GPURenderPassEncoder): void;
  drawShadow?(renderPass: GPURenderPassEncoder): void;
  /** Call after submitting the shared encoder. */
  commit(): void;
  /** Call only after discarding the shared encoder. */
  cancel(): void;
}

/**
 * Snapshot all per-node poses at one timeline value, then reserve the paired
 * P/N/T+indirect transaction for every draw. The caller encodes all items into
 * one command encoder/render pass and submits once. On any record error, discard
 * that encoder before cancel(); this cannot make an already-finished encoder
 * safe to submit.
 */
export function beginGltfMorphSkinPntViewerSceneFrame(
  items: readonly GltfMorphSkinPntViewerFrameItem[],
  timeSeconds: number,
): GltfMorphSkinPntViewerSceneFrame {
  if (!Number.isFinite(timeSeconds)) throw new GltfMorphSkinPntViewerPlanError('frame time must be finite');
  if (!Array.isArray(items) || items.length === 0) {
    throw new GltfMorphSkinPntViewerPlanError('scene frame items must be a non-empty array');
  }

  const shadow = items.some(item => !!item.setupShadowDrawState);
  if (shadow && items.some(item => !item.setupShadowDrawState)) {
    throw new GltfMorphSkinPntViewerPlanError('Shadow setup must cover every deformed draw');
  }
  const staged: Omit<GltfGpuMorphSkinPntMultiPassFrame, 'drawPass'>[] = [];
  const drawRecords: Array<(role: 'shadow' | 'color', pass: GPURenderPassEncoder) => void> = [];
  try {
    let animationIndex: number | null | undefined;
    for (const item of items as readonly GltfMorphSkinPntViewerFrameItem[]) {
      const pose = item.controller.sample(timeSeconds);
      if (pose.timeSeconds !== timeSeconds) {
        throw new GltfMorphSkinPntViewerPlanError('controller did not return the exact requested scene time');
      }
      if (animationIndex === undefined) animationIndex = pose.animationIndex;
      else if (pose.animationIndex !== animationIndex) {
        throw new GltfMorphSkinPntViewerPlanError('scene frame controllers selected different animation clips');
      }
      if (pose.weights.length !== item.instance.targetCount ||
          pose.targetCount !== item.instance.targetCount) {
        throw new GltfMorphSkinPntViewerPlanError('controller morph target count does not match GPU instance');
      }
      if (shadow) {
        const frame = item.instance.beginMultiPassFrame(pose.weights, pose.jointMatrices);
        staged.push(frame);
        drawRecords.push((role, pass) => {
          const setup = role === 'shadow' ? item.setupShadowDrawState! : item.setupDrawState;
          frame.drawPass(role, pass, (encoder, buffers) => setup(encoder, buffers, pose));
        });
      } else {
        const frame = item.instance.beginFrame(pose.weights, pose.jointMatrices);
        staged.push(frame);
        drawRecords.push((_role, pass) => frame.draw(pass, (encoder, buffers) => item.setupDrawState(encoder, buffers, pose)));
      }
    }
    let encoded = false;
    let drawn = false;
    let shadowDrawn = false;
    let finished = false;
    let poisoned = false;
    const cancelAll = (): void => {
      if (finished) return;
      finished = true;
      for (const record of [...staged].reverse()) record.cancel();
    };
    return Object.freeze({
      animationIndex: animationIndex ?? null,
      timeSeconds,
      encode(encoder: GPUCommandEncoder): void {
        if (finished || poisoned || encoded) throw new GltfMorphSkinPntViewerPlanError('scene frame is finished, poisoned, or already encoded');
        encoded = true;
        try {
          for (const record of staged) record.encode(encoder);
        } catch (error) {
          poisoned = true;
          throw error;
        }
      },
      draw(renderPass: GPURenderPassEncoder): void {
        if (finished || poisoned || !encoded || drawn) {
          throw new GltfMorphSkinPntViewerPlanError('scene frame draw requires one prior encode and may run once');
        }
        drawn = true;
        try {
          for (const draw of drawRecords) draw('color', renderPass);
        } catch (error) {
          poisoned = true;
          throw error;
        }
      },
      ...(shadow ? { drawShadow(renderPass: GPURenderPassEncoder) {
        if (finished || poisoned || !encoded || shadowDrawn) {
          throw new GltfMorphSkinPntViewerPlanError('Scene shadow draw requires one prior encode and may run once');
        }
        shadowDrawn = true;
        try {
          for (const draw of drawRecords) draw('shadow', renderPass);
        } catch (error) {
          poisoned = true;
          throw error;
        }
      } } : {}),
      commit(): void {
        if (finished || poisoned || !encoded || !drawn || (shadow && !shadowDrawn)) {
          throw new GltfMorphSkinPntViewerPlanError('scene frame commit requires successful encode and draw');
        }
        for (const record of staged) record.commit();
        finished = true;
      },
      cancel: cancelAll,
    });
  } catch (error) {
    for (const record of [...staged].reverse()) record.cancel();
    throw error instanceof GltfMorphSkinPntViewerPlanError
      ? error
      : new GltfMorphSkinPntViewerPlanError(error instanceof Error ? error.message : String(error));
  }
}
