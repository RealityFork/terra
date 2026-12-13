import type { GltfMaterialDescriptor, GltfTextureInfoDescriptor } from '../gltf/materials/gltf-materials.ts';
import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { PreparedAttributeAwareLodSet } from '../geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../geometry/attribute-aware-lod-preparation.ts';
import {
  assessAttributeAwareMultiUvLodBindings,
  repackAttributeAwareMultiUvLodSet,
  type RepackedAttributeAwareMultiUvLodLevel,
} from '../geometry/attribute-aware-multi-uv-lod.ts';
import {
  prepareGltfTextureTransformGpuInputs,
  type GltfTextureTransformDescriptor,
} from '../gltf/materials/gltf-texture-transform.ts';
import {
  packViewerPbrUv1MaterialRows,
  TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
  withTerraViewerPbrTextureUv1,
  type ViewerPbrUv1Material,
  type ViewerPbrUv1Slot,
} from './materials/viewer-pbr-texture-uv1.ts';
import { terraViewerShader } from './materials/viewer-shader.ts';

export const VIEWER_MULTI_UV_TANGENT_LOD_LIMITS = Object.freeze({
  maxUsedPrimitives: 256,
  maxLevelsPerPrimitive: 8,
  maxBytesPerPrimitive: 16 * 1024 * 1024,
  maxBytesPerScene: 64 * 1024 * 1024,
});

export type ViewerMultiUvTangentLodBlockReason =
  | 'opt-in-disabled'
  | 'not-static'
  | 'animated'
  | 'skinned'
  | 'morph-targets'
  | 'ssao-active'
  | 'shadows-active'
  | 'cluster-mode'
  | 'compact-mode'
  | 'hiz-active'
  | 'specular-ibl-active'
  | 'punctual-lighting-active'
  | 'unlit-materials-present'
  | 'invalid-scene-selection'
  | 'too-many-primitives'
  | 'invalid-material-index'
  | 'ineligible-primitive'
  | 'lod-preparation-failed'
  | 'primitive-byte-cap'
  | 'scene-byte-cap';

export interface ViewerMultiUvTangentLodGate {
  readonly enabled: boolean;
  readonly isStatic: boolean;
  readonly hasAnimation: boolean;
  readonly hasSkin: boolean;
  readonly hasMorphTargets: boolean;
  readonly ssaoEnabled: boolean;
  readonly shadowsEnabled: boolean;
  readonly clusterEnabled: boolean;
  readonly compactEnabled: boolean;
  readonly hizEnabled: boolean;
  readonly specularIblEnabled: boolean;
  readonly punctualLightingEnabled: boolean;
  readonly hasUnlitMaterials: boolean;
}

export interface ViewerMultiUvTangentLodPrimitiveEntry {
  readonly sourcePrimitiveArrayIndex: number;
  readonly sourcePrimitive: StaticPrimitive;
  readonly materialIndex: number | null;
  readonly prepared: PreparedAttributeAwareLodSet;
  /** Every entry pairs one 64-byte geometry buffer/index buffer with its matching UV1 stream. */
  readonly levels: readonly RepackedAttributeAwareMultiUvLodLevel[];
  readonly packedBytes: number;
  /** Prepared arrays retained with this setup plus paired packed output arrays. */
  readonly retainedArrayBytes: number;
}

export interface ViewerMultiUvTangentLodPayload {
  readonly shaderSource: string;
  readonly uv1VertexBufferLayout: typeof TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT;
  readonly materialBindings: ReadonlyMap<number, ViewerPbrUv1Material>;
  readonly packedMaterials: ReadonlyMap<number, Float32Array>;
  readonly primitiveEntries: readonly ViewerMultiUvTangentLodPrimitiveEntry[];
  readonly totalPackedBytes: number;
  /** Unique typed-array backing bytes in prepared + repacked levels; excludes transient simplifier workspace. */
  readonly totalRetainedArrayBytes: number;
}

function buildUv1Slot(info: GltfTextureInfoDescriptor | null): ViewerPbrUv1Slot | undefined {
  if (!info) return undefined;
  const transform: GltfTextureTransformDescriptor = info.textureTransform ?? Object.freeze({
    offset: Object.freeze([0, 0] as const),
    rotation: 0,
    scale: Object.freeze([1, 1] as const),
    texCoord: info.texCoord,
    transformed: false,
  });
  const gpuTransform = prepareGltfTextureTransformGpuInputs(transform);
  if (gpuTransform.texCoord !== info.texCoord || (info.texCoord !== 0 && info.texCoord !== 1)) {
    throw new Error('material UV selector does not match the supported UV0/UV1 transform');
  }
  return Object.freeze({ texCoord: info.texCoord, transform: gpuTransform });
}

function materialBinding(material: GltfMaterialDescriptor): ViewerPbrUv1Material {
  return Object.freeze({
    ...(material.textures.metallicRoughness
      ? { metallicRoughness: buildUv1Slot(material.textures.metallicRoughness)! }
      : {}),
    ...(material.textures.emissive
      ? { emissive: buildUv1Slot(material.textures.emissive)! }
      : {}),
  });
}

function modeBlockReason(gate: ViewerMultiUvTangentLodGate): ViewerMultiUvTangentLodBlockReason | undefined {
  if (!gate.enabled) return 'opt-in-disabled';
  if (!gate.isStatic) return 'not-static';
  if (gate.hasAnimation) return 'animated';
  if (gate.hasSkin) return 'skinned';
  if (gate.hasMorphTargets) return 'morph-targets';
  if (gate.ssaoEnabled) return 'ssao-active';
  if (gate.shadowsEnabled) return 'shadows-active';
  if (gate.clusterEnabled) return 'cluster-mode';
  if (gate.compactEnabled) return 'compact-mode';
  if (gate.hizEnabled) return 'hiz-active';
  if (gate.specularIblEnabled) return 'specular-ibl-active';
  if (gate.punctualLightingEnabled) return 'punctual-lighting-active';
  if (gate.hasUnlitMaterials) return 'unlit-materials-present';
  return undefined;
}

function packedLevelBytes(level: RepackedAttributeAwareMultiUvLodLevel): number {
  return level.geometry.vertices.byteLength + level.geometry.indices.byteLength +
    level.texcoord1Stream.byteLength;
}

/**
 * A synchronous, CPU-owned setup lease. release() drops this handle's references
 * to prepared/repacked levels; callers must also release any GPU cache leases.
 */
export class ViewerMultiUvTangentLodSetup {
  readonly sceneGeneration: number;
  readonly status: 'prepared' | 'source-only';
  readonly blockReason: ViewerMultiUvTangentLodBlockReason | undefined;
  readonly detail: string | undefined;
  readonly sourcePrimitives: readonly StaticPrimitive[];
  private payloadValue: ViewerMultiUvTangentLodPayload | undefined;
  private releasedValue = false;

  constructor(args: {
    sceneGeneration: number;
    sourcePrimitives: readonly StaticPrimitive[];
    payload?: ViewerMultiUvTangentLodPayload;
    blockReason?: ViewerMultiUvTangentLodBlockReason;
    detail?: string;
  }) {
    this.sceneGeneration = args.sceneGeneration;
    this.sourcePrimitives = args.sourcePrimitives;
    this.payloadValue = args.payload;
    this.blockReason = args.blockReason;
    this.detail = args.detail;
    this.status = args.payload ? 'prepared' : 'source-only';
  }

  get payload(): ViewerMultiUvTangentLodPayload | undefined {
    return this.releasedValue ? undefined : this.payloadValue;
  }

  get released(): boolean { return this.releasedValue; }

  release(): void {
    if (this.releasedValue) return;
    this.releasedValue = true;
    this.payloadValue = undefined;
  }
}

export interface PrepareViewerMultiUvTangentLodSetupInput {
  readonly sceneGeneration: number;
  readonly gate: ViewerMultiUvTangentLodGate;
  readonly primitives: readonly StaticPrimitive[];
  /** Indices into primitives referenced by the selected glTF scene. */
  readonly usedPrimitiveArrayIndices: readonly number[];
  readonly materials: readonly GltfMaterialDescriptor[];
  readonly defaultMaterial: GltfMaterialDescriptor;
  readonly targetTriangleCountsByPrimitive?: ReadonlyMap<number, readonly number[]>;
}

/**
 * Prepare a direct-only, opt-in UV0/UV1 + tangent LOD candidate.
 *
 * Intended viewer seam: after selected-scene import/material resolution and before
 * GPU allocations, call this once. If prepared, use shaderSource and the matching
 * location-5 layout, then upload each level's geometry/index/UV1 triple together.
 * Select one level per DrawItem/instance, and gate the whole path off for SSAO,
 * shadows, cluster/compact, Hi-Z, specular IBL, punctual lighting, animation,
 * skinning, morphs, or any failed primitive. Picking remains source geometry.
 * On scene replacement/clear/device loss, release this setup and all GPU cache
 * leases atomically; never keep selections/resources from an older generation.
 */
export function prepareViewerMultiUvTangentLodSetup(
  input: PrepareViewerMultiUvTangentLodSetupInput,
  options: {
    readonly maxBytesPerPrimitive?: number;
    readonly maxBytesPerScene?: number;
  } = {},
): ViewerMultiUvTangentLodSetup {
  const sceneGeneration = input?.sceneGeneration;
  if (!Number.isSafeInteger(sceneGeneration) || sceneGeneration < 0) {
    throw new Error('sceneGeneration must be a non-negative safe integer');
  }
  const sourcePrimitives = input?.primitives;
  const fallback = (
    blockReason: ViewerMultiUvTangentLodBlockReason,
    detail?: string,
  ): ViewerMultiUvTangentLodSetup => new ViewerMultiUvTangentLodSetup({
    sceneGeneration,
    sourcePrimitives,
    blockReason,
    ...(detail === undefined ? {} : { detail }),
  });
  const modeReason = modeBlockReason(input.gate);
  if (modeReason) return fallback(modeReason);
  if (!Array.isArray(sourcePrimitives) || !Array.isArray(input.usedPrimitiveArrayIndices) ||
      !Array.isArray(input.materials) || input.defaultMaterial === null || typeof input.defaultMaterial !== 'object') {
    return fallback('invalid-scene-selection');
  }
  const used = [...new Set(input.usedPrimitiveArrayIndices)];
  if (used.length === 0 || used.some((index) =>
      !Number.isSafeInteger(index) || index < 0 || index >= sourcePrimitives.length)) {
    return fallback('invalid-scene-selection');
  }
  if (used.length > VIEWER_MULTI_UV_TANGENT_LOD_LIMITS.maxUsedPrimitives) {
    return fallback('too-many-primitives');
  }

  const maxBytesPerPrimitive = options.maxBytesPerPrimitive ?? VIEWER_MULTI_UV_TANGENT_LOD_LIMITS.maxBytesPerPrimitive;
  const maxBytesPerScene = options.maxBytesPerScene ?? VIEWER_MULTI_UV_TANGENT_LOD_LIMITS.maxBytesPerScene;
  if (!Number.isSafeInteger(maxBytesPerPrimitive) || maxBytesPerPrimitive < 1 ||
      !Number.isSafeInteger(maxBytesPerScene) || maxBytesPerScene < 1) {
    throw new Error('multi-UV LOD memory limits must be positive safe integers');
  }
  const preparedEntries: ViewerMultiUvTangentLodPrimitiveEntry[] = [];
  const bindingsByMaterial = new Map<number, ViewerPbrUv1Material>();
  let totalPackedBytes = 0;
  let totalRetainedArrayBytes = 0;

  try {
    for (const sourcePrimitiveArrayIndex of used) {
      const primitive = sourcePrimitives[sourcePrimitiveArrayIndex]!;
      const materialIndex = primitive.materialIndex ?? null;
      const material = materialIndex === null
        ? input.defaultMaterial
        : input.materials[materialIndex];
      if (!material) return fallback('invalid-material-index', 'No resolved material descriptor for source primitive.');

      const eligibility = assessAttributeAwareMultiUvLodBindings(primitive, material);
      if (!eligibility.eligible) {
        return fallback('ineligible-primitive', eligibility.reasons.join(', '));
      }
      const adapted = adaptStaticPrimitiveForAttributeAwareLod(primitive);
      const targets = input.targetTriangleCountsByPrimitive?.get(sourcePrimitiveArrayIndex) ??
        defaultTargets(primitive.indices.length / 3);
      if (targets.length === 0) return fallback('lod-preparation-failed', 'Primitive has no valid reduction targets.');
      const prepared = prepareAttributeAwareLods(adapted, { targetTriangleCounts: targets });
      if (prepared.status !== 'prepared' || prepared.levels.length < 2) {
        return fallback('lod-preparation-failed', 'Simplifier produced source-only output.');
      }

      const estimatedPackedBytes = estimatePreparedPackedBytes(prepared);
      const preparedArrayBytes = estimatePreparedArrayBytes(prepared);
      const estimatedRetainedBytes = preparedArrayBytes + estimatedPackedBytes;
      if (!Number.isSafeInteger(estimatedRetainedBytes) || estimatedRetainedBytes > maxBytesPerPrimitive) {
        return fallback('primitive-byte-cap');
      }
      if (totalRetainedArrayBytes > maxBytesPerScene - estimatedRetainedBytes) {
        return fallback('scene-byte-cap');
      }

      const levels = repackAttributeAwareMultiUvLodSet(prepared, { maxBytes: maxBytesPerPrimitive });
      let packedBytes = 0;
      for (const level of levels) packedBytes += packedLevelBytes(level);
      if (packedBytes !== estimatedPackedBytes) {
        return fallback('lod-preparation-failed', 'Packed output size changed after preflight.');
      }
      const retainedArrayBytes = preparedArrayBytes + packedBytes;
      totalPackedBytes += packedBytes;
      totalRetainedArrayBytes += retainedArrayBytes;
      preparedEntries.push({
        sourcePrimitiveArrayIndex,
        sourcePrimitive: primitive,
        materialIndex,
        prepared,
        levels,
        packedBytes,
        retainedArrayBytes,
      });

      if (materialIndex !== null && !bindingsByMaterial.has(materialIndex)) {
        bindingsByMaterial.set(materialIndex, materialBinding(material));
      }
    }
  } catch (error) {
    return fallback('lod-preparation-failed', error instanceof Error ? error.message : String(error));
  }

  const primitiveEntries = Object.freeze(preparedEntries.slice());
  const packedMaterials = new Map<number, Float32Array>();
  for (const [materialIndex, material] of bindingsByMaterial) {
    packedMaterials.set(materialIndex, packViewerPbrUv1MaterialRows(material));
  }
  return new ViewerMultiUvTangentLodSetup({
    sceneGeneration,
    sourcePrimitives,
    payload: Object.freeze({
      shaderSource: withTerraViewerPbrTextureUv1(terraViewerShader),
      uv1VertexBufferLayout: TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
      materialBindings: new Map(bindingsByMaterial),
      packedMaterials: new Map(packedMaterials),
      primitiveEntries,
      totalPackedBytes,
      totalRetainedArrayBytes,
    }),
  });
}

function defaultTargets(sourceTriangles: number): readonly number[] {
  const values = new Set<number>();
  for (const fraction of [0.95, 0.9, 0.85, 0.8]) {
    const target = Math.floor(sourceTriangles * fraction);
    if (target >= 1 && target < sourceTriangles) values.add(target);
  }
  return [...values].sort((a, b) => b - a);
}

function estimatePreparedPackedBytes(set: PreparedAttributeAwareLodSet): number {
  let total = 0;
  for (const level of set.levels) {
    const vertices = level.positions.length / 3;
    const bytes = vertices * 72 + level.indices.length * 4;
    if (!Number.isSafeInteger(bytes) || total > Number.MAX_SAFE_INTEGER - bytes) {
      throw new Error('prepared output size is outside safe integer range');
    }
    total += bytes;
  }
  return total;
}

function estimatePreparedArrayBytes(set: PreparedAttributeAwareLodSet): number {
  const seen = new Set<ArrayBufferLike>();
  let total = 0;
  const include = (view: ArrayBufferView | undefined): void => {
    if (!view || seen.has(view.buffer)) return;
    seen.add(view.buffer);
    const bytes = view.buffer.byteLength;
    if (!Number.isSafeInteger(bytes) || total > Number.MAX_SAFE_INTEGER - bytes) {
      throw new Error('prepared backing-array size is outside safe integer range');
    }
    total += bytes;
  };

  for (const level of set.levels) {
    include(level.positions);
    include(level.indices);
    const attributes = level.attributes;
    include(attributes.NORMAL);
    include(attributes.TEXCOORD_0);
    include(attributes.TEXCOORD_1);
    include(attributes.COLOR_0);
    include(attributes.TANGENT);
  }
  return total;
}
