import type { GltfMaterialDescriptor, GltfTextureInfoDescriptor } from '../gltf/materials/gltf-materials.ts';
import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import { prepareGltfTextureTransformGpuInputs } from '../gltf/materials/gltf-texture-transform.ts';
import type { PreparedAttributeAwareLodLevel, PreparedAttributeAwareLodSet } from './attribute-aware-lod-preparation.ts';
import {
  repackAttributeAwareLodLevelForViewer,
  type RepackedViewerLodLevel,
} from '../viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT } from '../viewer/materials/viewer-pbr-texture-uv1.ts';

export type AttributeAwareMultiUvLodSkipReason =
  | 'missing-texcoord0'
  | 'missing-texcoord1'
  | 'unsupported-texcoord-set'
  | 'normal-map-requires-tangent-uv0'
  | 'unsupported-texture-transform'
  | 'texture-transform-not-f32-representable'
  | 'non-opaque-material'
  | 'invalid-material';

export interface AttributeAwareMultiUvLodEligibility {
  readonly eligible: boolean;
  readonly reasons: readonly AttributeAwareMultiUvLodSkipReason[];
  readonly warnings: readonly string[];
}

/**
 * Standalone UV/material gate for attribute-aware LOD preparation.
 * It validates effective glTF UV selections but does not bind a shader, draw,
 * or provide a texture/normal-map appearance error bound.
 */
export function assessAttributeAwareMultiUvLodBindings(
  primitive: StaticPrimitive,
  material: GltfMaterialDescriptor,
): AttributeAwareMultiUvLodEligibility {
  const reasons = new Set<AttributeAwareMultiUvLodSkipReason>();
  const attributes = primitive?.attributes;
  if (!attributes || typeof attributes !== 'object') {
    reasons.add('invalid-material');
    return Object.freeze({
      eligible: false,
      reasons: Object.freeze([...reasons]),
      warnings: Object.freeze([]),
    });
  }
  const hasUv0 = attributes.TEXCOORD_0 !== undefined;
  const hasUv1 = attributes.TEXCOORD_1 !== undefined;
  const slots: readonly {
    readonly slot: GltfTextureInfoDescriptor | null;
    readonly allowUv1: boolean;
    readonly allowTransform: boolean;
  }[] = material === null || typeof material !== 'object'
      ? []
      : [
        { slot: material.textures.baseColor, allowUv1: false, allowTransform: true },
        { slot: material.textures.metallicRoughness, allowUv1: true, allowTransform: true },
        { slot: material.textures.normal, allowUv1: false, allowTransform: false },
        { slot: material.textures.occlusion, allowUv1: false, allowTransform: false },
        { slot: material.textures.emissive, allowUv1: true, allowTransform: true },
      ];
  if (slots.length === 0) reasons.add('invalid-material');
  if (material !== null && material.parameters?.alphaMode !== 'OPAQUE') reasons.add('non-opaque-material');

  for (const { slot, allowUv1, allowTransform } of slots) {
    if (slot === null) continue;
    if (typeof slot !== 'object' || !Number.isSafeInteger(slot.texCoord) || slot.texCoord < 0) {
      reasons.add('invalid-material');
      continue;
    }
    if (slot.texCoord === 0 && !hasUv0) reasons.add('missing-texcoord0');
    else if (slot.texCoord === 1 && !hasUv1) reasons.add('missing-texcoord1');
    else if (slot.texCoord > 1 || (slot.texCoord === 1 && !allowUv1)) reasons.add('unsupported-texcoord-set');

    if (slot.textureTransform && !allowTransform) reasons.add('unsupported-texture-transform');
    if (slot.textureTransform) {
      try {
        const gpu = prepareGltfTextureTransformGpuInputs(slot.textureTransform);
        if (gpu.texCoord !== slot.texCoord) reasons.add('invalid-material');
      } catch {
        reasons.add('texture-transform-not-f32-representable');
      }
    }
  }

  const normalTexture = material?.textures?.normal;
  if (normalTexture) {
    if (normalTexture.texCoord !== 0 || !hasUv0 ||
        attributes.TANGENT === undefined || attributes.NORMAL === undefined) {
      reasons.add('normal-map-requires-tangent-uv0');
    }
  }

  return Object.freeze({
    eligible: reasons.size === 0,
    reasons: Object.freeze([...reasons]),
    warnings: Object.freeze([
      'Both UV sets are preserved by the same topology/vertex mapping; texture appearance error is not bounded.',
      'The single explicit TANGENT frame is accepted only for normal maps bound to UV0.',
    ]),
  });
}

export const MAX_ATTRIBUTE_AWARE_MULTI_UV_LOD_PACKED_BYTES = 64 * 1024 * 1024;

export class AttributeAwareMultiUvLodPackingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AttributeAwareMultiUvLodPackingError';
  }
}

export interface RepackedAttributeAwareMultiUvLodLevel {
  readonly levelIndex: number;
  /** Existing 64-byte viewer vertex layout; TEXCOORD_0, NORMAL and TANGENT share this selected level. */
  readonly geometry: RepackedViewerLodLevel;
  /** Matching per-level location-5 float32x2 stream for explicit UV1 shader composition. */
  readonly texcoord1Stream: Float32Array;
  readonly texcoord1VertexBufferLayout: typeof TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT;
}

function validateUv1Level(level: PreparedAttributeAwareLodLevel, index: number): Float32Array {
  if (level === null || typeof level !== 'object' ||
      !(level.positions instanceof Float32Array) || level.positions.length === 0 ||
      level.positions.length % 3 !== 0) {
    throw new AttributeAwareMultiUvLodPackingError('LOD level ' + index + ' has malformed positions');
  }
  const uv1 = level.attributes?.TEXCOORD_1;
  const vertexCount = level.positions.length / 3;
  if (!(uv1 instanceof Float32Array) || uv1.length !== vertexCount * 2) {
    throw new AttributeAwareMultiUvLodPackingError('LOD level ' + index + ' requires a matching TEXCOORD_1 VEC2 stream');
  }
  for (let component = 0; component < uv1.length; component += 1) {
    if (!Number.isFinite(uv1[component])) {
      throw new AttributeAwareMultiUvLodPackingError('LOD level ' + index + ' TEXCOORD_1 contains non-finite values');
    }
  }
  return uv1;
}

/**
 * Repack prepared multi-UV levels into a paired viewer-layout geometry + UV1 stream.
 * All levels are preflighted against one aggregate CPU output-byte cap before allocation.
 * The caller must select/upload both members from the same returned level entry.
 */
export function repackAttributeAwareMultiUvLodSet(
  set: PreparedAttributeAwareLodSet,
  options: { readonly maxBytes?: number } = {},
): readonly RepackedAttributeAwareMultiUvLodLevel[] {
  if (set === null || typeof set !== 'object' || !Array.isArray(set.levels) || set.levels.length === 0) {
    throw new AttributeAwareMultiUvLodPackingError('prepared LOD set must contain at least one level');
  }
  const maxBytes = options.maxBytes ?? MAX_ATTRIBUTE_AWARE_MULTI_UV_LOD_PACKED_BYTES;
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) {
    throw new AttributeAwareMultiUvLodPackingError('maxBytes must be a positive safe integer');
  }

  const uv1Streams: Float32Array[] = [];
  let totalBytes = 0;
  for (let index = 0; index < set.levels.length; index += 1) {
    const level = set.levels[index]!;
    const uv1 = validateUv1Level(level, index);
    const vertexCount = level.positions.length / 3;
    if (!(level.indices instanceof Uint32Array) || level.indices.length === 0 ||
        level.indices.length % 3 !== 0) {
      throw new AttributeAwareMultiUvLodPackingError('LOD level ' + index + ' has malformed indices');
    }
    for (const value of level.indices) {
      if (value >= vertexCount) throw new AttributeAwareMultiUvLodPackingError('LOD level ' + index + ' index references a missing vertex');
    }
    const bytes = vertexCount * (16 + 2) * Float32Array.BYTES_PER_ELEMENT +
      level.indices.length * Uint32Array.BYTES_PER_ELEMENT;
    if (!Number.isSafeInteger(bytes) || totalBytes > maxBytes - bytes) {
      throw new AttributeAwareMultiUvLodPackingError('paired multi-UV LOD output exceeds the ' + maxBytes + '-byte limit');
    }
    totalBytes += bytes;
    uv1Streams.push(uv1);
  }

  const output: RepackedAttributeAwareMultiUvLodLevel[] = [];
  for (let levelIndex = 0; levelIndex < set.levels.length; levelIndex += 1) {
    const level = set.levels[levelIndex]!;
    const attributes = { ...level.attributes };
    delete attributes.TEXCOORD_1;
    const geometry = repackAttributeAwareLodLevelForViewer({
      ...level,
      attributes,
    } as PreparedAttributeAwareLodLevel);
    const texcoord1Stream = new Float32Array(uv1Streams[levelIndex]!);
    output.push(Object.freeze({
      levelIndex,
      geometry,
      texcoord1Stream,
      texcoord1VertexBufferLayout: TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
    }));
  }
  return Object.freeze(output);
}
