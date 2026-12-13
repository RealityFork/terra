/**
 * Build a per-TextureInfo UV binding from an imported static primitive.
 *
 * This adapter is CPU-only: it validates the selected TEXCOORD_n accessor and
 * returns a Float32 copy suitable for a GPU vertex buffer plus finite-f32
 * transform parameters. Missing transform fields use the glTF identity defaults.
 * An absent TextureInfo returns null; a present one with missing UV data rejects.
 */
import {
  prepareGltfTextureTransformGpuInputs,
  resolveGltfTextureTransform,
  type GltfTextureTransformDocument,
  type GltfTextureTransformGpuInputs,
} from './gltf-texture-transform.ts';
import type { StaticAttribute, StaticPrimitive } from '../gltf-static-mesh.ts';
import { hasValidatedQuantizedPosition } from '../gltf-quantized-position-provenance.ts';

export class GltfTextureTransformBindingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfTextureTransformBindingError';
  }
}

export interface GltfTextureTransformBinding {
  /** Index into the source glTF textures[] array. */
  readonly textureIndex: number;
  /** Selected TEXCOORD_n semantic after applying the extension override. */
  readonly texCoord: number;
  /** Float32 vertex UV copy for the selected semantic. */
  readonly uvValues: Float32Array;
  readonly vertexCount: number;
  /** Finite-f32 affine parameters with identity defaults already applied. */
  readonly transform: GltfTextureTransformGpuInputs;
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfTextureTransformBindingError(label + ' must be an object');
  }
  return value as JsonObject;
}

function validatePositionCount(primitive: JsonObject, attributes: JsonObject): number {
  const position = object(attributes.POSITION, 'POSITION');
  const quantized = hasValidatedQuantizedPosition(primitive as unknown as StaticPrimitive);
  if (!Number.isSafeInteger(position.count) || (position.count as number) <= 0 ||
      position.componentsPerElement !== 3 ||
      (!quantized && (position.componentType !== 5126 || position.normalized !== false)) ||
      !(position.values instanceof Float64Array) ||
      position.values.length !== (position.count as number) * 3) {
    throw new GltfTextureTransformBindingError('POSITION must be a valid FLOAT VEC3 accessor');
  }
  if (!(primitive.positions instanceof Float32Array) ||
      primitive.positions.length !== (position.count as number) * 3) {
    throw new GltfTextureTransformBindingError('StaticPrimitive.positions must match POSITION count');
  }
  for (let i = 0; i < primitive.positions.length; i += 1) {
    if (!Number.isFinite(primitive.positions[i]!)) {
      throw new GltfTextureTransformBindingError('StaticPrimitive.positions[' + i + '] must be finite');
    }
    if (quantized && (!Number.isFinite(position.values[i]!) || Math.fround(position.values[i]!) !== primitive.positions[i])) {
      throw new GltfTextureTransformBindingError('Decoded quantized POSITION must match StaticPrimitive.positions');
    }
  }
  return position.count as number;
}

function validateAttribute(value: unknown, semantic: string): StaticAttribute {
  const attribute = object(value, semantic);
  if (!(attribute.values instanceof Float64Array)) {
    throw new GltfTextureTransformBindingError(semantic + '.values must be a decoded Float64Array');
  }
  if (!Number.isSafeInteger(attribute.count) || (attribute.count as number) <= 0) {
    throw new GltfTextureTransformBindingError(semantic + '.count must be a positive safe integer');
  }
  if (attribute.componentsPerElement !== 2) {
    throw new GltfTextureTransformBindingError(semantic + ' must be a VEC2 accessor');
  }
  if (attribute.values.length !== (attribute.count as number) * 2) {
    throw new GltfTextureTransformBindingError(semantic + '.values length must equal count * 2');
  }
  const validFloat = attribute.componentType === 5126 && attribute.normalized === false;
  const validNormalizedInteger =
    (attribute.componentType === 5121 || attribute.componentType === 5123) &&
    attribute.normalized === true;
  if (!validFloat && !validNormalizedInteger) {
    throw new GltfTextureTransformBindingError(
      semantic + ' must be FLOAT VEC2 or normalized UNSIGNED_BYTE/UNSIGNED_SHORT VEC2',
    );
  }
  for (let i = 0; i < attribute.values.length; i += 1) {
    const value = attribute.values[i]!;
    if (!Number.isFinite(value)) {
      throw new GltfTextureTransformBindingError(semantic + '.values[' + i + '] must be finite');
    }
    if (validNormalizedInteger && (value < 0 || value > 1)) {
      throw new GltfTextureTransformBindingError(
        semantic + '.values[' + i + '] normalized unsigned value must be in [0, 1]',
      );
    }
  }
  return attribute as unknown as StaticAttribute;
}

/**
 * Resolve one optional TextureInfo against one imported StaticPrimitive.
 *
 * The caller invokes this separately for baseColor, metallicRoughness, normal,
 * occlusion, emissive, or extension texture slots because each slot may select
 * a different TEXCOORD_n and transform. No source attribute arrays are mutated.
 */
export function prepareGltfTextureTransformBinding(
  documentValue: GltfTextureTransformDocument,
  textureInfoValue: unknown,
  primitiveValue: StaticPrimitive,
): GltfTextureTransformBinding | null {
  if (textureInfoValue === undefined || textureInfoValue === null) return null;
  const document = object(documentValue, 'glTF document');
  const textures = document.textures;
  if (!Array.isArray(textures)) {
    throw new GltfTextureTransformBindingError('glTF textures must be an array for a GPU texture binding');
  }
  const primitive = object(primitiveValue, 'StaticPrimitive');
  const attributes = object(primitive.attributes, 'StaticPrimitive.attributes');
  const vertexCount = validatePositionCount(primitive, attributes);

  let descriptor;
  try {
    descriptor = resolveGltfTextureTransform(document, textureInfoValue);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new GltfTextureTransformBindingError(detail);
  }
  const textureInfo = object(textureInfoValue, 'textureInfo');
  const textureIndex = textureInfo.index;
  if (typeof textureIndex !== 'number' || textureIndex >= textures.length) {
    throw new GltfTextureTransformBindingError('textureInfo.index references a missing glTF texture');
  }

  const semantic = 'TEXCOORD_' + descriptor.texCoord;
  const uv = validateAttribute(attributes[semantic], semantic);
  if (uv.count !== vertexCount) {
    throw new GltfTextureTransformBindingError(
      semantic + '.count must match POSITION count ' + vertexCount,
    );
  }
  const transform = prepareGltfTextureTransformGpuInputs(descriptor);
  const uvValues = new Float32Array(uv.values.length);
  for (let i = 0; i < uv.values.length; i += 1) {
    const converted = Math.fround(uv.values[i]!);
    if (!Number.isFinite(converted)) {
      throw new GltfTextureTransformBindingError(semantic + '.values[' + i + '] is outside finite Float32 range');
    }
    uvValues[i] = converted;
  }
  return Object.freeze({
    textureIndex,
    texCoord: descriptor.texCoord,
    uvValues,
    vertexCount,
    transform,
  });
}
