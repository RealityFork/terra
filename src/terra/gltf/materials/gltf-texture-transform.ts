/**
 * CPU parsing and standalone UV math for KHR_texture_transform.
 *
 * The returned texCoord is the extension override when present, otherwise the
 * TextureInfo texCoord/default 0. Callers still need to bind the corresponding
 * TEXCOORD_n accessor. This module does not modify geometry or bind GPU state.
 *
 * Khronos source:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_texture_transform
 */
export const KHR_TEXTURE_TRANSFORM = 'KHR_texture_transform' as const;

export interface GltfTextureTransformDocument {
  textures?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfTextureTransformDescriptor {
  readonly offset: readonly [number, number];
  readonly rotation: number;
  readonly scale: readonly [number, number];
  readonly texCoord: number;
  readonly transformed: boolean;
}

export interface GltfTextureTransformGpuInputs {
  readonly offset: readonly [number, number];
  readonly rotation: number;
  readonly scale: readonly [number, number];
  readonly texCoord: number;
}

export class GltfTextureTransformError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfTextureTransformError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfTextureTransformError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfTextureTransformError(label + ' must be an array');
  return value;
}

function extensionNames(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  const values = array(value, label);
  const seen = new Set<string>();
  const result: string[] = [];
  for (let i = 0; i < values.length; i += 1) {
    const name = values[i];
    if (typeof name !== 'string' || name.length === 0) {
      throw new GltfTextureTransformError(label + '[' + i + '] must be a non-empty string');
    }
    if (seen.has(name)) throw new GltfTextureTransformError(label + ' entries must be unique');
    seen.add(name);
    result.push(name);
  }
  return result;
}

function finiteNumber(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new GltfTextureTransformError(label + ' must be a finite number');
  }
  return value;
}

function nonNegativeIndex(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfTextureTransformError(label + ' must be a non-negative safe integer');
  }
  return value;
}

function vec2(value: unknown, label: string, fallback: readonly [number, number]): readonly [number, number] {
  if (value === undefined) return Object.freeze([fallback[0], fallback[1]] as const);
  if (!Array.isArray(value) || value.length !== 2) {
    throw new GltfTextureTransformError(label + ' must be an array of exactly 2 numbers');
  }
  return Object.freeze([
    finiteNumber(value[0], label + '[0]'),
    finiteNumber(value[1], label + '[1]'),
  ] as const);
}

function validateDeclarations(documentValue: GltfTextureTransformDocument, present: boolean): void {
  const document = object(documentValue, 'glTF document');
  const used = extensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = extensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfTextureTransformError('extensionsRequired extension "' + name + '" must also be listed in extensionsUsed');
    }
    if (name !== KHR_TEXTURE_TRANSFORM) {
      throw new GltfTextureTransformError('Unsupported required glTF extension "' + name + '"');
    }
  }
  if (present && !used.includes(KHR_TEXTURE_TRANSFORM)) {
    throw new GltfTextureTransformError('TextureInfo using KHR_texture_transform must declare it in extensionsUsed');
  }
}

/**
 * Parse one core/extension TextureInfo object. Transform numbers are finite but
 * otherwise unbounded, as specified; GPU conversion may reject values outside f32.
 */
export function resolveGltfTextureTransform(
  documentValue: GltfTextureTransformDocument,
  textureInfoValue: unknown,
): GltfTextureTransformDescriptor {
  const textureInfo = object(textureInfoValue, 'textureInfo');
  const document = object(documentValue, 'glTF document');
  const textureIndex = nonNegativeIndex(textureInfo.index, 'textureInfo.index');
  if (document.textures !== undefined) {
    const textures = array(document.textures, 'textures');
    if (textureIndex >= textures.length) {
      throw new GltfTextureTransformError('textureInfo.index references a missing textures[] entry');
    }
  }
  const baseTexCoord = textureInfo.texCoord === undefined ? 0 : nonNegativeIndex(textureInfo.texCoord, 'textureInfo.texCoord');
  const rawExtensions = textureInfo.extensions === undefined
    ? {}
    : object(textureInfo.extensions, 'textureInfo.extensions');
  const extensionNamesOnInfo = Object.keys(rawExtensions);
  for (const name of extensionNamesOnInfo) {
    if (name !== KHR_TEXTURE_TRANSFORM) {
      throw new GltfTextureTransformError('Unsupported textureInfo extension "' + name + '"');
    }
  }

  const hasTransform = Object.prototype.hasOwnProperty.call(rawExtensions, KHR_TEXTURE_TRANSFORM);
  validateDeclarations(documentValue, hasTransform);
  if (!hasTransform) {
    return Object.freeze({
      offset: Object.freeze([0, 0] as const),
      rotation: 0,
      scale: Object.freeze([1, 1] as const),
      texCoord: baseTexCoord,
      transformed: false,
    });
  }

  const label = 'textureInfo.extensions.' + KHR_TEXTURE_TRANSFORM;
  const transform = object(rawExtensions[KHR_TEXTURE_TRANSFORM], label);
  for (const name of Object.keys(transform)) {
    if (name !== 'offset' && name !== 'rotation' && name !== 'scale' &&
        name !== 'texCoord' && name !== 'extensions' && name !== 'extras') {
      throw new GltfTextureTransformError(label + ' has unsupported property "' + name + '"');
    }
  }
  if (transform.extensions !== undefined) {
    const nested = object(transform.extensions, label + '.extensions');
    if (Object.keys(nested).length > 0) {
      throw new GltfTextureTransformError(label + '.extensions are unsupported: ' + Object.keys(nested).join(', '));
    }
  }
  const offset = vec2(transform.offset, label + '.offset', [0, 0]);
  const scale = vec2(transform.scale, label + '.scale', [1, 1]);
  const rotation = transform.rotation === undefined ? 0 : finiteNumber(transform.rotation, label + '.rotation');
  const texCoord = transform.texCoord === undefined
    ? baseTexCoord
    : nonNegativeIndex(transform.texCoord, label + '.texCoord');

  return Object.freeze({ offset, rotation, scale, texCoord, transformed: true });
}

function validateUv(value: ArrayLike<number>): readonly [number, number] {
  if (value === null || typeof value !== 'object' || value.length !== 2) {
    throw new GltfTextureTransformError('uv must contain exactly two coordinates');
  }
  return Object.freeze([
    finiteNumber(value[0], 'uv[0]'),
    finiteNumber(value[1], 'uv[1]'),
  ] as const);
}

/** CPU oracle for offset + R(rotation) * (uv * scale); glTF retains upper-left UV origin. */
export function transformGltfUv(
  uvValue: ArrayLike<number>,
  transform: GltfTextureTransformDescriptor,
): readonly [number, number] {
  const uv = validateUv(uvValue);
  if (transform === null || typeof transform !== 'object' ||
      !Array.isArray(transform.offset) || transform.offset.length !== 2 ||
      !Array.isArray(transform.scale) || transform.scale.length !== 2) {
    throw new GltfTextureTransformError('transform must be a parsed TextureInfo transform');
  }
  const offset = vec2(transform.offset, 'transform.offset', [0, 0]);
  const scale = vec2(transform.scale, 'transform.scale', [1, 1]);
  const rotation = finiteNumber(transform.rotation, 'transform.rotation');
  const x = uv[0] * scale[0];
  const y = uv[1] * scale[1];
  const cosine = Math.cos(rotation);
  const sine = Math.sin(rotation);
  const resultX = offset[0] + cosine * x - sine * y;
  const resultY = offset[1] + sine * x + cosine * y;
  if (!Number.isFinite(resultX) || !Number.isFinite(resultY)) {
    throw new GltfTextureTransformError('transformed UV is not finite');
  }
  return Object.freeze([resultX, resultY] as const);
}

function f32(value: number, label: string): number {
  const result = Math.fround(value);
  if (!Number.isFinite(result)) {
    throw new GltfTextureTransformError(label + ' is outside finite Float32 range');
  }
  if (value !== 0 && result === 0) {
    throw new GltfTextureTransformError(label + ' underflows to zero in Float32');
  }
  return result;
}

/** Convert parser values to finite-f32 uniforms for a GPU implementation. */
export function prepareGltfTextureTransformGpuInputs(
  transform: GltfTextureTransformDescriptor,
): GltfTextureTransformGpuInputs {
  if (transform === null || typeof transform !== 'object') {
    throw new GltfTextureTransformError('transform must be a parsed TextureInfo transform');
  }
  const texCoord = nonNegativeIndex(transform.texCoord, 'transform.texCoord');
  return Object.freeze({
    offset: Object.freeze([
      f32(finiteNumber(transform.offset?.[0], 'transform.offset[0]'), 'transform.offset[0]'),
      f32(finiteNumber(transform.offset?.[1], 'transform.offset[1]'), 'transform.offset[1]'),
    ] as const),
    rotation: f32(finiteNumber(transform.rotation, 'transform.rotation'), 'transform.rotation'),
    scale: Object.freeze([
      f32(finiteNumber(transform.scale?.[0], 'transform.scale[0]'), 'transform.scale[0]'),
      f32(finiteNumber(transform.scale?.[1], 'transform.scale[1]'), 'transform.scale[1]'),
    ] as const),
    texCoord,
  });
}

/** WGSL affine UV transform matching the Khronos column-vector matrix order. */
export const TERRA_GLTF_TEXTURE_TRANSFORM_WGSL = [
  'fn terraGltfTransformTextureUv(uv: vec2<f32>, offset: vec2<f32>, scale: vec2<f32>, rotation: f32) -> vec2<f32> {',
  '  let scaled = uv * scale;',
  '  let c = cos(rotation);',
  '  let s = sin(rotation);',
  '  return offset + vec2<f32>(c * scaled.x - s * scaled.y, s * scaled.x + c * scaled.y);',
  '}',
].join('\n');
