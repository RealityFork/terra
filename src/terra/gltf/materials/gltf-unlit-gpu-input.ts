/**
 * ABI-neutral CPU/GPU contract for KHR_materials_unlit.
 *
 * Texture references identify the required color transfer function and UV set;
 * renderer code still owns image upload, sampling, blending, depth and culling.
 */
import type { GltfAlphaMode } from '../../materials/pbr.ts';
import type { GltfUnlitMaterialDescriptor, GltfUnlitTextureDescriptor } from './gltf-unlit-materials.ts';

export class GltfUnlitGpuInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfUnlitGpuInputError';
  }
}

export interface GltfUnlitGpuMaterialInputs {
  readonly sourceIndex: number;
  /** Linear base-color multiplier; values rounded to f32. */
  readonly baseColorFactor: readonly [number, number, number, number];
  readonly alphaMode: GltfAlphaMode;
  readonly alphaCutoff: number;
  /** true requires back-face culling disabled in the renderer pipeline. */
  readonly doubleSided: boolean;
  readonly baseColorTexture: null | {
    readonly textureIndex: number;
    readonly texCoord: 0;
    readonly colorSpace: 'srgb';
    readonly channels: 'rgba';
  };
}

export interface GltfUnlitTextureSamples {
  /** Sampled RGBA after hardware sRGB decode of RGB; alpha remains linear. */
  readonly baseColorTextureLinearRgba?: readonly [number, number, number, number];
  /** Decoded linear vertex COLOR_0, VEC3 or VEC4. VEC3 implies alpha 1. */
  readonly vertexColor?: ArrayLike<number>;
}

export interface GltfUnlitFragmentResult {
  /** Linear output RGB; alpha is preserved only for BLEND. */
  readonly rgba: readonly [number, number, number, number];
  /** true means discard before color/depth output (MASK only). */
  readonly discarded: boolean;
  readonly alphaBeforeMode: number;
}

function f32Unit(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new GltfUnlitGpuInputError(label + ' must be finite and in [0, 1]');
  }
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) throw new GltfUnlitGpuInputError(label + ' is not finite Float32');
  return rounded;
}

function f32Nonnegative(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new GltfUnlitGpuInputError(label + ' must be finite and non-negative');
  }
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) throw new GltfUnlitGpuInputError(label + ' is outside finite Float32 range');
  return rounded;
}

function textureRef(
  texture: GltfUnlitTextureDescriptor | null,
  textureCount: number,
): GltfUnlitGpuMaterialInputs['baseColorTexture'] {
  if (texture === null) return null;
  if (texture === undefined || typeof texture !== 'object') {
    throw new GltfUnlitGpuInputError('baseColorTexture must be a parsed texture descriptor');
  }
  if (!Number.isSafeInteger(texture.index) || texture.index < 0 || texture.index >= textureCount) {
    throw new GltfUnlitGpuInputError('baseColorTexture.index is outside the available texture array');
  }
  if (texture.texCoord !== 0 || texture.colorSpace !== 'srgb') {
    throw new GltfUnlitGpuInputError('baseColorTexture requires TEXCOORD_0 and sRGB sampling');
  }
  return Object.freeze({
    textureIndex: texture.index,
    texCoord: 0,
    colorSpace: 'srgb',
    channels: 'rgba',
  });
}

/** Prepare validated finite-f32 shader inputs; this does not create a bind group or pipeline. */
export function prepareGltfUnlitGpuMaterialInputs(
  descriptor: GltfUnlitMaterialDescriptor,
  textureCount: number,
): GltfUnlitGpuMaterialInputs {
  if (descriptor === null || typeof descriptor !== 'object') {
    throw new GltfUnlitGpuInputError('descriptor must be a parsed unlit material');
  }
  if (!Number.isSafeInteger(textureCount) || textureCount < 0) {
    throw new GltfUnlitGpuInputError('textureCount must be a non-negative safe integer');
  }
  if (!Number.isSafeInteger(descriptor.sourceIndex) || descriptor.sourceIndex < 0) {
    throw new GltfUnlitGpuInputError('sourceIndex must be a non-negative safe integer');
  }
  if (!Array.isArray(descriptor.baseColorFactor) || descriptor.baseColorFactor.length !== 4) {
    throw new GltfUnlitGpuInputError('baseColorFactor must be an RGBA tuple');
  }
  if (descriptor.alphaMode !== 'OPAQUE' && descriptor.alphaMode !== 'MASK' && descriptor.alphaMode !== 'BLEND') {
    throw new GltfUnlitGpuInputError('alphaMode is unsupported');
  }
  if (typeof descriptor.doubleSided !== 'boolean') {
    throw new GltfUnlitGpuInputError('doubleSided must be boolean');
  }
  const factor = Object.freeze([
    f32Unit(descriptor.baseColorFactor[0], 'baseColorFactor[0]'),
    f32Unit(descriptor.baseColorFactor[1], 'baseColorFactor[1]'),
    f32Unit(descriptor.baseColorFactor[2], 'baseColorFactor[2]'),
    f32Unit(descriptor.baseColorFactor[3], 'baseColorFactor[3]'),
  ] as const);
  return Object.freeze({
    sourceIndex: descriptor.sourceIndex,
    baseColorFactor: factor,
    alphaMode: descriptor.alphaMode,
    alphaCutoff: f32Nonnegative(descriptor.alphaCutoff, 'alphaCutoff'),
    doubleSided: descriptor.doubleSided,
    baseColorTexture: textureRef(descriptor.baseColorTexture, textureCount),
  });
}

function sampleRgba(value: unknown, label: string): readonly [number, number, number, number] {
  if (!Array.isArray(value) || value.length !== 4) {
    throw new GltfUnlitGpuInputError(label + ' is required as RGBA');
  }
  return Object.freeze([
    f32Unit(value[0], label + '[0]'),
    f32Unit(value[1], label + '[1]'),
    f32Unit(value[2], label + '[2]'),
    f32Unit(value[3], label + '[3]'),
  ] as const);
}

function vertexRgba(value: ArrayLike<number> | undefined): readonly [number, number, number, number] {
  if (value === undefined) return [1, 1, 1, 1];
  if (value === null || typeof value !== 'object' || (value.length !== 3 && value.length !== 4)) {
    throw new GltfUnlitGpuInputError('vertexColor must contain VEC3 or VEC4 values');
  }
  return Object.freeze([
    f32Unit(value[0], 'vertexColor[0]'),
    f32Unit(value[1], 'vertexColor[1]'),
    f32Unit(value[2], 'vertexColor[2]'),
    value.length === 4 ? f32Unit(value[3], 'vertexColor[3]') : 1,
  ] as const);
}

/**
 * CPU oracle for the fragment contract. RGB texture samples are already linear
 * (as with an sRGB GPU view); factor and vertex color are linear multipliers.
 * OPAQUE ignores computed alpha, MASK discards below cutoff and writes alpha 1,
 * and BLEND preserves the computed alpha for normal over-compositing.
 */
export function evaluateGltfUnlitMaterial(
  material: GltfUnlitGpuMaterialInputs,
  samples: GltfUnlitTextureSamples = {},
): GltfUnlitFragmentResult {
  if (material === null || typeof material !== 'object' ||
      !Array.isArray(material.baseColorFactor) || material.baseColorFactor.length !== 4) {
    throw new GltfUnlitGpuInputError('material must be prepared unlit GPU inputs');
  }
  if (samples === null || typeof samples !== 'object') {
    throw new GltfUnlitGpuInputError('samples must be an object');
  }
  let texture: readonly [number, number, number, number] = [1, 1, 1, 1];
  if (material.baseColorTexture === null) {
    if (samples.baseColorTextureLinearRgba !== undefined) {
      throw new GltfUnlitGpuInputError('baseColorTextureLinearRgba supplied without baseColorTexture');
    }
  } else {
    texture = sampleRgba(samples.baseColorTextureLinearRgba, 'baseColorTextureLinearRgba');
  }
  const vertex = vertexRgba(samples.vertexColor);
  const multiplied = (factor: number, texel: number, color: number) =>
    Math.fround(Math.fround(Math.fround(factor * texel) * color));
  const rgb = [
    multiplied(material.baseColorFactor[0], texture[0], vertex[0]),
    multiplied(material.baseColorFactor[1], texture[1], vertex[1]),
    multiplied(material.baseColorFactor[2], texture[2], vertex[2]),
  ] as const;
  const alpha = multiplied(material.baseColorFactor[3], texture[3], vertex[3]);
  const discarded = material.alphaMode === 'MASK' && alpha < material.alphaCutoff;
  const outputAlpha = material.alphaMode === 'BLEND' ? alpha : 1;
  return Object.freeze({
    rgba: Object.freeze([rgb[0], rgb[1], rgb[2], outputAlpha] as const),
    discarded,
    alphaBeforeMode: alpha,
  });
}

/** Standard sRGB EOTF, useful for CPU texture oracles; GPU sRGB sampling does this conversion. */
export function srgbChannelToLinear(value: number): number {
  const encoded = f32Unit(value, 'sRGB channel');
  const linear = encoded <= 0.04045
    ? encoded / 12.92
    : Math.pow((encoded + 0.055) / 1.055, 2.4);
  const rounded = Math.fround(linear);
  if (!Number.isFinite(rounded)) throw new GltfUnlitGpuInputError('linearized sRGB channel is not finite');
  return rounded;
}
