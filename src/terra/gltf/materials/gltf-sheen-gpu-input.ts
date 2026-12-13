import {
  evaluateTerraGltfSheenDirect,
  type TerraGltfSheenInput,
  type TerraGltfSheenResult,
  type TerraGltfSheenVec3,
} from './gltf-sheen.ts';
import type {
  GltfSheenMaterialDescriptor,
  GltfSheenTextureDescriptor,
} from './gltf-sheen-materials.ts';

export class GltfSheenGpuInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSheenGpuInputError';
  }
}

export interface GltfSheenGpuTextureInput {
  readonly textureIndex: number;
  readonly texCoord: 0;
  readonly colorSpace: 'srgb' | 'linear';
  readonly channel: 'rgb' | 'a';
}

export interface GltfSheenGpuUniformInputs {
  readonly sheenColorFactor: TerraGltfSheenVec3;
  readonly sheenRoughnessFactor: number;
}

export interface GltfSheenGpuMaterialInputs {
  readonly sourceIndex: number | null;
  readonly uniforms: GltfSheenGpuUniformInputs;
  readonly textures: {
    readonly color: GltfSheenGpuTextureInput | null;
    readonly roughness: GltfSheenGpuTextureInput | null;
  };
  /** Neutral multiplicative channel values when the corresponding map is absent. */
  readonly missingTextureDefaults: {
    readonly colorRgb: TerraGltfSheenVec3;
    readonly roughnessAlpha: 1;
  };
}

export interface GltfSheenTextureSamples {
  /** RGB sample after sRGB texture decoding, in linear [0,1]. Required when color map exists. */
  readonly sheenColorLinearRgb?: TerraGltfSheenVec3;
  /** Alpha sample from the linear roughness map. Required when roughness map exists. */
  readonly sheenRoughnessAlpha?: number;
}

export interface GltfSheenEffectiveParameters {
  readonly sheenColor: TerraGltfSheenVec3;
  readonly sheenRoughness: number;
}

function unit(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new GltfSheenGpuInputError(label + ' must be finite and in [0, 1]');
  }
  const f32 = Math.fround(value);
  if (!Number.isFinite(f32)) throw new GltfSheenGpuInputError(label + ' is not representable as finite Float32');
  return f32;
}

function textureReference(
  texture: GltfSheenTextureDescriptor | null,
  textureCount: number,
  channel: 'rgb' | 'a',
  expectedColorSpace: 'srgb' | 'linear',
  label: string,
): GltfSheenGpuTextureInput | null {
  if (texture === null) return null;
  if (texture === undefined || typeof texture !== 'object') {
    throw new GltfSheenGpuInputError(label + ' must be a validated sheen texture descriptor');
  }
  if (!Number.isSafeInteger(texture.index) || texture.index < 0 || texture.index >= textureCount) {
    throw new GltfSheenGpuInputError(label + '.index is outside the available texture array');
  }
  if (texture.texCoord !== 0) {
    throw new GltfSheenGpuInputError(label + '.texCoord is unsupported; only TEXCOORD_0 is available');
  }
  if (texture.colorSpace !== expectedColorSpace) {
    throw new GltfSheenGpuInputError(label + '.colorSpace must be ' + expectedColorSpace);
  }
  return Object.freeze({
    textureIndex: texture.index,
    texCoord: 0,
    colorSpace: expectedColorSpace,
    channel,
  });
}

/** Prepare named, ABI-neutral factors and texture channel references for a later renderer. */
export function prepareGltfSheenGpuMaterialInputs(
  descriptor: GltfSheenMaterialDescriptor,
  textureCount: number,
): GltfSheenGpuMaterialInputs {
  if (descriptor === null || typeof descriptor !== 'object') {
    throw new GltfSheenGpuInputError('descriptor must be an object');
  }
  if (!Number.isSafeInteger(textureCount) || textureCount < 0) {
    throw new GltfSheenGpuInputError('textureCount must be a non-negative safe integer');
  }
  if (descriptor.sourceIndex !== null &&
      (!Number.isSafeInteger(descriptor.sourceIndex) || descriptor.sourceIndex < 0)) {
    throw new GltfSheenGpuInputError('sourceIndex must be null or a non-negative safe integer');
  }
  if (!Array.isArray(descriptor.sheenColorFactor) || descriptor.sheenColorFactor.length !== 3) {
    throw new GltfSheenGpuInputError('sheenColorFactor must be an RGB tuple');
  }
  const colorFactor = Object.freeze([
    unit(descriptor.sheenColorFactor[0], 'sheenColorFactor[0]'),
    unit(descriptor.sheenColorFactor[1], 'sheenColorFactor[1]'),
    unit(descriptor.sheenColorFactor[2], 'sheenColorFactor[2]'),
  ] as const);
  const uniforms = Object.freeze({
    sheenColorFactor: colorFactor,
    sheenRoughnessFactor: unit(descriptor.sheenRoughnessFactor, 'sheenRoughnessFactor'),
  });
  const textures = Object.freeze({
    color: textureReference(descriptor.sheenColorTexture, textureCount, 'rgb', 'srgb', 'sheenColorTexture'),
    roughness: textureReference(descriptor.sheenRoughnessTexture, textureCount, 'a', 'linear', 'sheenRoughnessTexture'),
  });
  return Object.freeze({
    sourceIndex: descriptor.sourceIndex,
    uniforms,
    textures,
    missingTextureDefaults: Object.freeze({
      colorRgb: Object.freeze([1, 1, 1] as const),
      roughnessAlpha: 1 as const,
    }),
  });
}

/**
 * Resolve parsed sheen factors and already-sampled texture channels using the
 * glTF equations. Color map samples must already be linearized by the caller;
 * both the sample and factor multiplication are rounded to Float32 to match a
 * shader consuming f32 uniforms/texture values.
 */
export function resolveGltfSheenEffectiveParameters(
  material: GltfSheenGpuMaterialInputs,
  samples: GltfSheenTextureSamples = {},
): GltfSheenEffectiveParameters {
  if (material === null || typeof material !== 'object' ||
      material.uniforms === null || typeof material.uniforms !== 'object' ||
      material.textures === null || typeof material.textures !== 'object') {
    throw new GltfSheenGpuInputError('material must be prepared sheen GPU inputs');
  }
  if (samples === null || typeof samples !== 'object') {
    throw new GltfSheenGpuInputError('samples must be an object');
  }
  const colorTexture = material.textures.color;
  const roughnessTexture = material.textures.roughness;

  let sampleColor: TerraGltfSheenVec3 = [1, 1, 1];
  if (colorTexture === null) {
    if (samples.sheenColorLinearRgb !== undefined) {
      throw new GltfSheenGpuInputError('sheenColorLinearRgb supplied without sheenColorTexture');
    }
  } else {
    const value = samples.sheenColorLinearRgb;
    if (!Array.isArray(value) || value.length !== 3) {
      throw new GltfSheenGpuInputError('sheenColorLinearRgb is required as RGB for sheenColorTexture');
    }
    sampleColor = [
      unit(value[0], 'sheenColorLinearRgb[0]'),
      unit(value[1], 'sheenColorLinearRgb[1]'),
      unit(value[2], 'sheenColorLinearRgb[2]'),
    ];
  }

  let sampleRoughness = 1;
  if (roughnessTexture === null) {
    if (samples.sheenRoughnessAlpha !== undefined) {
      throw new GltfSheenGpuInputError('sheenRoughnessAlpha supplied without sheenRoughnessTexture');
    }
  } else {
    if (samples.sheenRoughnessAlpha === undefined) {
      throw new GltfSheenGpuInputError('sheenRoughnessAlpha is required for sheenRoughnessTexture');
    }
    sampleRoughness = unit(samples.sheenRoughnessAlpha, 'sheenRoughnessAlpha');
  }

  const sheenColor = Object.freeze([
    Math.fround(material.uniforms.sheenColorFactor[0] * sampleColor[0]),
    Math.fround(material.uniforms.sheenColorFactor[1] * sampleColor[1]),
    Math.fround(material.uniforms.sheenColorFactor[2] * sampleColor[2]),
  ] as const);
  const sheenRoughness = Math.fround(material.uniforms.sheenRoughnessFactor * sampleRoughness);
  if (!sheenColor.every(Number.isFinite) || !Number.isFinite(sheenRoughness)) {
    throw new GltfSheenGpuInputError('resolved sheen parameters are not finite Float32 values');
  }
  return Object.freeze({ sheenColor, sheenRoughness });
}

/** Parse/prepare plus direct CPU sheen reference evaluation; this does not create GPU bindings. */
export function evaluateGltfSheenMaterialDirect(
  baseInput: Omit<TerraGltfSheenInput, 'sheenColor' | 'sheenRoughness'>,
  material: GltfSheenGpuMaterialInputs,
  samples: GltfSheenTextureSamples = {},
): TerraGltfSheenResult & GltfSheenEffectiveParameters {
  const effective = resolveGltfSheenEffectiveParameters(material, samples);
  const result = evaluateTerraGltfSheenDirect({
    ...baseInput,
    sheenColor: effective.sheenColor,
    sheenRoughness: effective.sheenRoughness,
  });
  return Object.freeze({ ...result, ...effective });
}
