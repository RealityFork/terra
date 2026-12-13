import type {
  GltfClearcoatMaterialDescriptor,
  GltfClearcoatNormalTextureDescriptor,
  GltfClearcoatTextureDescriptor,
} from './gltf-clearcoat-materials.ts';

export class GltfClearcoatGpuInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfClearcoatGpuInputError';
  }
}

export interface GltfClearcoatGpuTextureInput {
  /** Texture index for the caller's resolved texture array. */
  readonly textureIndex: number;
  readonly texCoord: 0;
  readonly colorSpace: 'linear';
  /** Channel required by KHR_materials_clearcoat. */
  readonly channel: 'r' | 'g' | 'rgb';
  /** Normal map scale; only present for the normal texture input. */
  readonly scale?: number;
}

/**
 * Named, ABI-neutral values for a later renderer to pack as it chooses. Values
 * have already been rounded to finite Float32 so they can be uploaded safely.
 */
export interface GltfClearcoatGpuUniformInputs {
  readonly clearcoatFactor: number;
  readonly clearcoatRoughnessFactor: number;
  readonly clearcoatNormalScale: number;
}

export interface GltfClearcoatGpuMaterialInputs {
  readonly sourceIndex: number | null;
  readonly uniforms: GltfClearcoatGpuUniformInputs;
  readonly textures: {
    readonly clearcoat: GltfClearcoatGpuTextureInput | null;
    readonly roughness: GltfClearcoatGpuTextureInput | null;
    readonly normal: GltfClearcoatGpuTextureInput | null;
  };
  /** Missing clearcoatTexture.r and clearcoatRoughnessTexture.g sample as 1. */
  readonly missingTextureChannelDefaults: {
    readonly clearcoatR: 1;
    readonly clearcoatRoughnessG: 1;
  };
}

function float32Unit(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new GltfClearcoatGpuInputError(label + ' must be finite and in [0, 1]');
  }
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) {
    throw new GltfClearcoatGpuInputError(label + ' is outside finite Float32 range');
  }
  return rounded;
}

function float32Finite(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new GltfClearcoatGpuInputError(label + ' must be finite');
  }
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) {
    throw new GltfClearcoatGpuInputError(label + ' is outside finite Float32 range');
  }
  return rounded;
}

function textureReference(
  texture: GltfClearcoatTextureDescriptor,
  textureCount: number,
  label: string,
): { readonly textureIndex: number; readonly texCoord: 0; readonly colorSpace: 'linear' } {
  if (texture === null || texture === undefined || typeof texture !== 'object') {
    throw new GltfClearcoatGpuInputError(label + ' must be a validated clearcoat texture descriptor');
  }
  if (!Number.isSafeInteger(texture.index) || texture.index < 0 || texture.index >= textureCount) {
    throw new GltfClearcoatGpuInputError(label + '.index is outside the available texture array');
  }
  if (texture.texCoord !== 0) {
    throw new GltfClearcoatGpuInputError(label + '.texCoord is unsupported; only TEXCOORD_0 is available');
  }
  if (texture.colorSpace !== 'linear') {
    throw new GltfClearcoatGpuInputError(label + '.colorSpace must be linear');
  }
  return {
    textureIndex: texture.index,
    texCoord: 0,
    colorSpace: 'linear',
  };
}

function channelTextureInput(
  texture: GltfClearcoatTextureDescriptor | null,
  textureCount: number,
  channel: 'r' | 'g',
  label: string,
): GltfClearcoatGpuTextureInput | null {
  if (texture === null) return null;
  return Object.freeze({ ...textureReference(texture, textureCount, label), channel });
}

function normalTextureInput(
  texture: GltfClearcoatNormalTextureDescriptor | null,
  textureCount: number,
  label: string,
): GltfClearcoatGpuTextureInput | null {
  if (texture === null) return null;
  const reference = textureReference(texture, textureCount, label);
  const scale = float32Finite(texture.scale, label + '.scale');
  return Object.freeze({ ...reference, channel: 'rgb' as const, scale });
}

/**
 * Convert a parsed clearcoat descriptor into neutral GPU upload inputs. The
 * result names channel selections and linear texture indexes but contains no
 * GPU objects and does not prescribe bind-group slots, byte offsets, or shader
 * uniform packing.
 */
export function prepareGltfClearcoatGpuMaterialInputs(
  descriptor: GltfClearcoatMaterialDescriptor,
  textureCount: number,
): GltfClearcoatGpuMaterialInputs {
  if (descriptor === null || typeof descriptor !== 'object') {
    throw new GltfClearcoatGpuInputError('descriptor must be an object');
  }
  if (!Number.isSafeInteger(textureCount) || textureCount < 0) {
    throw new GltfClearcoatGpuInputError('textureCount must be a non-negative safe integer');
  }
  if (descriptor.sourceIndex !== null &&
      (!Number.isSafeInteger(descriptor.sourceIndex) || descriptor.sourceIndex < 0)) {
    throw new GltfClearcoatGpuInputError('sourceIndex must be null or a non-negative safe integer');
  }

  const uniforms = Object.freeze({
    clearcoatFactor: float32Unit(descriptor.clearcoatFactor, 'clearcoatFactor'),
    clearcoatRoughnessFactor: float32Unit(descriptor.clearcoatRoughnessFactor, 'clearcoatRoughnessFactor'),
    clearcoatNormalScale: descriptor.clearcoatNormalTexture === null
      ? 1
      : float32Finite(descriptor.clearcoatNormalTexture.scale, 'clearcoatNormalTexture.scale'),
  });
  const textures = Object.freeze({
    clearcoat: channelTextureInput(descriptor.clearcoatTexture, textureCount, 'r', 'clearcoatTexture'),
    roughness: channelTextureInput(descriptor.clearcoatRoughnessTexture, textureCount, 'g', 'clearcoatRoughnessTexture'),
    normal: normalTextureInput(descriptor.clearcoatNormalTexture, textureCount, 'clearcoatNormalTexture'),
  });

  return Object.freeze({
    sourceIndex: descriptor.sourceIndex,
    uniforms,
    textures,
    missingTextureChannelDefaults: Object.freeze({
      clearcoatR: 1 as const,
      clearcoatRoughnessG: 1 as const,
    }),
  });
}
