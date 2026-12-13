/**
 * Transactional, bounded GPU texture owner for the standalone clearcoat texture
 * plan. It uploads only referenced glTF textures as linear data maps, creates
 * each texture index independently (including its own sampler/mip policy), and
 * owns the resulting TerraTexture objects.
 *
 * Budget accounting includes allocated RGBA8 mip texel storage and the
 * per-mip 16-byte parameter buffers used by Terra's mip generator. It excludes
 * driver-private pipeline/sampler bookkeeping and decoded ImageBitmap memory;
 * image decoding limits remain owned by resolveGltfTextureImages().
 */
import {
  resolveGltfTextureImages,
  type GltfImageDocument,
  type GltfImageOptions,
  type GltfImageResolution,
  type GltfTextureImageDescriptor,
} from '../gltf-images.ts';
import {
  uploadImageBitmap,
  uploadImageBitmapWithMipmaps,
  type GltfSamplerSettings,
  type TerraTexture,
} from '../../materials/texture.ts';
import type {
  GltfClearcoatTextureMaterialInput,
  GltfClearcoatTextureSlotInput,
} from './gltf-clearcoat-texture-pbr.ts';

export const TERRA_GLTF_CLEARCOAT_TEXTURE_OWNER_DEFAULT_GPU_BYTES = 64 * 1024 * 1024;
export const TERRA_GLTF_CLEARCOAT_TEXTURE_OWNER_DEFAULT_MAX_TEXTURES = 64;
const MIP_FILTERS = new Set([9984, 9985, 9986, 9987]);
const MIP_PARAMETER_BYTES = 16;

export type TerraClearcoatImageBitmapFactory =
  (blob: Blob, options: ImageBitmapOptions) => Promise<ImageBitmap>;

export interface TerraClearcoatDataImageOptions extends Omit<GltfImageOptions, 'createImageBitmap'> {
  /** Test/host injection; must honor the supplied no-conversion/no-premultiplication options. */
  readonly createImageBitmap?: TerraClearcoatImageBitmapFactory;
}

/**
 * Resolve clearcoat data textures with ImageBitmap color conversion disabled
 * and alpha premultiplication disabled. The subsequent shared upload helper
 * still requests an sRGB external-copy destination before storing into linear
 * rgba8unorm. The tested contract is limited to the fixture's untagged 8-bit
 * PNG channel values; arbitrary embedded ICC/profile data is not normalized or
 * rejected and is outside this standalone path's guarantee. This is not full
 * color-managed glTF data-texture support.
 */
export function resolveTerraGltfClearcoatDataImages(
  document: GltfImageDocument,
  buffers: readonly Uint8Array[],
  options: TerraClearcoatDataImageOptions = {},
): Promise<GltfImageResolution> {
  const { createImageBitmap: injectedFactory, ...imageOptions } = options;
  const factory = injectedFactory ?? globalThis.createImageBitmap?.bind(globalThis);
  if (!factory) {
    throw new TerraGltfClearcoatTextureOwnerError(
      'createImageBitmap is unavailable; inject a clearcoat data-image decoder',
    );
  }
  return resolveGltfTextureImages(document, buffers, {
    ...imageOptions,
    createImageBitmap: (blob) => factory(blob, {
      colorSpaceConversion: 'none',
      premultiplyAlpha: 'none',
    }),
  });
}

export class TerraGltfClearcoatTextureOwnerError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraGltfClearcoatTextureOwnerError';
  }
}

export interface TerraGltfClearcoatTextureOwner {
  readonly gpuByteLength: number;
  readonly textureCount: number;
  readonly isDisposed: boolean;
  readonly isDeviceLost: boolean;
  /** Borrowed texture resource; it is destroyed when this owner is disposed. */
  getTexture(textureIndex: number): TerraTexture;
  /** Immediate, idempotent destruction. Caller must have fenced submitted draws first. */
  dispose(): void;
  /** Waits for prior queue work before destroying the owned texture resources. */
  disposeAfterSubmittedWork(): Promise<void>;
}

export interface TerraGltfClearcoatTextureOwnerOptions {
  readonly maxGpuBytes?: number;
  readonly reservedGpuBytes?: number;
  readonly maxTextureCount?: number;
}

interface PlannedUpload {
  readonly textureIndex: number;
  readonly descriptor: GltfTextureImageDescriptor;
  readonly sampler: GltfSamplerSettings;
  readonly needsMipmaps: boolean;
  readonly byteLength: number;
}

function checkedLimit(value: number, label: string, allowZero = false): number {
  if (!Number.isSafeInteger(value) || value < (allowZero ? 0 : 1)) {
    throw new TerraGltfClearcoatTextureOwnerError(label + ' must be a ' +
      (allowZero ? 'non-negative' : 'positive') + ' safe integer');
  }
  return value;
}

function mipLevelCount(width: number, height: number): number {
  return Math.floor(Math.log2(Math.max(width, height))) + 1;
}

function estimateTextureBytes(width: number, height: number, needsMipmaps: boolean): number {
  let levels = needsMipmaps ? mipLevelCount(width, height) : 1;
  let w = width;
  let h = height;
  let bytes = 0;
  for (let level = 0; level < levels; level += 1) {
    const levelPixels = w * h;
    if (!Number.isSafeInteger(levelPixels) || levelPixels < 1 || bytes > Number.MAX_SAFE_INTEGER - levelPixels * 4) {
      throw new TerraGltfClearcoatTextureOwnerError('clearcoat texture storage estimate overflowed safe integer bounds');
    }
    bytes += levelPixels * 4;
    if (level + 1 < levels) {
      w = Math.max(1, Math.floor(w / 2));
      h = Math.max(1, Math.floor(h / 2));
    }
  }
  if (needsMipmaps) {
    const transient = (levels - 1) * MIP_PARAMETER_BYTES;
    if (!Number.isSafeInteger(transient) || bytes > Number.MAX_SAFE_INTEGER - transient) {
      throw new TerraGltfClearcoatTextureOwnerError('clearcoat mip parameter storage estimate overflowed safe integer bounds');
    }
    bytes += transient;
  }
  return bytes;
}

function collectTextureIndices(materials: readonly GltfClearcoatTextureMaterialInput[]): Map<number, GltfClearcoatTextureSlotInput> {
  if (!Array.isArray(materials)) throw new TerraGltfClearcoatTextureOwnerError('materials must be an array');
  const textures = new Map<number, GltfClearcoatTextureSlotInput>();
  for (let materialIndex = 0; materialIndex < materials.length; materialIndex += 1) {
    const material = materials[materialIndex];
    if (!material || typeof material !== 'object' || material.abiBytes !== 112) {
      throw new TerraGltfClearcoatTextureOwnerError('materials[' + materialIndex + '] must use the standalone 112-byte clearcoat ABI');
    }
    const slots: readonly (readonly [string, GltfClearcoatTextureSlotInput | null])[] = [
      ['clearcoat', material.textures.clearcoat],
      ['roughness', material.textures.roughness],
      ['normal', material.textures.normal],
    ];
    for (const [slotName, slot] of slots) {
      if (slot === null) continue;
      if (slot.colorSpace !== 'linear' || slot.texCoord !== 0 ||
          !Number.isSafeInteger(slot.textureIndex) || slot.textureIndex < 0) {
        throw new TerraGltfClearcoatTextureOwnerError('materials[' + materialIndex + '].' + slotName +
          ' must be a valid linear TEXCOORD_0 texture reference');
      }
      const previous = textures.get(slot.textureIndex);
      if (previous && (previous.colorSpace !== slot.colorSpace || previous.texCoord !== slot.texCoord)) {
        throw new TerraGltfClearcoatTextureOwnerError('texture index ' + slot.textureIndex + ' has conflicting texture semantics');
      }
      if (!previous) textures.set(slot.textureIndex, slot);
    }
  }
  return textures;
}

function preflightUploads(
  device: GPUDevice,
  imageResolution: GltfImageResolution,
  materials: readonly GltfClearcoatTextureMaterialInput[],
  options: TerraGltfClearcoatTextureOwnerOptions,
): { uploads: PlannedUpload[]; gpuByteLength: number } {
  if (!imageResolution || !Array.isArray(imageResolution.textures)) {
    throw new TerraGltfClearcoatTextureOwnerError('resolved glTF image set is required');
  }
  const maxGpuBytes = checkedLimit(options.maxGpuBytes ?? TERRA_GLTF_CLEARCOAT_TEXTURE_OWNER_DEFAULT_GPU_BYTES, 'maxGpuBytes');
  const reservedGpuBytes = checkedLimit(options.reservedGpuBytes ?? 0, 'reservedGpuBytes', true);
  const maxTextureCount = checkedLimit(options.maxTextureCount ?? TERRA_GLTF_CLEARCOAT_TEXTURE_OWNER_DEFAULT_MAX_TEXTURES, 'maxTextureCount');
  const indices = collectTextureIndices(materials);
  if (indices.size > maxTextureCount) {
    throw new TerraGltfClearcoatTextureOwnerError('referenced clearcoat texture count exceeds maxTextureCount');
  }
  const uploads: PlannedUpload[] = [];
  let gpuByteLength = 0;
  for (const textureIndex of indices.keys()) {
    const descriptor = imageResolution.textures[textureIndex];
    if (!descriptor || descriptor.textureIndex !== textureIndex) {
      throw new TerraGltfClearcoatTextureOwnerError('texture ' + textureIndex + ' is missing from the resolved image set');
    }
    const image = descriptor.image;
    if (!image || !Number.isSafeInteger(image.width) || !Number.isSafeInteger(image.height) ||
        image.width < 1 || image.height < 1 || image.width > device.limits.maxTextureDimension2D ||
        image.height > device.limits.maxTextureDimension2D) {
      throw new TerraGltfClearcoatTextureOwnerError('texture ' + textureIndex + ' image dimensions are invalid or exceed device limits');
    }
    const source = descriptor.sampler?.source;
    if (!source || typeof source !== 'object') {
      throw new TerraGltfClearcoatTextureOwnerError('texture ' + textureIndex + ' has no validated sampler descriptor');
    }
    const sampler: GltfSamplerSettings = {
      magFilter: source.magFilter,
      minFilter: source.minFilter,
      wrapS: source.wrapS,
      wrapT: source.wrapT,
    };
    const needsMipmaps = MIP_FILTERS.has(sampler.minFilter ?? -1);
    const byteLength = estimateTextureBytes(image.width, image.height, needsMipmaps);
    if (gpuByteLength > Number.MAX_SAFE_INTEGER - byteLength) {
      throw new TerraGltfClearcoatTextureOwnerError('aggregate clearcoat texture storage estimate overflowed safe integer bounds');
    }
    gpuByteLength += byteLength;
    uploads.push({ textureIndex, descriptor, sampler, needsMipmaps, byteLength });
  }
  if (reservedGpuBytes > maxGpuBytes || gpuByteLength > maxGpuBytes - reservedGpuBytes) {
    throw new TerraGltfClearcoatTextureOwnerError(
      'clearcoat texture transaction peak ' + (gpuByteLength + reservedGpuBytes) +
      ' bytes exceeds configured maxGpuBytes ' + maxGpuBytes,
    );
  }
  return { uploads, gpuByteLength };
}

async function uploadSingleLevelScoped(
  device: GPUDevice,
  image: ImageBitmap,
  sampler: GltfSamplerSettings,
): Promise<TerraTexture> {
  let validationPushed = false;
  let outOfMemoryPushed = false;
  let texture: TerraTexture | undefined;
  let operationError: unknown;
  try {
    device.pushErrorScope('out-of-memory');
    outOfMemoryPushed = true;
    device.pushErrorScope('validation');
    validationPushed = true;
    texture = uploadImageBitmap(device, image, { colorSpace: 'linear', sampler });
  } catch (error) {
    operationError = error;
  }
  const popped: Promise<GPUError | null>[] = [];
  if (validationPushed) {
    validationPushed = false;
    try { popped.push(device.popErrorScope()); } catch (error) { popped.push(Promise.reject(error)); }
  }
  if (outOfMemoryPushed) {
    outOfMemoryPushed = false;
    try { popped.push(device.popErrorScope()); } catch (error) { popped.push(Promise.reject(error)); }
  }
  const results = await Promise.allSettled(popped);
  const scopeErrors: string[] = [];
  for (const result of results) {
    if (result.status === 'rejected') scopeErrors.push(result.reason instanceof Error ? result.reason.message : String(result.reason));
    else if (result.value) scopeErrors.push(result.value.message);
  }
  if (operationError !== undefined || scopeErrors.length > 0 || !texture) {
    try { texture?.destroy(); } catch {}
    throw new TerraGltfClearcoatTextureOwnerError(
      'single-level linear texture upload failed' +
      (operationError !== undefined ? ': ' + (operationError instanceof Error ? operationError.message : String(operationError)) : '') +
      (scopeErrors.length ? ' (' + scopeErrors.join('; ') + ')' : ''),
      operationError === undefined ? undefined : { cause: operationError },
    );
  }
  return texture;
}

function destroyTextures(textures: Map<number, TerraTexture>): void {
  for (const texture of textures.values()) {
    try { texture.destroy(); } catch { /* WebGPU may invalidate handles after loss. */ }
  }
  textures.clear();
}

/**
 * Allocate one candidate texture set. Any failure rolls back every uploaded
 * texture and leaves the caller's previous set untouched. Pass reservedGpuBytes
 * to include active sets during transactional replacement.
 */
export async function createTerraGltfClearcoatTextureOwner(
  device: GPUDevice,
  imageResolution: GltfImageResolution,
  materials: readonly GltfClearcoatTextureMaterialInput[],
  options: TerraGltfClearcoatTextureOwnerOptions = {},
): Promise<TerraGltfClearcoatTextureOwner> {
  if (!device || typeof device.createTexture !== 'function' || !device.queue ||
      typeof device.queue.onSubmittedWorkDone !== 'function' || !device.limits) {
    throw new TerraGltfClearcoatTextureOwnerError('a live WebGPU device is required');
  }
  const plan = preflightUploads(device, imageResolution, materials, options);
  let deviceLost = false;
  let disposed = false;
  const textures = new Map<number, TerraTexture>();
  void device.lost.then(() => {
    deviceLost = true;
    destroyTextures(textures);
  }, () => {
    deviceLost = true;
    destroyTextures(textures);
  });

  try {
    for (const upload of plan.uploads) {
      if (deviceLost) throw new TerraGltfClearcoatTextureOwnerError('device lost during clearcoat texture setup');
      const texture = upload.needsMipmaps
        ? await uploadImageBitmapWithMipmaps(device, upload.descriptor.image, {
          colorSpace: 'linear',
          sampler: upload.sampler,
        })
        : await uploadSingleLevelScoped(device, upload.descriptor.image, upload.sampler);
      if (deviceLost) {
        texture.destroy();
        throw new TerraGltfClearcoatTextureOwnerError('device lost during clearcoat texture setup');
      }
      if (disposed) {
        texture.destroy();
        throw new TerraGltfClearcoatTextureOwnerError('clearcoat texture setup was disposed before commit');
      }
      textures.set(upload.textureIndex, texture);
    }
  } catch (error) {
    disposed = true;
    destroyTextures(textures);
    throw error instanceof TerraGltfClearcoatTextureOwnerError
      ? error
      : new TerraGltfClearcoatTextureOwnerError('clearcoat texture candidate failed; candidate resources rolled back', { cause: error });
  }
  if (deviceLost) {
    disposed = true;
    destroyTextures(textures);
    throw new TerraGltfClearcoatTextureOwnerError('device lost before clearcoat texture candidate commit');
  }

  const owner: TerraGltfClearcoatTextureOwner = {
    gpuByteLength: plan.gpuByteLength,
    textureCount: plan.uploads.length,
    get isDisposed() { return disposed; },
    get isDeviceLost() { return deviceLost; },
    getTexture(textureIndex: number): TerraTexture {
      if (disposed || deviceLost) {
        throw new TerraGltfClearcoatTextureOwnerError('clearcoat texture owner is disposed or device-lost');
      }
      const texture = textures.get(textureIndex);
      if (!texture) throw new TerraGltfClearcoatTextureOwnerError('texture ' + textureIndex + ' is not owned by this set');
      return texture;
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      destroyTextures(textures);
    },
    async disposeAfterSubmittedWork(): Promise<void> {
      if (disposed) return;
      disposed = true;
      try { await device.queue.onSubmittedWorkDone(); } catch { /* Loss is handled by the lost observer. */ }
      destroyTextures(textures);
    },
  };
  return owner;
}

/**
 * Build a replacement while the previous owner remains usable. Peak budget
 * includes both complete sets, and the previous owner is destroyed only after
 * all work submitted before the fence completes. Caller must stop submitting
 * draws that reference previousOwner before calling this helper.
 */
export async function replaceTerraGltfClearcoatTextureOwner(
  device: GPUDevice,
  previousOwner: TerraGltfClearcoatTextureOwner | null,
  imageResolution: GltfImageResolution,
  materials: readonly GltfClearcoatTextureMaterialInput[],
  options: TerraGltfClearcoatTextureOwnerOptions = {},
): Promise<TerraGltfClearcoatTextureOwner> {
  const externalReservedBytes = options.reservedGpuBytes ?? 0;
  const previousBytes = previousOwner?.gpuByteLength ?? 0;
  if (!Number.isSafeInteger(externalReservedBytes) || externalReservedBytes < 0 ||
      !Number.isSafeInteger(previousBytes) || previousBytes < 0 ||
      externalReservedBytes > Number.MAX_SAFE_INTEGER - previousBytes) {
    throw new TerraGltfClearcoatTextureOwnerError('replacement reserved-byte estimate exceeds safe integer bounds');
  }
  const reservedGpuBytes = externalReservedBytes + previousBytes;
  const candidate = await createTerraGltfClearcoatTextureOwner(device, imageResolution, materials, {
    ...options,
    reservedGpuBytes,
  });
  try {
    if (previousOwner) {
      await device.queue.onSubmittedWorkDone();
      if (candidate.isDeviceLost) {
        candidate.dispose();
        throw new TerraGltfClearcoatTextureOwnerError('device was lost while retiring the previous clearcoat texture set');
      }
      previousOwner.dispose();
    }
    return candidate;
  } catch (error) {
    candidate.dispose();
    throw error instanceof TerraGltfClearcoatTextureOwnerError
      ? error
      : new TerraGltfClearcoatTextureOwnerError('clearcoat texture replacement failed; previous owner retained', { cause: error });
  }
}
