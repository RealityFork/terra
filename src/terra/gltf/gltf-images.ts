/**
 * Resolve embedded glTF 2.0 images and texture sampler links.
 *
 * PNG and JPEG images are decoded once per referenced images[] entry. Material
 * resolution also accepts embedded KHR_texture_basisu textures, which retain the
 * compressed bytes for upload. The returned dispose() closes each owned
 * ImageBitmap once. Callers must dispose the result after GPU texture uploads no
 * longer need the decoded images. The browser decoder
 * is color-managed: image profiles may be converted while producing ImageBitmap.
 * Material consumers should keep glTF color textures (for example base color and
 * emissive) distinct from linear data maps (normal, occlusion, metallic-roughness)
 * and choose upload decoding/texture formats for each semantic accordingly.
 */

import { Ktx2TextureError, parseKtx2Basis, type BasisTextureTranscoder, type Ktx2BasisTexture } from '../materials/ktx2.ts';

export interface GltfSamplerSource {
  magFilter?: number;
  minFilter?: number;
  wrapS?: number;
  wrapT?: number;
}

export interface GltfSamplerEffective {
  /** 'auto' preserves the glTF/client choice when the source omits a filter. */
  magFilter: 9728 | 9729 | 'auto';
  /** 'auto' preserves the glTF/client choice when the source omits a filter. */
  minFilter: 9728 | 9729 | 9984 | 9985 | 9986 | 9987 | 'auto';
  wrapS: 33071 | 33648 | 10497;
  wrapT: 33071 | 33648 | 10497;
}

export interface GltfSamplerDescriptor {
  /** Original sampler values, without invented defaults. */
  source: Readonly<GltfSamplerSource>;
  /** Wrap defaults are glTF-defined; omitted filters remain 'auto' for a client choice. */
  effective: Readonly<GltfSamplerEffective>;
}

interface GltfTextureImageLink {
  textureIndex: number;
  imageIndex: number;
  /** null means the glTF texture omitted sampler and receives glTF defaults. */
  samplerIndex: number | null;
  sampler: GltfSamplerDescriptor;
}

export interface GltfTextureImageDescriptor extends GltfTextureImageLink {
  /** Shared with other texture entries that reference the same imageIndex. */
  image: ImageBitmap;
  basis?: undefined;
}

export interface GltfBasisTextureImageDescriptor extends GltfTextureImageLink {
  image?: undefined;
  /** Compressed data shared by texture entries that reference the same imageIndex. */
  basis: Ktx2BasisTexture;
  transcoder: BasisTextureTranscoder;
}

export type GltfMaterialTextureImageDescriptor = GltfTextureImageDescriptor | GltfBasisTextureImageDescriptor;

export interface GltfImageDocument {
  buffers: unknown;
  images?: unknown;
  textures?: unknown;
  samplers?: unknown;
  bufferViews?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export type ImageBitmapDecoder = (blob: Blob) => Promise<ImageBitmap>;

export interface GltfImageOptions {
  /** Maximum compressed bytes in each image bufferView. Defaults to 32 MiB. */
  maxImageBytes?: number;
  /** Maximum width or height read from the image header. Defaults to 8192. */
  maxDimension?: number;
  /** Maximum base-level pixel count per image. Defaults to 32 Mi pixels. */
  maxPixels?: number;
  /** Maximum base-level pixel count across unique selected images. Defaults to 128 Mi pixels. */
  maxTotalPixels?: number;
  /** Injectable in Node tests; defaults to the browser createImageBitmap function. */
  createImageBitmap?: ImageBitmapDecoder;
}

export interface GltfImageResolution<T extends GltfMaterialTextureImageDescriptor = GltfTextureImageDescriptor> {
  /** Contains ImageBitmaps for the selected PNG/JPEG image indexes. */
  readonly images: ReadonlyMap<number, ImageBitmap>;
  /** One entry per textures[] element, preserving texture array order. */
  readonly textures: readonly T[];
  /** Closes all owned ImageBitmaps exactly once. Idempotent. */
  dispose(): void;
}

export type GltfMaterialImageResolution = GltfImageResolution<GltfMaterialTextureImageDescriptor>;

export class GltfImageError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'GltfImageError';
  }
}

type JsonObject = Record<string, unknown>;

interface EmbeddedBitmap {
  mimeType: 'image/png' | 'image/jpeg';
  bytes: Uint8Array;
  width: number;
  height: number;
}

interface TextureLink {
  textureIndex: number;
  imageIndex: number;
  bitmapImageIndex?: number;
  basisImageIndex?: number;
  samplerIndex: number | null;
}

type MaterialImageOptions = GltfImageOptions & { basisTranscoder?: BasisTextureTranscoder };

const KHR_TEXTURE_BASISU = 'KHR_texture_basisu';
const DEFAULT_MAX_IMAGE_BYTES = 32 * 1024 * 1024;
const DEFAULT_MAX_DIMENSION = 8192;
const DEFAULT_MAX_PIXELS = 32 * 1024 * 1024;
const DEFAULT_MAX_TOTAL_PIXELS = 128 * 1024 * 1024;
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;
const PNG_IHDR = [0x49, 0x48, 0x44, 0x52] as const;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfImageError(`${label} must be an object`);
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfImageError(`${label} must be an array`);
  return value;
}

function nonNegativeIndex(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfImageError(`${label} must be a non-negative safe integer`);
  }
  return value;
}

function optionalIndex(value: unknown, label: string): number | undefined {
  return value === undefined ? undefined : nonNegativeIndex(value, label);
}

function rejectExtensions(value: unknown, label: string): void {
  if (value === undefined) return;
  const extensions = object(value, label);
  const names = Object.keys(extensions);
  if (names.length > 0) {
    throw new GltfImageError(`${label} are unsupported: ${names.join(', ')}`);
  }
}

function parsePngDimensions(bytes: Uint8Array, label: string): { width: number; height: number } {
  if (bytes.byteLength < 24) throw new GltfImageError(`${label} PNG is too short to contain an IHDR header`);
  for (let i = 0; i < PNG_SIGNATURE.length; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) throw new GltfImageError(`${label} does not have a valid PNG signature`);
  }
  if (bytes[8] !== 0 || bytes[9] !== 0 || bytes[10] !== 0 || bytes[11] !== 13 ||
      bytes[12] !== PNG_IHDR[0] || bytes[13] !== PNG_IHDR[1] ||
      bytes[14] !== PNG_IHDR[2] || bytes[15] !== PNG_IHDR[3]) {
    throw new GltfImageError(`${label} PNG does not begin with a valid IHDR chunk`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return { width: view.getUint32(16, false), height: view.getUint32(20, false) };
}

function parseJpegDimensions(bytes: Uint8Array, label: string): { width: number; height: number } {
  if (bytes.byteLength < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    throw new GltfImageError(`${label} does not have a valid JPEG start marker`);
  }
  let offset = 2;
  while (offset < bytes.byteLength) {
    if (bytes[offset] !== 0xff) {
      throw new GltfImageError(`${label} JPEG contains an invalid marker at byte ${offset}`);
    }
    while (offset < bytes.byteLength && bytes[offset] === 0xff) offset += 1;
    if (offset >= bytes.byteLength) break;
    const marker = bytes[offset];
    offset += 1;

    if (marker === 0xd9 || marker === 0xda) break;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
    if (offset + 2 > bytes.byteLength) {
      throw new GltfImageError(`${label} JPEG marker is missing its segment length`);
    }
    const segmentLength = (bytes[offset] << 8) | bytes[offset + 1];
    if (segmentLength < 2 || offset + segmentLength > bytes.byteLength) {
      throw new GltfImageError(`${label} JPEG segment length is out of bounds`);
    }

    const isStartOfFrame =
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf);
    if (isStartOfFrame) {
      if (segmentLength < 7) throw new GltfImageError(`${label} JPEG frame header is too short`);
      const height = (bytes[offset + 3] << 8) | bytes[offset + 4];
      const width = (bytes[offset + 5] << 8) | bytes[offset + 6];
      return { width, height };
    }
    offset += segmentLength;
  }
  throw new GltfImageError(`${label} JPEG has no supported start-of-frame dimensions`);
}

function validateDimensions(
  width: number,
  height: number,
  label: string,
  maxDimension: number,
  maxPixels: number,
): void {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width <= 0 || height <= 0) {
    throw new GltfImageError(`${label} dimensions must be positive integers`);
  }
  if (width > maxDimension || height > maxDimension) {
    throw new GltfImageError(
      `${label} dimensions ${width}x${height} exceed maxDimension ${maxDimension}`,
    );
  }
  if (width * height > maxPixels) {
    throw new GltfImageError(`${label} pixel count exceeds maxPixels ${maxPixels}`);
  }
}

function gltfSamplerDescriptor(value: unknown, label: string): GltfSamplerDescriptor {
  const raw = object(value, label);
  rejectExtensions(raw.extensions, `${label}.extensions`);
  const source: GltfSamplerSource = {};
  for (const field of ['magFilter', 'minFilter', 'wrapS', 'wrapT'] as const) {
    if (raw[field] !== undefined) {
      if (typeof raw[field] !== 'number' || !Number.isSafeInteger(raw[field])) {
        throw new GltfImageError(`${label}.${field} must be an integer`);
      }
      source[field] = raw[field] as number;
    }
  }

  const magFilter = source.magFilter ?? 'auto';
  if (magFilter !== 'auto' && magFilter !== 9728 && magFilter !== 9729) {
    throw new GltfImageError(`${label}.magFilter ${magFilter} is not a supported glTF value`);
  }
  const minFilter = source.minFilter ?? 'auto';
  if (minFilter !== 'auto' && minFilter !== 9728 && minFilter !== 9729 &&
      minFilter !== 9984 && minFilter !== 9985 &&
      minFilter !== 9986 && minFilter !== 9987) {
    throw new GltfImageError(`${label}.minFilter ${minFilter} is not a supported glTF value`);
  }
  const wrapSValue = source.wrapS ?? 10497;
  const wrapTValue = source.wrapT ?? 10497;
  if (wrapSValue !== 33071 && wrapSValue !== 33648 && wrapSValue !== 10497) {
    throw new GltfImageError(`${label}.wrapS ${wrapSValue} is not a supported glTF value`);
  }
  if (wrapTValue !== 33071 && wrapTValue !== 33648 && wrapTValue !== 10497) {
    throw new GltfImageError(`${label}.wrapT ${wrapTValue} is not a supported glTF value`);
  }
  const wrapS = wrapSValue;
  const wrapT = wrapTValue;

  return {
    source,
    effective: {
      magFilter,
      minFilter,
      wrapS,
      wrapT,
    },
  };
}

function readEmbeddedImage(
  value: unknown,
  index: number,
  bufferViews: readonly JsonObject[],
  bufferDefinitions: readonly JsonObject[],
  buffers: readonly Uint8Array[],
  maxImageBytes: number,
): { mimeType: unknown; bytes: Uint8Array } {
  const label = `images[${index}]`;
  const image = object(value, label);
  rejectExtensions(image.extensions, `${label}.extensions`);
  if (image.uri !== undefined) {
    throw new GltfImageError(`${label}.uri is unsupported; only embedded bufferView images are accepted`);
  }
  const viewIndex = nonNegativeIndex(image.bufferView, `${label}.bufferView`);
  const view = bufferViews[viewIndex];
  if (!view) throw new GltfImageError(`${label}.bufferView references missing bufferView ${viewIndex}`);
  const bufferIndex = nonNegativeIndex(view.buffer, `bufferViews[${viewIndex}].buffer`);
  const bufferDefinition = bufferDefinitions[bufferIndex];
  if (!bufferDefinition) {
    throw new GltfImageError(`bufferViews[${viewIndex}] references missing buffers[${bufferIndex}] definition`);
  }
  const declaredBufferLength = nonNegativeIndex(
    bufferDefinition.byteLength,
    `buffers[${bufferIndex}].byteLength`,
  );
  const buffer = buffers[bufferIndex];
  if (!(buffer instanceof Uint8Array)) {
    throw new GltfImageError(`bufferViews[${viewIndex}] references missing resolved buffer ${bufferIndex}`);
  }
  const byteOffset = view.byteOffset === undefined
    ? 0
    : nonNegativeIndex(view.byteOffset, `bufferViews[${viewIndex}].byteOffset`);
  const byteLength = nonNegativeIndex(view.byteLength, `bufferViews[${viewIndex}].byteLength`);
  if (byteLength === 0) throw new GltfImageError(`bufferViews[${viewIndex}].byteLength must be positive`);
  if (byteLength > maxImageBytes) {
    throw new GltfImageError(`${label} byteLength ${byteLength} exceeds maxImageBytes ${maxImageBytes}`);
  }
  if (byteOffset > declaredBufferLength || byteLength > declaredBufferLength - byteOffset) {
    throw new GltfImageError(
      `${label} bufferView range exceeds declared buffers[${bufferIndex}].byteLength ${declaredBufferLength}`,
    );
  }
  if (declaredBufferLength > buffer.byteLength) {
    throw new GltfImageError(
      `resolved buffer ${bufferIndex} is shorter than declared buffers[${bufferIndex}].byteLength ${declaredBufferLength}`,
    );
  }
  if (byteOffset > buffer.byteLength || byteLength > buffer.byteLength - byteOffset) {
    throw new GltfImageError(`${label} bufferView range exceeds resolved buffer ${bufferIndex}`);
  }

  return { mimeType: image.mimeType, bytes: buffer.subarray(byteOffset, byteOffset + byteLength) };
}

function textureLink(
  value: unknown,
  textureIndex: number,
  imageCount: number,
  samplerCount: number,
  allowBasis: boolean,
  basisRequired: boolean,
  hasBasisTranscoder: boolean,
): TextureLink {
  const label = `textures[${textureIndex}]`;
  const texture = object(value, label);
  let basisImageIndex: number | undefined;
  if (allowBasis && texture.extensions !== undefined) {
    const extensionsLabel = `${label}.extensions`;
    const extensions = object(texture.extensions, extensionsLabel);
    const unknownNames = Object.keys(extensions).filter((name) => name !== KHR_TEXTURE_BASISU);
    if (unknownNames.length > 0) {
      throw new GltfImageError(`${extensionsLabel} are unsupported: ${unknownNames.join(', ')}`);
    }
    if (Object.hasOwn(extensions, KHR_TEXTURE_BASISU)) {
      const extensionLabel = `${extensionsLabel}.${KHR_TEXTURE_BASISU}`;
      const extension = object(extensions[KHR_TEXTURE_BASISU], extensionLabel);
      basisImageIndex = nonNegativeIndex(extension.source, `${extensionLabel}.source`);
      if (basisImageIndex >= imageCount) {
        throw new GltfImageError(`${extensionLabel}.source references missing image ${basisImageIndex}`);
      }
      if (!basisRequired && texture.source === undefined) {
        throw new GltfImageError(`${label} requires a fallback source when ${KHR_TEXTURE_BASISU} is optional`);
      }
    }
  } else {
    rejectExtensions(texture.extensions, `${label}.extensions`);
  }

  const bitmapImageIndex = basisImageIndex === undefined
    ? nonNegativeIndex(texture.source, `${label}.source`)
    : optionalIndex(texture.source, `${label}.source`);
  if (bitmapImageIndex !== undefined && bitmapImageIndex >= imageCount) {
    throw new GltfImageError(`${label}.source references missing image ${bitmapImageIndex}`);
  }
  const samplerIndex = optionalIndex(texture.sampler, `${label}.sampler`);
  if (samplerIndex !== undefined && samplerIndex >= samplerCount) {
    throw new GltfImageError(`${label}.sampler references missing sampler ${samplerIndex}`);
  }
  return {
    textureIndex,
    imageIndex: (hasBasisTranscoder ? basisImageIndex : undefined) ?? bitmapImageIndex!,
    bitmapImageIndex,
    basisImageIndex,
    samplerIndex: samplerIndex ?? null,
  };
}

function validateOptions(options: GltfImageOptions): {
  maxImageBytes: number;
  maxDimension: number;
  maxPixels: number;
  maxTotalPixels: number;
} {
  const resolved = {
    maxImageBytes: options.maxImageBytes ?? DEFAULT_MAX_IMAGE_BYTES,
    maxDimension: options.maxDimension ?? DEFAULT_MAX_DIMENSION,
    maxPixels: options.maxPixels ?? DEFAULT_MAX_PIXELS,
    maxTotalPixels: options.maxTotalPixels ?? DEFAULT_MAX_TOTAL_PIXELS,
  };
  for (const [name, value] of Object.entries(resolved)) {
    if (!Number.isSafeInteger(value) || value <= 0) {
      throw new GltfImageError(`${name} must be a positive safe integer`);
    }
  }
  return resolved;
}

/**
 * Decode the images referenced by core glTF textures and resolve each texture's
 * sampler. A shared image is decoded once, and its ImageBitmap is shared across
 * all texture descriptors that reference that images[] entry.
 */
export async function resolveGltfTextureImages(
  documentValue: GltfImageDocument,
  buffers: readonly Uint8Array[],
  options: GltfImageOptions = {},
): Promise<GltfImageResolution> {
  return resolveImages(documentValue, buffers, options, false);
}

/**
 * Resolve embedded PNG/JPEG and KHR_texture_basisu textures for material uploads.
 * A transcoder selects the Basis source when available. Optional Basis textures
 * use their core source when no transcoder is supplied.
 */
export async function resolveGltfMaterialImages(
  documentValue: GltfImageDocument,
  buffers: readonly Uint8Array[],
  options: GltfImageOptions & { basisTranscoder?: BasisTextureTranscoder } = {},
): Promise<GltfMaterialImageResolution> {
  return resolveImages(documentValue, buffers, options, true);
}

function resolveImages(
  documentValue: GltfImageDocument,
  buffers: readonly Uint8Array[],
  options: GltfImageOptions,
  allowBasis: false,
): Promise<GltfImageResolution>;
function resolveImages(
  documentValue: GltfImageDocument,
  buffers: readonly Uint8Array[],
  options: MaterialImageOptions,
  allowBasis: true,
): Promise<GltfMaterialImageResolution>;
async function resolveImages(
  documentValue: GltfImageDocument,
  buffers: readonly Uint8Array[],
  options: MaterialImageOptions,
  allowBasis: boolean,
): Promise<GltfMaterialImageResolution> {
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new GltfImageError('options must be an object');
  }
  if (!Array.isArray(buffers)) throw new GltfImageError('resolved buffers must be an array');
  const limits = validateOptions(options);
  const document = object(documentValue, 'glTF document');
  const basisTranscoder = allowBasis ? options.basisTranscoder : undefined;
  if (basisTranscoder !== undefined && typeof basisTranscoder !== 'function') {
    throw new GltfImageError('basisTranscoder must be a function');
  }
  const basisRequired = allowBasis && Array.isArray(document.extensionsRequired) &&
    document.extensionsRequired.includes(KHR_TEXTURE_BASISU);
  if (basisRequired && !basisTranscoder) {
    throw new GltfImageError(`Required ${KHR_TEXTURE_BASISU} textures need a Basis transcoder; supply basisTranscoder`);
  }
  const sourceImages = document.images === undefined ? [] : array(document.images, 'images');
  const sourceTextures = document.textures === undefined ? [] : array(document.textures, 'textures');
  const sourceSamplers = document.samplers === undefined ? [] : array(document.samplers, 'samplers');
  const sourceViews = document.bufferViews === undefined ? [] : array(document.bufferViews, 'bufferViews');
  const sourceBuffers = array(document.buffers, 'buffers');
  const bufferViews = sourceViews.map((view, index) => object(view, `bufferViews[${index}]`));
  const bufferDefinitions = sourceBuffers.map((buffer, index) => object(buffer, `buffers[${index}]`));
  const links = sourceTextures.map((texture, index) => textureLink(
    texture, index, sourceImages.length, sourceSamplers.length, allowBasis, basisRequired, !!basisTranscoder,
  ));
  const samplers = sourceSamplers.map((sampler, index) =>
    gltfSamplerDescriptor(sampler, `samplers[${index}]`));
  const referencedImageIndexes = new Set(links.map((link) => link.imageIndex));
  const bitmapImageIndexes = new Set(links.map((link) => link.bitmapImageIndex));
  const basisImageIndexes = new Set(links.map((link) => link.basisImageIndex));
  const embeddedBitmaps = new Map<number, EmbeddedBitmap>();
  const basisImages = new Map<number, Ktx2BasisTexture>();
  sourceImages.forEach((image, index) => {
    const { mimeType, bytes } = readEmbeddedImage(
      image, index, bufferViews, bufferDefinitions, buffers, limits.maxImageBytes,
    );
    const label = `images[${index}]`;
    if (basisImageIndexes.has(index)) {
      if (mimeType !== 'image/ktx2') {
        throw new GltfImageError(`${label}.mimeType must be image/ktx2 for ${KHR_TEXTURE_BASISU}`);
      }
      if (bitmapImageIndexes.has(index)) {
        throw new GltfImageError(`${label}.mimeType image/ktx2 is unsupported for a core texture source`);
      }
      if (referencedImageIndexes.has(index)) {
        try {
          basisImages.set(index, parseKtx2Basis(bytes, {
            maxBytes: limits.maxImageBytes,
            maxDimension: limits.maxDimension,
            maxPixels: limits.maxPixels,
          }));
        } catch (error) {
          if (!(error instanceof Ktx2TextureError)) throw error;
          throw new GltfImageError(`${label}: ${error.message}`, { cause: error });
        }
      }
      return;
    }
    if (mimeType !== 'image/png' && mimeType !== 'image/jpeg') {
      throw new GltfImageError(
        `${label}.mimeType ${String(mimeType)} is unsupported; expected image/png or image/jpeg`,
      );
    }
    const dimensions = mimeType === 'image/png'
      ? parsePngDimensions(bytes, label)
      : parseJpegDimensions(bytes, label);
    validateDimensions(dimensions.width, dimensions.height, label, limits.maxDimension, limits.maxPixels);
    if (referencedImageIndexes.has(index)) {
      embeddedBitmaps.set(index, { mimeType, bytes, ...dimensions });
    }
  });
  let totalPixels = 0;
  for (const imageIndex of referencedImageIndexes) {
    const image = basisImages.get(imageIndex) ?? embeddedBitmaps.get(imageIndex)!;
    totalPixels += image.width * image.height;
    if (!Number.isSafeInteger(totalPixels) || totalPixels > limits.maxTotalPixels) {
      throw new GltfImageError(`Referenced images exceed maxTotalPixels ${limits.maxTotalPixels}`);
    }
  }

  const decode = options.createImageBitmap ??
    (typeof globalThis.createImageBitmap === 'function'
      ? globalThis.createImageBitmap.bind(globalThis)
      : undefined);
  if (!decode && embeddedBitmaps.size > 0) {
    throw new GltfImageError('createImageBitmap is unavailable; inject a decoder in this environment');
  }

  const images = new Map<number, ImageBitmap>();
  const ownedBitmaps = new Set<ImageBitmap>();
  try {
    for (const imageIndex of referencedImageIndexes) {
      const source = embeddedBitmaps.get(imageIndex);
      if (!source) continue;
      // Blob snapshots the exact Uint8Array view, so bytes outside bufferView never enter decoding.
      const blob = new Blob([source.bytes as unknown as BlobPart], { type: source.mimeType });
      const bitmap = await decode!(blob);
      if (!bitmap || bitmap.width !== source.width || bitmap.height !== source.height) {
        bitmap?.close();
        throw new GltfImageError(
          `images[${imageIndex}] decoder dimensions do not match its ${source.mimeType} header`,
        );
      }
      try {
        validateDimensions(
          bitmap.width,
          bitmap.height,
          `images[${imageIndex}] decoded bitmap`,
          limits.maxDimension,
          limits.maxPixels,
        );
      } catch (error) {
        bitmap.close();
        throw error;
      }
      images.set(imageIndex, bitmap);
      ownedBitmaps.add(bitmap);
    }
  } catch (error) {
    for (const bitmap of ownedBitmaps) bitmap.close();
    throw error;
  }

  let disposed = false;
  const textures = links.map((link): GltfMaterialTextureImageDescriptor => {
    const descriptor: GltfTextureImageLink = {
      textureIndex: link.textureIndex,
      imageIndex: link.imageIndex,
      samplerIndex: link.samplerIndex,
      sampler: link.samplerIndex === null
        ? { source: {}, effective: { magFilter: 'auto', minFilter: 'auto', wrapS: 10497, wrapT: 10497 } }
        : samplers[link.samplerIndex],
    };
    const basis = basisImages.get(link.imageIndex);
    if (basis && basisTranscoder) return { ...descriptor, basis, transcoder: basisTranscoder };
    return { ...descriptor, image: images.get(link.imageIndex)! };
  });

  return {
    images,
    textures,
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const bitmap of new Set(images.values())) bitmap.close();
    },
  };
}
