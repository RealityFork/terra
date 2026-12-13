import { createGltfSamplerDescriptor } from './texture.ts';
import type { GltfSamplerSettings, TerraTexture, TerraTextureColorSpace } from './texture.ts';

const KTX2_IDENTIFIER = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a];
const HEADER_BYTES = 80;
const LEVEL_ENTRY_BYTES = 24;
const DFD_ETC1S = 163;
const DFD_UASTC = 166;
const BASIS_LZ = 1;
const ZSTANDARD = 2;
const TEXTURE_BINDING_COPY_DST = 0x06;

export class Ktx2TextureError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'Ktx2TextureError';
  }
}

export interface Ktx2BasisLimits {
  readonly maxBytes?: number;
  readonly maxDimension?: number;
  readonly maxPixels?: number;
}

export interface Ktx2BasisLevel {
  readonly width: number;
  readonly height: number;
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly uncompressedByteLength: number;
}

export interface Ktx2BasisTexture {
  /** Borrowed from the input buffer. Keep these bytes unchanged through upload. */
  readonly bytes: Uint8Array;
  readonly width: number;
  readonly height: number;
  readonly encoding: 'etc1s' | 'uastc';
  readonly colorSpace: TerraTextureColorSpace;
  readonly channels: 'rgb' | 'rgba' | 'r' | 'rg';
  /** In GPU mip index order, from the largest level to the smallest. */
  readonly levels: readonly Ktx2BasisLevel[];
}

interface ByteRange {
  readonly offset: number;
  readonly length: number;
}

function fail(detail: string): never {
  throw new Ktx2TextureError('KTX2 ' + detail);
}

function positiveLimit(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) fail(label + ' must be a positive safe integer');
  return value;
}

function read64(view: DataView, offset: number): number {
  const value = view.getBigUint64(offset, true);
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) fail('64-bit index exceeds the safe integer range');
  return Number(value);
}

function validateRange(range: ByteRange, min: number, max: number, label: string): void {
  if (range.length === 0 || range.offset < min || range.offset > max || range.length > max - range.offset) {
    fail(label + ' byte range is out of bounds');
  }
}

function optionalRange(range: ByteRange, min: number, max: number, align: number, label: string): void {
  if (range.length === 0 && range.offset === 0) return;
  if (range.offset % align !== 0) fail(label + ' is misaligned');
  validateRange(range, min, max, label);
}

function parseDfd(view: DataView, range: ByteRange, scheme: number): Pick<Ktx2BasisTexture, 'encoding' | 'channels' | 'colorSpace'> {
  const { offset, length } = range;
  if (length < 44 || view.getUint32(offset, true) !== length || view.getUint32(offset + 4, true) !== 0 ||
      view.getUint16(offset + 8, true) !== 2) {
    fail('has an invalid basic data format descriptor');
  }
  const blockSize = view.getUint16(offset + 10, true);
  if ((blockSize !== 40 && blockSize !== 56) || blockSize + 4 > length ||
      view.getUint32(offset + 16, true) !== 0x00000303 || view.getUint8(offset + 15) !== 0) {
    fail('has an unsupported texel block or alpha mode');
  }
  const model = view.getUint8(offset + 12);
  const transfer = view.getUint8(offset + 14);
  if (transfer !== 1 && transfer !== 2) fail('requires a linear or sRGB transfer function');
  const colorSpace = transfer === 2 ? 'srgb' : 'linear';
  const first = view.getUint8(offset + 31) & 0x0f;
  const second = blockSize === 56 ? view.getUint8(offset + 47) & 0x0f : undefined;
  if (model === DFD_ETC1S && scheme === BASIS_LZ) {
    if (first === 0 && second === undefined) return { encoding: 'etc1s', channels: 'rgb', colorSpace };
    if (first === 0 && second === 15) return { encoding: 'etc1s', channels: 'rgba', colorSpace };
    if (first === 3 && second === undefined) return { encoding: 'etc1s', channels: 'r', colorSpace };
    if (first === 3 && second === 4) return { encoding: 'etc1s', channels: 'rg', colorSpace };
  }
  if (model === DFD_UASTC && (scheme === 0 || scheme === ZSTANDARD) && second === undefined) {
    if (first === 0) return { encoding: 'uastc', channels: 'rgb', colorSpace };
    if (first === 3) return { encoding: 'uastc', channels: 'rgba', colorSpace };
    if (first === 4) return { encoding: 'uastc', channels: 'r', colorSpace };
    if (first === 6) return { encoding: 'uastc', channels: 'rg', colorSpace };
  }
  fail('requires a supported ETC1S or UASTC data format descriptor and supercompression scheme');
}

function equalAscii(bytes: Uint8Array, offset: number, length: number, expected: string): boolean {
  return length === expected.length &&
    Array.from(expected).every((character, index) => bytes[offset + index] === character.charCodeAt(0));
}

function validateMetadata(bytes: Uint8Array, view: DataView, range: ByteRange): void {
  const end = range.offset + range.length;
  let offset = range.offset;
  while (offset < end) {
    if (end - offset < 4) fail('has a truncated key/value entry');
    const length = view.getUint32(offset, true);
    const entry = offset + 4;
    const entryEnd = entry + length;
    const next = entry + Math.ceil(length / 4) * 4;
    if (length < 2 || next > end) fail('has an out-of-bounds key/value entry');
    let separator = entry;
    while (separator < entryEnd && bytes[separator] !== 0) separator += 1;
    if (separator === entry || separator === entryEnd) fail('has an invalid key/value entry');
    const keyLength = separator - entry;
    const value = separator + 1;
    const valueLength = entryEnd - value - (bytes[entryEnd - 1] === 0 ? 1 : 0);
    if (equalAscii(bytes, entry, keyLength, 'KTXorientation') && !equalAscii(bytes, value, valueLength, 'rd')) {
      fail('requires top-left orientation (rd)');
    }
    if (equalAscii(bytes, entry, keyLength, 'KTXswizzle') && !equalAscii(bytes, value, valueLength, 'rgba')) {
      fail('requires identity swizzle (rgba)');
    }
    offset = next;
  }
}

function validateBasisLz(view: DataView, range: ByteRange, levels: readonly Ktx2BasisLevel[], secondSlice: boolean): void {
  const descriptorsEnd = 20 + levels.length * 20;
  if (range.length < descriptorsEnd) fail('has a truncated BasisLZ global data block');
  const { offset } = range;
  const endpoints = view.getUint32(offset + 4, true);
  const selectors = view.getUint32(offset + 8, true);
  const tables = view.getUint32(offset + 12, true);
  const extended = view.getUint32(offset + 16, true);
  if (extended !== 0 || descriptorsEnd + endpoints + selectors + tables !== range.length) {
    fail('has invalid BasisLZ global data lengths');
  }
  for (const [index, level] of levels.entries()) {
    const descriptor = offset + 20 + index * 20;
    if (view.getUint32(descriptor, true) !== 0) fail('has unsupported BasisLZ frame flags');
    const rgbOffset = view.getUint32(descriptor + 4, true);
    const rgbLength = view.getUint32(descriptor + 8, true);
    const alphaOffset = view.getUint32(descriptor + 12, true);
    const alphaLength = view.getUint32(descriptor + 16, true);
    validateRange({ offset: rgbOffset, length: rgbLength }, 0, level.byteLength, 'BasisLZ RGB slice');
    if (secondSlice) {
      validateRange({ offset: alphaOffset, length: alphaLength }, 0, level.byteLength, 'BasisLZ second slice');
      if (rgbOffset + rgbLength > alphaOffset && alphaOffset + alphaLength > rgbOffset) {
        fail('has overlapping BasisLZ slices');
      }
    } else if (alphaOffset !== 0 || alphaLength !== 0) {
      fail('has an unexpected BasisLZ second slice');
    }
  }
}

/** Checks the KHR_texture_basisu 2D container and all slices before any transcoding. */
export function parseKtx2Basis(bytes: Uint8Array, limits: Ktx2BasisLimits = {}): Ktx2BasisTexture {
  const maxBytes = positiveLimit(limits.maxBytes ?? 32 * 1024 * 1024, 'maxBytes');
  const maxDimension = positiveLimit(limits.maxDimension ?? 8192, 'maxDimension');
  const maxPixels = positiveLimit(limits.maxPixels ?? 32 * 1024 * 1024, 'maxPixels');
  if (bytes.byteLength > maxBytes) fail('exceeds maxBytes ' + maxBytes);
  if (bytes.byteLength < HEADER_BYTES || !KTX2_IDENTIFIER.every((value, index) => bytes[index] === value)) {
    fail('has a missing or invalid identifier/header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = view.getUint32(20, true);
  const height = view.getUint32(24, true);
  const levelCount = view.getUint32(40, true);
  const scheme = view.getUint32(44, true);
  if (view.getUint32(12, true) !== 0 || view.getUint32(16, true) !== 1 ||
      view.getUint32(28, true) !== 0 || view.getUint32(32, true) !== 0 || view.getUint32(36, true) !== 1) {
    fail('requires a single 2D Basis image with undefined Vulkan format');
  }
  if (width === 0 || height === 0 || width % 4 !== 0 || height % 4 !== 0) {
    fail('base dimensions must be positive multiples of four');
  }
  if (width > maxDimension || height > maxDimension || width > maxPixels / height) {
    fail('dimensions exceed maxDimension or maxPixels');
  }
  if (levelCount === 0 || levelCount > 1 + Math.floor(Math.log2(Math.max(width, height)))) {
    fail('has an invalid mip level count');
  }
  const indexEnd = HEADER_BYTES + levelCount * LEVEL_ENTRY_BYTES;
  if (indexEnd > bytes.byteLength) fail('has a truncated mip level index');
  const dfd = { offset: view.getUint32(48, true), length: view.getUint32(52, true) };
  const metadata = { offset: view.getUint32(56, true), length: view.getUint32(60, true) };
  const global = { offset: read64(view, 64), length: read64(view, 72) };
  if (dfd.offset !== indexEnd || dfd.length % 4 !== 0) fail('has a misplaced data format descriptor');
  validateRange(dfd, indexEnd, bytes.byteLength, 'data format descriptor');
  optionalRange(metadata, dfd.offset + dfd.length, bytes.byteLength, 4, 'key/value data');
  optionalRange(global, Math.max(dfd.offset + dfd.length, metadata.offset + metadata.length), bytes.byteLength, 8, 'global data');
  const format = parseDfd(view, dfd, scheme);
  validateMetadata(bytes, view, metadata);
  if ((format.encoding === 'etc1s') !== (global.length > 0)) fail('has unexpected global data for the supercompression scheme');
  if (format.colorSpace === 'srgb' && (format.channels === 'r' || format.channels === 'rg')) {
    fail('single- and dual-channel textures require linear transfer');
  }
  const levels: Ktx2BasisLevel[] = [];
  const dataStart = Math.max(dfd.offset + dfd.length, metadata.offset + metadata.length, global.offset + global.length);
  let previousOffset = bytes.byteLength;
  for (let level = 0; level < levelCount; level += 1) {
    const indexOffset = HEADER_BYTES + level * LEVEL_ENTRY_BYTES;
    const byteOffset = read64(view, indexOffset);
    const byteLength = read64(view, indexOffset + 8);
    const uncompressedByteLength = read64(view, indexOffset + 16);
    validateRange({ offset: byteOffset, length: byteLength }, dataStart, previousOffset, 'mip ' + level);
    const levelWidth = Math.max(1, Math.floor(width / 2 ** level));
    const levelHeight = Math.max(1, Math.floor(height / 2 ** level));
    const expected = Math.ceil(levelWidth / 4) * Math.ceil(levelHeight / 4) * 16;
    if (uncompressedByteLength !== (scheme === BASIS_LZ ? 0 : expected) ||
        (scheme === 0 && (byteLength !== expected || byteOffset % 16 !== 0))) {
      fail('mip ' + level + ' has invalid uncompressed byte length or alignment');
    }
    levels.push({ width: levelWidth, height: levelHeight, byteOffset, byteLength, uncompressedByteLength });
    previousOffset = byteOffset;
  }
  if (format.encoding === 'etc1s') {
    validateBasisLz(view, global, levels, format.channels === 'rgba' || format.channels === 'rg');
  }
  return { bytes, width, height, levels, ...format };
}

export interface Ktx2TranscodeTarget {
  readonly codec: 'astc' | 'bc7' | 'bc3' | 'bc1' | 'etc2-rgba' | 'etc2-rgb' | 'rgba8';
  readonly format: GPUTextureFormat;
  readonly blockWidth: 1 | 4;
  readonly blockBytes: 4 | 8 | 16;
}

type TextureFeatures = Pick<GPUSupportedFeatures, 'has'>;

export const KTX2_WEBGPU_FEATURES = [
  'texture-compression-astc',
  'texture-compression-bc',
  'texture-compression-etc2',
] as const satisfies readonly GPUFeatureName[];

/** Selects formats from the GPUDevice's enabled features. */
export function selectKtx2TranscodeTarget(
  source: Ktx2BasisTexture,
  features: TextureFeatures | undefined,
  colorSpace = source.colorSpace,
): Ktx2TranscodeTarget {
  if (colorSpace !== 'linear' && colorSpace !== 'srgb') fail('requires a linear or sRGB sampling format');
  if (source.colorSpace !== colorSpace) fail('transfer function does not match the material texture usage');
  const srgb = colorSpace === 'srgb';
  const hasAlpha = source.channels === 'rgba';
  // ETC1S RG stores the second channel in a separate slice. The bridge restores it from RGBA.
  if (!(source.encoding === 'etc1s' && source.channels === 'rg')) {
    if (source.encoding === 'uastc' && features?.has('texture-compression-astc')) {
      return { codec: 'astc', format: srgb ? 'astc-4x4-unorm-srgb' : 'astc-4x4-unorm', blockWidth: 4, blockBytes: 16 };
    }
    if (features?.has('texture-compression-bc')) {
      if (source.encoding === 'uastc') {
        return { codec: 'bc7', format: srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm', blockWidth: 4, blockBytes: 16 };
      }
      if (hasAlpha) {
        return { codec: 'bc3', format: srgb ? 'bc3-rgba-unorm-srgb' : 'bc3-rgba-unorm', blockWidth: 4, blockBytes: 16 };
      }
      return { codec: 'bc1', format: srgb ? 'bc1-rgba-unorm-srgb' : 'bc1-rgba-unorm', blockWidth: 4, blockBytes: 8 };
    }
    if (features?.has('texture-compression-etc2') && (source.encoding === 'etc1s' || srgb)) {
      if (hasAlpha) {
        return { codec: 'etc2-rgba', format: srgb ? 'etc2-rgba8unorm-srgb' : 'etc2-rgba8unorm', blockWidth: 4, blockBytes: 16 };
      }
      return { codec: 'etc2-rgb', format: srgb ? 'etc2-rgb8unorm-srgb' : 'etc2-rgb8unorm', blockWidth: 4, blockBytes: 8 };
    }
  }
  return { codec: 'rgba8', format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', blockWidth: 1, blockBytes: 4 };
}

export function ktx2LevelLayout(level: Ktx2BasisLevel, target: Ktx2TranscodeTarget) {
  const columns = Math.ceil(level.width / target.blockWidth);
  const rows = Math.ceil(level.height / target.blockWidth);
  const bytesPerRow = columns * target.blockBytes;
  return { width: columns * target.blockWidth, height: rows * target.blockWidth, bytesPerRow, byteLength: bytesPerRow * rows };
}

function sampledLevels(source: Ktx2BasisTexture, sampler?: GltfSamplerSettings): readonly Ktx2BasisLevel[] {
  const minFilter = sampler?.minFilter;
  return minFilter === 9984 || minFilter === 9985 || minFilter === 9986 || minFilter === 9987
    ? source.levels
    : source.levels.slice(0, 1);
}

export function estimateKtx2TextureBytes(
  source: Ktx2BasisTexture,
  features: TextureFeatures | undefined,
  sampler?: GltfSamplerSettings,
  colorSpace?: TerraTextureColorSpace,
): number {
  const target = selectKtx2TranscodeTarget(source, features, colorSpace);
  return sampledLevels(source, sampler).reduce((total, level) => total + ktx2LevelLayout(level, target).byteLength, 0);
}

/** The codec is injected by the application; the texture pipeline owns the target choice. */
export type BasisTextureTranscoder = (source: Ktx2BasisTexture, target: Ktx2TranscodeTarget, mipCount: number) =>
  Promise<readonly Uint8Array<ArrayBuffer>[]>;

export interface Ktx2GpuOptions {
  readonly transcoder: BasisTextureTranscoder;
  readonly sampler?: GltfSamplerSettings;
  readonly colorSpace?: TerraTextureColorSpace;
}

/** Uploads the authored mip levels selected by the glTF sampler. */
export async function uploadKtx2BasisTexture(
  device: GPUDevice,
  source: Ktx2BasisTexture,
  options: Ktx2GpuOptions,
): Promise<TerraTexture> {
  const { sampler, colorSpace, transcoder } = options;
  const maxDimension = device.limits.maxTextureDimension2D;
  if (source.width > maxDimension || source.height > maxDimension) fail('dimensions exceed maxTextureDimension2D ' + maxDimension);
  const samplerDescriptor = createGltfSamplerDescriptor(sampler, true);
  const levels = sampledLevels(source, sampler);
  const target = selectKtx2TranscodeTarget(source, device.features, colorSpace);
  const layouts = levels.map((level) => ktx2LevelLayout(level, target));
  const data = await transcoder(source, target, levels.length);
  if (data.length !== layouts.length ||
      layouts.some((layout, index) => !(data[index] instanceof Uint8Array) || data[index].byteLength !== layout.byteLength)) {
    fail('transcoder returned an invalid mip count or byte length');
  }

  let texture: GPUTexture | undefined;
  let result: TerraTexture | undefined;
  const errors: Promise<GPUError | null>[] = [];
  let scopeCount = 0;
  try {
    try {
      device.pushErrorScope('validation');
      scopeCount += 1;
      device.pushErrorScope('out-of-memory');
      scopeCount += 1;
      const uploaded = device.createTexture({
        size: { width: source.width, height: source.height },
        format: target.format,
        mipLevelCount: levels.length,
        usage: TEXTURE_BINDING_COPY_DST,
      });
      texture = uploaded;
      for (const [mipLevel, layout] of layouts.entries()) {
        device.queue.writeTexture(
          { texture: uploaded, mipLevel },
          data[mipLevel],
          { bytesPerRow: layout.bytesPerRow },
          { width: layout.width, height: layout.height },
        );
      }
      let destroyed = false;
      result = {
        texture: uploaded,
        view: uploaded.createView(),
        sampler: device.createSampler(samplerDescriptor),
        format: target.format,
        mipLevelCount: levels.length,
        destroy() {
          if (destroyed) return;
          destroyed = true;
          uploaded.destroy();
        },
      };
    } finally {
      for (let index = 0; index < scopeCount; index += 1) errors.push(device.popErrorScope());
      const outcomes = await Promise.all([...errors, device.queue.onSubmittedWorkDone()]);
      const error = outcomes.find((value): value is GPUError => value !== null && value !== undefined);
      if (error !== undefined) fail('GPU upload failed: ' + error.message);
    }
    return result;
  } catch (error) {
    texture?.destroy();
    throw error;
  }
}
