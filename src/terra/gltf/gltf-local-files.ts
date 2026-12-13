/**
 * Resolve a local .gltf package into the existing self-contained GLB import path.
 *
 * External URI resources must be supplied explicitly by the caller; bounded
 * base64 data URIs are decoded in place. This module never fetches URLs or
 * accesses the filesystem. External resource paths are relative package paths
 * and traversal/absolute/scheme paths are rejected.
 */
import { allocateGLB, GLBError } from './glb.ts';
import { parseTexturedSceneGLB, type TexturedSceneGLB, type TexturedSceneGLBOptions } from './gltf-textured-scene.ts';
import { parseAnimatedSceneGLB, type AnimatedSceneGLB, type AnimatedSceneGLBOptions } from './gltf-static-scene.ts';
import {
  decodeMeshoptView,
  EXT_MESHOPT_COMPRESSION,
  parseMeshoptView,
  removeMeshoptDeclarations,
  type TerraMeshoptDecoderSource,
} from './gltf-meshopt.ts';

export interface GltfLocalResourceFile {
  /** Explicit relative path supplied by the caller, usually File.webkitRelativePath or File.name. */
  readonly path: string;
  readonly blob: Blob;
}

export interface GltfResourceLoadOptions {
  maxGltfFileBytes?: number;
  maxResourceFileBytes?: number;
  maxTotalResourceBytes?: number;
  maxResourceFiles?: number;
  /** Supply the codec when the asset requires EXT_meshopt_compression. */
  meshoptDecoder?: TerraMeshoptDecoderSource;
}

export interface GltfLocalFilesLimits extends GltfResourceLoadOptions {
  /** Relative path of the .gltf inside the supplied package; resource URIs resolve from its directory. */
  gltfPath?: string;
}

export interface ParseTexturedSceneGltfFilesOptions extends TexturedSceneGLBOptions, GltfLocalFilesLimits {}

export interface ParseAnimatedSceneGltfFilesOptions extends AnimatedSceneGLBOptions, GltfLocalFilesLimits {}

export class GltfLocalFilesError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfLocalFilesError';
  }
}

type JsonObject = Record<string, unknown>;

const DEFAULT_MAX_GLTF_BYTES = 16 * 1024 * 1024;
const DEFAULT_MAX_RESOURCE_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_TOTAL_RESOURCE_BYTES = 256 * 1024 * 1024;
const DEFAULT_MAX_RESOURCE_FILES = 1024;
const BASE64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
export type GltfImageMime = 'image/png' | 'image/jpeg' | 'image/ktx2';
type SupportedDataMime = 'application/octet-stream' | 'application/gltf-buffer' | GltfImageMime;
interface DataUriMetadata {
  readonly uri: string;
  readonly mimeType: SupportedDataMime;
  readonly encoded: string;
  readonly decodedByteLength: number;
}

export function isGltfImageMime(value: unknown): value is GltfImageMime {
  return value === 'image/png' || value === 'image/jpeg' || value === 'image/ktx2';
}

function asObject(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfLocalFilesError(label + ' must be an object');
  }
  return value as JsonObject;
}

function asArray(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfLocalFilesError(label + ' must be an array');
  return value;
}

function safeLimit(value: number | undefined, fallback: number, label: string): number {
  const result = value ?? fallback;
  if (!Number.isSafeInteger(result) || result <= 0) {
    throw new GltfLocalFilesError(label + ' must be a positive safe integer');
  }
  return result;
}

export function normalizeGltfLoadLimits(options: GltfResourceLoadOptions) {
  return {
    maxGltfFileBytes: safeLimit(options.maxGltfFileBytes, DEFAULT_MAX_GLTF_BYTES, 'maxGltfFileBytes'),
    maxResourceFileBytes: safeLimit(options.maxResourceFileBytes, DEFAULT_MAX_RESOURCE_BYTES, 'maxResourceFileBytes'),
    maxTotalResourceBytes: safeLimit(options.maxTotalResourceBytes, DEFAULT_MAX_TOTAL_RESOURCE_BYTES, 'maxTotalResourceBytes'),
    maxResourceFiles: safeLimit(options.maxResourceFiles, DEFAULT_MAX_RESOURCE_FILES, 'maxResourceFiles'),
    meshoptDecoder: options.meshoptDecoder,
  };
}

function parseBase64DataUri(uri: string, label: string, maxDecodedBytes: number): DataUriMetadata {
  if (uri.slice(0, 5).toLowerCase() !== 'data:') {
    throw new GltfLocalFilesError(label + '.uri is not a data URI');
  }
  const comma = uri.indexOf(',');
  if (comma < 0) throw new GltfLocalFilesError(label + '.uri data URI is missing its comma separator');
  const headerParts = uri.slice(5, comma).split(';');
  const rawMime = headerParts[0]?.toLowerCase();
  if (headerParts.length !== 2 || headerParts[1]?.toLowerCase() !== 'base64') {
    throw new GltfLocalFilesError(label + '.uri supports only explicit base64 data URIs');
  }
  if (rawMime !== 'application/octet-stream' && rawMime !== 'application/gltf-buffer' && !isGltfImageMime(rawMime)) {
    throw new GltfLocalFilesError(label + '.uri data URI MIME type is unsupported');
  }
  const payload = uri.slice(comma + 1);
  const maxEncodedLength = 4 * Math.ceil(maxDecodedBytes / 3);
  // URI escaping can expand each base64 byte into three characters. Bound the
  // escaped input before allocating a decoded string, then bound it again below.
  if (!Number.isSafeInteger(maxEncodedLength) || !Number.isSafeInteger(maxEncodedLength * 3) ||
      payload.length > maxEncodedLength * 3) {
    throw new GltfLocalFilesError(label + '.uri decoded data exceeds maxResourceFileBytes ' + maxDecodedBytes);
  }
  let encoded: string;
  try {
    encoded = payload.includes('%') ? decodeURIComponent(payload) : payload;
  } catch {
    throw new GltfLocalFilesError(label + '.uri contains malformed percent encoding');
  }
  if (encoded.length > maxEncodedLength) {
    throw new GltfLocalFilesError(label + '.uri decoded data exceeds maxResourceFileBytes ' + maxDecodedBytes);
  }
  if (encoded.length === 0 || encoded.length % 4 !== 0 ||
      !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(encoded)) {
    throw new GltfLocalFilesError(label + '.uri contains malformed base64 data');
  }
  const padding = encoded.endsWith('==') ? 2 : encoded.endsWith('=') ? 1 : 0;
  const decodedByteLength = (encoded.length / 4) * 3 - padding;
  if (!Number.isSafeInteger(decodedByteLength) || decodedByteLength <= 0 || decodedByteLength > maxDecodedBytes) {
    throw new GltfLocalFilesError(label + '.uri decoded data exceeds maxResourceFileBytes ' + maxDecodedBytes);
  }
  const lastQuartet = encoded.slice(-4);
  if ((padding === 2 && (BASE64_ALPHABET.indexOf(lastQuartet[1]!) & 0x0f) !== 0) ||
      (padding === 1 && (BASE64_ALPHABET.indexOf(lastQuartet[2]!) & 0x03) !== 0)) {
    throw new GltfLocalFilesError(label + '.uri contains non-canonical base64 padding bits');
  }
  return {
    uri,
    mimeType: rawMime,
    encoded,
    decodedByteLength,
  };
}

function decodeBase64DataUri(metadata: DataUriMetadata): Uint8Array {
  const output = new Uint8Array(metadata.decodedByteLength);
  let cursor = 0;
  for (let offset = 0; offset < metadata.encoded.length; offset += 4) {
    const a = BASE64_ALPHABET.indexOf(metadata.encoded[offset]!);
    const b = BASE64_ALPHABET.indexOf(metadata.encoded[offset + 1]!);
    const third = metadata.encoded[offset + 2]!;
    const fourth = metadata.encoded[offset + 3]!;
    const c = third === '=' ? 0 : BASE64_ALPHABET.indexOf(third);
    const d = fourth === '=' ? 0 : BASE64_ALPHABET.indexOf(fourth);
    output[cursor++] = (a << 2) | (b >> 4);
    if (third !== '=') output[cursor++] = ((b & 0x0f) << 4) | (c >> 2);
    if (fourth !== '=') output[cursor++] = ((c & 0x03) << 6) | d;
  }
  return output;
}

function canonicalRelativePath(raw: string, label: string, decodeUri: boolean): string {
  if (typeof raw !== 'string' || raw.length === 0) throw new GltfLocalFilesError(label + ' must be non-empty');
  // Delimiters in a URI are not filenames; escaped delimiters are ordinary
  // characters in explicitly supplied local paths. Encoded separators remain forbidden.
  if (decodeUri && (raw.includes('?') || raw.includes('#') || /%2f|%5c/i.test(raw))) {
    throw new GltfLocalFilesError(label + ' must be a plain relative path');
  }
  let path: string;
  try {
    path = decodeUri ? decodeURIComponent(raw) : raw;
  } catch {
    throw new GltfLocalFilesError(label + ' contains malformed percent encoding');
  }
  if (!path || path.startsWith('/') || path.startsWith('\\') ||
      /^[A-Za-z][A-Za-z0-9+.-]*:/.test(path) || path.includes('\\') ||
      path.includes('\0')) {
    throw new GltfLocalFilesError(label + ' must be a plain relative path');
  }
  const parts = path.split('/');
  if (parts.some((part) => part === '..')) {
    throw new GltfLocalFilesError(label + ' must not contain parent-directory traversal');
  }
  const normalized = parts.filter((part) => part !== '' && part !== '.').join('/');
  if (!normalized) throw new GltfLocalFilesError(label + ' must identify a file');
  return normalized;
}

function buildFileIndex(files: readonly GltfLocalResourceFile[], maxFiles: number): Map<string, GltfLocalResourceFile[]> {
  if (!Array.isArray(files)) throw new GltfLocalFilesError('resourceFiles must be an array');
  if (files.length > maxFiles) {
    throw new GltfLocalFilesError('resourceFiles count exceeds maxResourceFiles ' + maxFiles);
  }
  const index = new Map<string, GltfLocalResourceFile[]>();
  for (let i = 0; i < files.length; i += 1) {
    const item = files[i];
    if (!item || !(item.blob instanceof Blob)) {
      throw new GltfLocalFilesError('resourceFiles[' + i + '] must contain a Blob');
    }
    const path = canonicalRelativePath(item.path, 'resourceFiles[' + i + '].path', false);
    const existing = index.get(path) ?? [];
    existing.push(item);
    index.set(path, existing);
  }
  return index;
}

function uriResourcePath(uri: unknown, label: string, baseDirectory: string): string {
  if (typeof uri !== 'string') throw new GltfLocalFilesError(label + '.uri must be a local relative URI');
  if (/^data:/i.test(uri)) {
    throw new GltfLocalFilesError(label + '.uri data URIs are unsupported; provide a local resource file');
  }
  const relative = canonicalRelativePath(uri, label + '.uri', true);
  return baseDirectory ? baseDirectory + '/' + relative : relative;
}

function findResource(
  path: string,
  index: ReadonlyMap<string, readonly GltfLocalResourceFile[]>,
  label: string,
): GltfLocalResourceFile {
  const matches = index.get(path);
  if (!matches || matches.length === 0) {
    throw new GltfLocalFilesError(label + ' references "' + path + '", which was not supplied');
  }
  if (matches.length !== 1) {
    throw new GltfLocalFilesError(label + ' references ambiguous supplied path "' + path + '"');
  }
  return matches[0]!;
}

async function readResource(
  path: string,
  file: GltfLocalResourceFile,
  cache: Map<string, Uint8Array>,
  maxResourceBytes: number,
  label: string,
): Promise<Uint8Array> {
  const cached = cache.get(path);
  if (cached) return cached;
  if (!Number.isSafeInteger(file.blob.size) || file.blob.size <= 0 || file.blob.size > maxResourceBytes) {
    throw new GltfLocalFilesError(label + ' byteLength must be positive and no greater than maxResourceFileBytes ' + maxResourceBytes);
  }
  const bytes = new Uint8Array(await file.blob.arrayBuffer());
  if (bytes.byteLength !== file.blob.size || bytes.byteLength > maxResourceBytes) {
    throw new GltfLocalFilesError(label + ' changed size while being read or exceeds its limit');
  }
  cache.set(path, bytes);
  return bytes;
}

function validateByteLength(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
    throw new GltfLocalFilesError(label + ' must be a positive safe integer');
  }
  return value;
}

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

function mimeFromPath(path: string, label: string): GltfImageMime {
  const extension = path.slice(path.lastIndexOf('.') + 1).toLowerCase();
  if (extension === 'png') return 'image/png';
  if (extension === 'jpg' || extension === 'jpeg') return 'image/jpeg';
  if (extension === 'ktx2') return 'image/ktx2';
  throw new GltfLocalFilesError(label + ' must use a .png, .jpg, .jpeg, or .ktx2 filename');
}

function allocateGlb(json: JsonObject, binaryLength: number, maxTotalBytes: number) {
  try {
    return allocateGLB(json, binaryLength, maxTotalBytes);
  } catch (error) {
    if (!(error instanceof GLBError)) throw error;
    throw new GltfLocalFilesError('resolved GLB exceeds maxTotalResourceBytes ' + maxTotalBytes);
  }
}

export function parseGltfJson(sourceBytes: Uint8Array): JsonObject {
  let parsed: unknown;
  try {
    parsed = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(sourceBytes));
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new GltfLocalFilesError('gltfFile is not valid UTF-8 JSON: ' + detail);
  }
  return asObject(parsed, 'glTF document');
}

/**
 * Resolve a JSON glTF and its explicitly supplied resources into a self-contained GLB.
 * The optional Meshopt codec is initialized only for assets with compressed views.
 */
export async function resolveLocalGltfFilesToGlb(
  gltfFile: Blob,
  resourceFiles: readonly GltfLocalResourceFile[],
  options: GltfLocalFilesLimits = {},
): Promise<Uint8Array<ArrayBuffer>> {
  if (!(gltfFile instanceof Blob)) throw new GltfLocalFilesError('gltfFile must be a Blob or File');
  const limits = normalizeGltfLoadLimits(options);
  const gltfPath = options.gltfPath === undefined ? '' : canonicalRelativePath(options.gltfPath, 'gltfPath', false);
  const pathSeparator = gltfPath.lastIndexOf('/');
  const baseDirectory = pathSeparator < 0 ? '' : gltfPath.slice(0, pathSeparator);
  if (gltfFile.size <= 0 || gltfFile.size > limits.maxGltfFileBytes) {
    throw new GltfLocalFilesError('gltfFile byteLength must be in 1..' + limits.maxGltfFileBytes);
  }
  const sourceBytes = new Uint8Array(await gltfFile.arrayBuffer());
  if (sourceBytes.byteLength !== gltfFile.size) throw new GltfLocalFilesError('gltfFile changed size while being read');
  const document = parseGltfJson(sourceBytes);
  const fileIndex = buildFileIndex(resourceFiles, limits.maxResourceFiles);
  return normalizeGltfDocumentToGlb(document, (uri, label) => {
    const path = uriResourcePath(uri, label, baseDirectory);
    return { path, blob: findResource(path, fileIndex, label).blob };
  }, limits);
}

type ExternalResource = GltfLocalResourceFile & {
  readonly mimePath?: string;
  readonly mimeTypeHint?: GltfImageMime;
};
type Resource = {
  readonly path: string;
  readonly byteLength: number;
  readonly mimePath: string;
  readonly mimeTypeHint?: GltfImageMime;
  readonly mimeType?: SupportedDataMime;
  read(): Uint8Array | Promise<Uint8Array>;
};

/** Internal packing path shared by the local package and explicit URL loaders. */
export async function normalizeGltfDocumentToGlb(
  document: JsonObject,
  resolveExternalResource: (uri: string, label: string) => ExternalResource | Promise<ExternalResource>,
  limits: ReturnType<typeof normalizeGltfLoadLimits>,
  embeddedBin?: Uint8Array,
): Promise<Uint8Array<ArrayBuffer>> {
  const { maxResourceFileBytes, maxTotalResourceBytes, meshoptDecoder } = limits;
  const sourceBuffers = document.buffers === undefined ? [] : asArray(document.buffers, 'buffers');
  const sourceViews = document.bufferViews === undefined ? [] : asArray(document.bufferViews, 'bufferViews');
  const sourceImages = document.images === undefined ? [] : asArray(document.images, 'images');
  const required = Array.isArray(document.extensionsRequired) && document.extensionsRequired.includes(EXT_MESHOPT_COMPRESSION);
  const resolveCache = new Map<string, Resource>();
  const fileCache = new Map<string, Uint8Array>();
  const resourceSizes = new Map<string, number>();
  let resolvedResourceBytes = embeddedBin?.byteLength ?? 0;
  if (resolvedResourceBytes > maxTotalResourceBytes) {
    throw new GltfLocalFilesError('embedded BIN exceeds maxTotalResourceBytes ' + maxTotalResourceBytes);
  }

  const getResource = async (uri: unknown, label: string): Promise<Resource> => {
    if (typeof uri !== 'string') throw new GltfLocalFilesError(label + '.uri must be a local relative URI or supported data URI');
    const cached = resolveCache.get(uri);
    if (cached) return cached;
    let resource: Resource;
    if (/^data:/i.test(uri)) {
      const metadata = parseBase64DataUri(uri, label, maxResourceFileBytes);
      let bytes: Uint8Array | undefined;
      resource = {
        path: uri,
        byteLength: metadata.decodedByteLength,
        mimePath: uri,
        mimeType: metadata.mimeType,
        read: () => bytes ??= decodeBase64DataUri(metadata),
      };
    } else {
      const file = await resolveExternalResource(uri, label);
      if (!Number.isSafeInteger(file.blob.size) || file.blob.size <= 0 || file.blob.size > maxResourceFileBytes) {
        throw new GltfLocalFilesError(label + ' byteLength must be positive and no greater than maxResourceFileBytes ' + maxResourceFileBytes);
      }
      resource = {
        path: file.path,
        byteLength: file.blob.size,
        mimePath: file.mimePath ?? file.path,
        ...(file.mimeTypeHint === undefined ? {} : { mimeTypeHint: file.mimeTypeHint }),
        read: () => readResource(file.path, file, fileCache, maxResourceFileBytes, label),
      };
    }
    if (!resourceSizes.has(resource.path)) {
      resolvedResourceBytes += resource.byteLength;
      if (!Number.isSafeInteger(resolvedResourceBytes) || resolvedResourceBytes > maxTotalResourceBytes) {
        throw new GltfLocalFilesError('referenced local resources exceed maxTotalResourceBytes ' + maxTotalResourceBytes);
      }
      resourceSizes.set(resource.path, resource.byteLength);
    }
    resolveCache.set(uri, resource);
    return resource;
  };

  const bufferDefinitions = sourceBuffers.map((value, i) => {
    const label = 'buffers[' + i + ']';
    const buffer = asObject(value, label);
    const byteLength = validateByteLength(buffer.byteLength, label + '.byteLength');
    const extensions = buffer.extensions === undefined ? {} : asObject(buffer.extensions, label + '.extensions');
    if (Object.keys(extensions).some(name => name !== EXT_MESHOPT_COMPRESSION)) {
      throw new GltfLocalFilesError(label + '.extensions cannot be remapped by local-file conversion');
    }
    const marker = Object.hasOwn(extensions, EXT_MESHOPT_COMPRESSION)
      ? asObject(extensions[EXT_MESHOPT_COMPRESSION], label + ' Meshopt entry').fallback
      : undefined;
    if (marker !== undefined && typeof marker !== 'boolean') {
      throw new GltfLocalFilesError(label + ' Meshopt fallback must be a boolean');
    }
    const embedded = i === 0 && buffer.uri === undefined && embeddedBin !== undefined;
    if (embedded && (byteLength > embeddedBin.byteLength || embeddedBin.byteLength - byteLength > 3)) {
      throw new GltfLocalFilesError('Invalid embedded BIN length');
    }
    return { byteLength, uri: buffer.uri, embedded, fallback: marker === true };
  });

  const ordinaryBuffers = new Set<number>();
  const fallbackBuffers = new Set<number>();
  const compressedBuffers = new Set<number>();
  const views = sourceViews.map((value, i) => {
    const label = 'bufferViews[' + i + ']';
    const view = asObject(value, label);
    const buffer = view.buffer;
    if (typeof buffer !== 'number' || !Number.isSafeInteger(buffer) || buffer < 0 || buffer >= bufferDefinitions.length) {
      throw new GltfLocalFilesError(label + '.buffer references a missing buffer');
    }
    const byteOffset = view.byteOffset === undefined ? 0 : view.byteOffset;
    const byteLength = view.byteLength;
    const capacity = bufferDefinitions[buffer]!.byteLength;
    if (typeof byteOffset !== 'number' || !Number.isSafeInteger(byteOffset) || byteOffset < 0 ||
        typeof byteLength !== 'number' || !Number.isSafeInteger(byteLength) || byteLength <= 0 ||
        byteOffset > capacity || byteLength > capacity - byteOffset) {
      throw new GltfLocalFilesError(label + ' range is invalid');
    }
    const extensions = view.extensions === undefined ? {} : asObject(view.extensions, label + '.extensions');
    if (Object.keys(extensions).some(name => name !== EXT_MESHOPT_COMPRESSION)) {
      throw new GltfLocalFilesError(label + '.extensions cannot be remapped by local-file conversion');
    }
    if (!Object.hasOwn(extensions, EXT_MESHOPT_COMPRESSION)) {
      ordinaryBuffers.add(buffer);
      return { view, buffer, byteOffset, byteLength };
    }
    const compressed = parseMeshoptView(view, extensions[EXT_MESHOPT_COMPRESSION], byteLength, bufferDefinitions, label);
    fallbackBuffers.add(buffer);
    compressedBuffers.add(compressed.buffer);
    if (!bufferDefinitions[buffer]!.embedded && bufferDefinitions[buffer]!.uri === undefined && !required) {
      throw new GltfLocalFilesError(label + ' has no Meshopt fallback bytes and requires ' + EXT_MESHOPT_COMPRESSION);
    }
    return { view, buffer, byteOffset, byteLength, compressed };
  });
  for (const [i, buffer] of bufferDefinitions.entries()) {
    if (buffer.fallback && (ordinaryBuffers.has(i) || compressedBuffers.has(i))) {
      throw new GltfLocalFilesError('buffers[' + i + '] Meshopt fallback is referenced as ordinary or compressed data');
    }
  }
  const suppliedCodec = compressedBuffers.size && typeof meshoptDecoder === 'function' ? await meshoptDecoder() : meshoptDecoder;
  const codec = compressedBuffers.size && typeof suppliedCodec === 'object' && suppliedCodec?.supported &&
    typeof suppliedCodec.decodeGltfBuffer === 'function' ? suppliedCodec : undefined;
  if (required && (!codec || !compressedBuffers.size)) {
    throw new GltfLocalFilesError(EXT_MESHOPT_COMPRESSION + ' is required and needs compressed views and a supported Meshopt decoder');
  }

  const preserveBuffer = bufferDefinitions.map((buffer, i) => {
    const usedByCore = ordinaryBuffers.has(i) || (!codec && fallbackBuffers.has(i));
    const isMeshoptBuffer = buffer.fallback || fallbackBuffers.has(i) || compressedBuffers.has(i);
    return usedByCore || !isMeshoptBuffer;
  });

  // Complete validation and allocation planning before reading local resource blobs.
  const bufferResources: Array<Resource | undefined> = [];
  for (const [i, buffer] of bufferDefinitions.entries()) {
    if (!preserveBuffer[i] && !(codec && compressedBuffers.has(i))) continue;
    if (buffer.embedded) continue;
    const label = 'buffers[' + i + ']';
    if (typeof buffer.uri !== 'string') throw new GltfLocalFilesError(label + '.uri is required for .gltf local-file loading');
    const resolved = await getResource(buffer.uri, label);
    if (resolved.mimeType !== undefined && resolved.mimeType !== 'application/octet-stream' && resolved.mimeType !== 'application/gltf-buffer') {
      throw new GltfLocalFilesError(label + '.uri data URI must use application/octet-stream or application/gltf-buffer MIME type');
    }
    if (resolved.byteLength < buffer.byteLength) {
      throw new GltfLocalFilesError(label + ' declared ' + buffer.byteLength + ' bytes but resource has ' + resolved.byteLength);
    }
    bufferResources[i] = resolved;
  }
  const imageResolutions: Array<{ resource: Resource; mimeType: GltfImageMime } | undefined> = [];
  for (const [i, value] of sourceImages.entries()) {
    const label = 'images[' + i + ']';
    const image = asObject(value, label);
    if (image.uri === undefined) {
      imageResolutions.push(undefined);
      continue;
    }
    if (image.bufferView !== undefined) throw new GltfLocalFilesError(label + ' must specify uri or bufferView, not both');
    const resolved = await getResource(image.uri, label);
    if (resolved.mimeType === 'application/octet-stream' || resolved.mimeType === 'application/gltf-buffer') {
      throw new GltfLocalFilesError(label + '.uri data URI must use image/png, image/jpeg, or image/ktx2 MIME type');
    }
    if (resolved.mimeType !== undefined && image.mimeType !== undefined && image.mimeType !== resolved.mimeType) {
      throw new GltfLocalFilesError(label + '.mimeType must match its data URI MIME type');
    }
    const mimeType = resolved.mimeType ?? (image.mimeType === undefined
      ? resolved.mimeTypeHint ?? mimeFromPath(resolved.mimePath, label)
      : image.mimeType);
    if (!isGltfImageMime(mimeType)) {
      throw new GltfLocalFilesError(label + '.mimeType must be image/png, image/jpeg, or image/ktx2');
    }
    imageResolutions.push({ resource: resolved, mimeType });
  }

  let binaryLength = 0;
  const reserve = (length: number): number => {
    const offset = align4(binaryLength);
    binaryLength = offset + length;
    if (!Number.isSafeInteger(binaryLength) || binaryLength > maxTotalResourceBytes) {
      throw new GltfLocalFilesError('combined binary data exceeds maxTotalResourceBytes ' + maxTotalResourceBytes);
    }
    return offset;
  };
  const bufferOffsets = bufferDefinitions.map((buffer, i) => preserveBuffer[i] ? reserve(buffer.byteLength) : undefined);
  const rewrittenViews: Array<JsonObject & { byteOffset: number }> = views.map(item => {
    const { view, buffer, byteOffset, byteLength, compressed } = item;
    if (!compressed) return { ...view, buffer: 0, byteOffset: bufferOffsets[buffer]! + byteOffset };
    const { extensions: _removed, ...rest } = view;
    return {
      ...rest,
      buffer: 0,
      byteOffset: codec ? reserve(byteLength) : bufferOffsets[buffer]! + byteOffset,
    };
  });

  const imageCopies: { offset: number; resource: Resource }[] = [];
  const rewrittenImages = sourceImages.map((value, i) => {
    const image = value as JsonObject;
    const resolved = imageResolutions[i];
    if (!resolved) return image;
    const offset = reserve(resolved.resource.byteLength);
    const bufferView = rewrittenViews.length;
    imageCopies.push({ offset, resource: resolved.resource });
    rewrittenViews.push({ buffer: 0, byteOffset: offset, byteLength: resolved.resource.byteLength });
    return { ...image, bufferView, mimeType: resolved.mimeType, uri: undefined };
  });
  const rewrittenDocument = {
    ...document,
    buffers: binaryLength === 0 ? [] : [{ byteLength: binaryLength }],
    bufferViews: rewrittenViews,
    images: rewrittenImages,
  };
  if (compressedBuffers.size) removeMeshoptDeclarations(rewrittenDocument);
  const { bytes, bin } = allocateGlb(rewrittenDocument, binaryLength, maxTotalResourceBytes);
  if (codec) await codec.ready;
  const readBuffer = async (i: number) => {
    const definition = bufferDefinitions[i]!;
    const source = definition.embedded ? embeddedBin! : await bufferResources[i]!.read();
    return source.subarray(0, definition.byteLength);
  };
  for (const [i, offset] of bufferOffsets.entries()) {
    if (offset !== undefined) bin.set(await readBuffer(i), offset);
  }
  for (const { offset, resource } of imageCopies) bin.set(await resource.read(), offset);
  if (codec) {
    for (const [i, item] of views.entries()) {
      if (!item.compressed) continue;
      const start = rewrittenViews[i]!.byteOffset;
      const target = bin.subarray(start, start + item.byteLength);
      decodeMeshoptView(codec, target, await readBuffer(item.compressed.buffer), item.compressed, i);
    }
  }
  return bytes;
}

/** Resolve explicit local resources and pass the resulting GLB through the existing textured importer. */
export async function parseTexturedSceneGltfFiles(
  gltfFile: Blob,
  resourceFiles: readonly GltfLocalResourceFile[],
  options: ParseTexturedSceneGltfFilesOptions = {},
): Promise<TexturedSceneGLB> {
  const {
    gltfPath,
    maxGltfFileBytes,
    maxResourceFileBytes,
    maxTotalResourceBytes,
    maxResourceFiles,
    meshoptDecoder,
    ...importOptions
  } = options;
  const glb = await resolveLocalGltfFilesToGlb(gltfFile, resourceFiles, {
    ...(gltfPath === undefined ? {} : { gltfPath }),
    ...(maxGltfFileBytes === undefined ? {} : { maxGltfFileBytes }),
    ...(maxResourceFileBytes === undefined ? {} : { maxResourceFileBytes }),
    ...(maxTotalResourceBytes === undefined ? {} : { maxTotalResourceBytes }),
    ...(maxResourceFiles === undefined ? {} : { maxResourceFiles }),
    ...(meshoptDecoder === undefined ? {} : { meshoptDecoder }),
  });
  return parseTexturedSceneGLB(glb, importOptions);
}

/**
 * Resolve explicit local resources into a self-contained GLB and import its scene/animations.
 * KHR_lights_punctual remains opt-in through `punctualLightsHandling:'external'`; when enabled,
 * its descriptors are validated and returned with node-index bindings to the imported scene.
 */
export async function parseAnimatedSceneGltfFiles(
  gltfFile: Blob,
  resourceFiles: readonly GltfLocalResourceFile[],
  requestedSceneIndex?: number,
  options: ParseAnimatedSceneGltfFilesOptions = {},
): Promise<AnimatedSceneGLB> {
  const {
    gltfPath,
    maxGltfFileBytes,
    maxResourceFileBytes,
    maxTotalResourceBytes,
    maxResourceFiles,
    meshoptDecoder,
    ...importOptions
  } = options;
  const glb = await resolveLocalGltfFilesToGlb(gltfFile, resourceFiles, {
    ...(gltfPath === undefined ? {} : { gltfPath }),
    ...(maxGltfFileBytes === undefined ? {} : { maxGltfFileBytes }),
    ...(maxResourceFileBytes === undefined ? {} : { maxResourceFileBytes }),
    ...(maxTotalResourceBytes === undefined ? {} : { maxTotalResourceBytes }),
    ...(maxResourceFiles === undefined ? {} : { maxResourceFiles }),
    ...(meshoptDecoder === undefined ? {} : { meshoptDecoder }),
  });
  return parseAnimatedSceneGLB(glb, requestedSceneIndex, importOptions);
}
