/**
 * Explicit HTTP(S) loader for glTF and GLB assets. Local-file import never
 * enters this path. Dependencies resolve against the main response URL.
 */
import { parseGLB } from './glb.ts';
import {
  isGltfImageMime,
  normalizeGltfDocumentToGlb,
  normalizeGltfLoadLimits,
  parseGltfJson,
  type GltfImageMime,
  type GltfResourceLoadOptions,
} from './gltf-local-files.ts';
import { EXT_MESHOPT_COMPRESSION } from './gltf-meshopt.ts';

export interface GltfUrlLoadOptions extends GltfResourceLoadOptions {
  /** Base for a relative model URL. Defaults to the browser's current URL. */
  baseUrl?: string | URL;
  fetch?: typeof globalThis.fetch;
  signal?: AbortSignal;
}

function httpUrl(input: string | URL, base?: string | URL): URL {
  const url = new URL(input, base);
  if ((url.protocol !== 'http:' && url.protocol !== 'https:') || url.username || url.password) {
    throw new TypeError('glTF URL must use HTTP or HTTPS without embedded credentials');
  }
  url.hash = '';
  return url;
}

function hasGlbMagic(bytes: Uint8Array): boolean {
  return bytes[0] === 0x67 && bytes[1] === 0x6c && bytes[2] === 0x54 && bytes[3] === 0x46;
}

/** Limit bytes delivered by the stream, including responses without a length header. */
async function readBounded(
  response: Response,
  url: URL,
  maxBytes: number,
  maxJsonBytes?: number,
): Promise<Uint8Array<ArrayBuffer>> {
  const label = 'glTF URL ' + url.origin + url.pathname;
  if (!response.ok || !response.body) {
    await response.body?.cancel().catch(() => undefined);
    throw new Error(label + ' request failed with HTTP ' + response.status);
  }
  const contentLength = response.headers.get('content-length');
  const absoluteLimit = Math.max(maxBytes, maxJsonBytes ?? 0);
  if (contentLength !== null && !response.headers.has('content-encoding') && Number(contentLength) > absoluteLimit) {
    await response.body.cancel().catch(() => undefined);
    throw new RangeError(label + ' exceeds its byte limit of ' + absoluteLimit);
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  const prefix = new Uint8Array(4);
  let size = 0;
  let limit = absoluteLimit;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (maxJsonBytes !== undefined && size < prefix.length) {
        prefix.set(value.subarray(0, prefix.length - size), size);
        if (size + value.byteLength >= prefix.length) {
          limit = hasGlbMagic(prefix) ? maxBytes : maxJsonBytes;
        }
      }
      size += value.byteLength;
      if (size > limit) throw new RangeError(label + ' exceeds its byte limit of ' + limit);
      if (value.byteLength) chunks.push(value);
    }
    if (!size) throw new Error(label + ' response is empty');
    if (size < prefix.length && maxJsonBytes !== undefined && size > maxJsonBytes) {
      throw new RangeError(label + ' exceeds its byte limit of ' + maxJsonBytes);
    }
  } catch (error) {
    await reader.cancel().catch(() => undefined);
    throw error;
  } finally {
    reader.releaseLock();
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

type GltfUrlResource = {
  path: string;
  blob: Blob;
  mimePath: string;
  mimeTypeHint?: GltfImageMime;
};

function hasUri(entries: unknown): boolean {
  return Array.isArray(entries) && entries.some(entry => typeof entry?.uri === 'string');
}

/**
 * Fetch a model and its referenced resources under the supplied byte and file
 * limits. Returns a self-contained GLB suitable for Terra's normal importers.
 */
export async function loadGltfUrlToGlb(
  input: string | URL,
  options: GltfUrlLoadOptions = {},
): Promise<Uint8Array<ArrayBuffer>> {
  const limits = normalizeGltfLoadLimits(options);
  const url = httpUrl(input, options.baseUrl ?? globalThis.location?.href);
  const fetch = options.fetch ?? globalThis.fetch;
  if (typeof fetch !== 'function') throw new TypeError('glTF URL loading requires fetch');
  const request = (target: URL) => {
    options.signal?.throwIfAborted();
    return fetch(target.href, { signal: options.signal, referrerPolicy:'no-referrer' });
  };
  const response = await request(url);
  const bytes = await readBounded(response, url, limits.maxTotalResourceBytes, limits.maxGltfFileBytes);
  options.signal?.throwIfAborted();
  const base = response.url ? httpUrl(response.url) : url;
  const isGlb = hasGlbMagic(bytes);
  const { json, bin } = isGlb ? parseGLB(bytes) : { json: parseGltfJson(bytes), bin: undefined };
  if (isGlb && !hasUri(json.buffers) && !hasUri(json.images) &&
      !(Array.isArray(json.bufferViews) && json.bufferViews.some(view =>
        view?.extensions && Object.hasOwn(view.extensions, EXT_MESHOPT_COMPRESSION))) &&
      !(Array.isArray(json.extensionsRequired) && json.extensionsRequired.includes(EXT_MESHOPT_COMPRESSION))) {
    return bytes;
  }

  const downloaded = new Map<string, Promise<GltfUrlResource>>();
  let availableBytes = limits.maxTotalResourceBytes - (bin?.byteLength ?? 0);

  const glb = await normalizeGltfDocumentToGlb(json, (uri, label) => {
    if (!uri) throw new TypeError(label + '.uri must identify a resource');
    const target = httpUrl(uri, base);
    const cached = downloaded.get(target.href);
    if (cached) return cached;
    if (downloaded.size >= limits.maxResourceFiles) {
      throw new RangeError(label + ' exceeds maxResourceFiles ' + limits.maxResourceFiles);
    }
    const pending = (async (): Promise<GltfUrlResource> => {
      const companion = await request(target);
      const resource = await readBounded(companion, target, Math.min(limits.maxResourceFileBytes, availableBytes));
      availableBytes -= resource.byteLength;
      const type = companion.headers.get('content-type')?.split(';')[0]?.trim().toLowerCase();
      return {
        path: target.href,
        blob: new Blob([resource]),
        mimePath: target.pathname,
        ...(isGltfImageMime(type) ? { mimeTypeHint: type } : {}),
      };
    })();
    downloaded.set(target.href, pending);
    return pending;
  }, limits, bin);
  options.signal?.throwIfAborted();
  return glb;
}
