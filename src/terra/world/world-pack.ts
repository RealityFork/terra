import { TerraWorldHierarchy, type TerraWorldNode, type TerraWorldPoint } from './world-streaming-hierarchy.ts';
import { validateTerraWorldResourceDependencies, type TerraWorldResource } from './world-residency.ts';

export interface TerraWorldPackFile {
  readonly path: string;
  readonly byteLength: number;
}

export interface TerraWorldPackResource extends TerraWorldResource {
  readonly kind: 'hlod' | 'detail' | 'gi' | 'collision' | 'height';
  readonly origin: TerraWorldPoint;
  readonly file: number;
  readonly offset: number;
  readonly byteLength: number;
  readonly sha256: string;
}

export interface TerraWorldPackCatalog {
  readonly format: 'terra-world-pack';
  readonly version: 1;
  readonly root: string;
  readonly nodes: readonly TerraWorldNode[];
  readonly files: readonly TerraWorldPackFile[];
  readonly resources: readonly TerraWorldPackResource[];
}

const catalogLimit = 4 * 1024 ** 2;
const resourceLimit = 128 * 1024 ** 2;

function invalid(field: string): never {
  throw new RangeError('Invalid Terra world pack ' + field);
}
function record(value: unknown) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return invalid('record');
  return value as Record<string, unknown>;
}
function items(value: unknown) {
  if (!Array.isArray(value)) return invalid('array');
  return value as unknown[];
}
function string(value: unknown, field: string) {
  if (typeof value !== 'string' || !value.trim() || value.length > 256) return invalid(field);
  return value;
}
function integer(value: unknown, field: string, minimum = 0) {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < minimum) return invalid(field);
  return value;
}
function point(value: unknown): TerraWorldPoint {
  const components = items(value);
  if (components.length !== 3 || !components.every(v => typeof v === 'number' && Number.isFinite(v))) return invalid('coordinates');
  return Object.freeze(components.slice()) as TerraWorldPoint;
}
function ids(value: unknown) {
  if (value === undefined) return undefined;
  const result = items(value).map(id => string(id, 'resource reference'));
  if (result.length !== new Set(result).size) return invalid('duplicate resource reference');
  return Object.freeze(result);
}

export function parseTerraWorldPackCatalog(input: unknown): TerraWorldPackCatalog {
  const catalog = record(input);
  if (catalog.format !== 'terra-world-pack' || catalog.version !== 1) return invalid('format or version');
  const files = Object.freeze(items(catalog.files).map(value => {
    const file = record(value);
    const path = string(file.path, 'file name');
    // Resolve only relative file names beside the manifest.
    if (!/^[a-z0-9_-][a-z0-9_.-]*\.pack$/i.test(path)) return invalid('file name');
    return Object.freeze({ path, byteLength: integer(file.byteLength, 'file size', 1) });
  }));
  if (new Set(files.map(file => file.path)).size !== files.length) return invalid('duplicate file');
  const byId = new Map<string, TerraWorldPackResource>();
  const ranges = files.map(() => [] as TerraWorldPackResource[]);
  const resources = Object.freeze(items(catalog.resources).map(value => {
    const resource = record(value);
    const id = string(resource.id, 'resource ID');
    const { kind } = resource;
    if (byId.has(id) || (kind !== 'hlod' && kind !== 'detail' && kind !== 'gi' && kind !== 'collision' && kind !== 'height')) return invalid('resource ' + id);
    const file = integer(resource.file, 'file index');
    const offset = integer(resource.offset, 'offset');
    const byteLength = integer(resource.byteLength, 'block size', 1);
    const sha256 = string(resource.sha256, 'SHA-256');
    if (!files[file] || byteLength > resourceLimit || offset > files[file]!.byteLength - byteLength || !/^[a-f0-9]{64}$/.test(sha256)) {
      return invalid('block ' + id);
    }
    const result: TerraWorldPackResource = Object.freeze({
      id, kind, file, offset, byteLength, sha256, origin: point(resource.origin),
      cpuBytes: integer(resource.cpuBytes, 'CPU charge', byteLength),
      gpuBytes: integer(resource.gpuBytes, 'GPU charge'),
      uploadBytes: integer(resource.uploadBytes, 'upload charge'),
      dependencies: ids(resource.dependencies),
    });
    if ((kind === 'collision' || kind === 'height') && (result.gpuBytes !== 0 || result.uploadBytes !== 0)) return invalid(kind + ' GPU charge');
    byId.set(id, result);
    ranges[file]!.push(result);
    return result;
  }));
  for (const blocks of ranges) {
    blocks.sort((a, b) => a.offset - b.offset);
    let end = 0;
    for (const block of blocks) {
      if (block.offset < end) return invalid('overlapping blocks');
      end = block.offset + block.byteLength;
    }
  }
  validateTerraWorldResourceDependencies(byId);
  const nodes: readonly TerraWorldNode[] = Object.freeze(items(catalog.nodes).map(value => {
    const node = record(value);
    const address = record(node.address);
    const level = integer(address.level, 'cell level');
    const height = node.height === undefined ? undefined : string(node.height, 'height ID');
    const visual = node.visual === undefined && height ? '' : string(node.visual, 'visual ID');
    const gi = node.gi === undefined ? undefined : string(node.gi, 'GI ID');
    const collision = node.collision === undefined ? undefined : string(node.collision, 'collision ID');
    const children = ids(node.children);
    if ((visual && byId.get(visual)?.kind !== (level ? 'hlod' : 'detail')) ||
        (height && byId.get(height)?.kind !== 'height') || (gi && byId.get(gi)?.kind !== 'gi') ||
        (collision && (byId.get(collision)?.kind !== 'collision' || children?.length))) return invalid('cell resources');
    const bounds = record(node.bounds);
    const error = node.geometricError;
    if (typeof error !== 'number' || !Number.isFinite(error) || error < 0) return invalid('geometric error');
    return Object.freeze({
      address: Object.freeze({ level, x: integer(address.x, 'cell x', Number.MIN_SAFE_INTEGER), z: integer(address.z, 'cell z', Number.MIN_SAFE_INTEGER) }),
      bounds: Object.freeze({ min: point(bounds.min), max: point(bounds.max) }), geometricError: error, visual, gi,
      ...(collision === undefined ? {} : { collision }),
      ...(height === undefined ? {} : { height }),
      children,
    });
  }));
  const root = string(catalog.root, 'root');
  new TerraWorldHierarchy(nodes, root);
  return Object.freeze({ format: 'terra-world-pack', version: 1, root, nodes, files, resources });
}

async function readBounded(response: Response, limit: number, exact?: number): Promise<Uint8Array<ArrayBuffer>> {
  if (!response.body) throw new Error('World pack response has no body');
  const reader = response.body.getReader();
  const bytes = new Uint8Array(limit);
  let offset = 0;
  try {
    for (;;) {
      const next = await reader.read();
      if (next.done) break;
      if (next.value.byteLength > limit - offset) throw new Error('World pack response exceeds its declared size');
      bytes.set(next.value, offset);
      offset += next.value.byteLength;
    }
    if (exact !== undefined && offset !== exact) throw new Error('Truncated world pack block');
    return bytes.subarray(0, offset);
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export async function openTerraWorldPack(manifestUrl: URL, options: { signal?: AbortSignal; fetch?: typeof fetch } = {}) {
  const request = options.fetch ?? globalThis.fetch.bind(globalThis);
  const manifestLocation = new URL(manifestUrl);
  const response = await request(manifestLocation, { signal: options.signal, redirect: 'error' });
  if (response.status !== 200) {
    await response.body?.cancel();
    throw new Error('World pack manifest HTTP ' + response.status);
  }
  const catalog = parseTerraWorldPackCatalog(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(await readBounded(response, catalogLimit))));
  const blocks = new Map(catalog.resources.map(resource => [resource.id, resource]));
  return {
    catalog,
    async load(id: string, signal?: AbortSignal): Promise<ArrayBuffer> {
      const block = blocks.get(id);
      if (!block) throw new RangeError('Unknown world pack block ' + id);
      signal?.throwIfAborted();
      const file = catalog.files[block.file]!;
      const end = block.offset + block.byteLength - 1;
      const range = block.offset + '-' + end;
      const response = await request(new URL(file.path, manifestLocation), { headers: { Range: 'bytes=' + range }, signal, redirect: 'error' });
      if (response.status !== 206 || response.headers.get('Content-Range') !== 'bytes ' + range + '/' + file.byteLength) {
        await response.body?.cancel();
        throw new Error('World pack requires the requested HTTP byte range for ' + id + ' (status ' + response.status + ')');
      }
      const bytes = await readBounded(response, block.byteLength, block.byteLength);
      const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
      signal?.throwIfAborted();
      const digest = Array.from(hash, x => x.toString(16).padStart(2, '0')).join('');
      if (digest !== block.sha256) throw new Error('World pack checksum mismatch for ' + id);
      return bytes.buffer;
    },
  };
}
