import { parseGLB, type GLTFDocument } from './glb.ts';
import type { GLTFComponentType } from './gltf-accessor.ts';

export const KHR_DRACO_MESH_COMPRESSION = 'KHR_draco_mesh_compression';

type DracoPrimitiveMode = 4 | 5;
type DracoIndexType = 5121 | 5123 | 5125;

export interface TerraDracoAttributeTarget {
  readonly semantic: string;
  readonly uniqueId: number;
  readonly componentType: GLTFComponentType;
  readonly components: number;
  readonly byteStride: number;
  readonly bytes: Uint8Array;
}

export interface TerraDracoIndexTarget {
  readonly componentType: DracoIndexType;
  readonly count: number;
  readonly bytes: Uint8Array;
}

export interface TerraDracoDecodeRequest {
  /** Read-only view of the embedded compressed data. */
  readonly source: Uint8Array;
  readonly mode: DracoPrimitiveMode;
  readonly pointCount: number;
  readonly attributes: readonly TerraDracoAttributeTarget[];
  readonly indices?: TerraDracoIndexTarget;
}

export interface TerraDracoDecoder {
  /** Validate the decoded counts and fill the supplied destinations with little-endian data. */
  decodePrimitive(request: TerraDracoDecodeRequest): void | Promise<void>;
}

export type TerraDracoDecoderSource = TerraDracoDecoder | (() => Promise<TerraDracoDecoder>);

type AttributePlan = Omit<TerraDracoAttributeTarget, 'bytes'> & Destination;
type IndexPlan = Omit<TerraDracoIndexTarget, 'bytes'> & Destination;
interface Destination {
  offset: number;
  length: number;
}
interface DecodeJob {
  label: string;
  source: Uint8Array;
  mode: DracoPrimitiveMode;
  pointCount: number;
  attributes: AttributePlan[];
  indices?: IndexPlan;
}

const COMPONENT_BYTES: Record<GLTFComponentType, number> = {
  5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4,
};
const VECTOR_COMPONENTS = new Map<unknown, number>([['SCALAR', 1], ['VEC2', 2], ['VEC3', 3], ['VEC4', 4]]);
const align4 = (bytes: number) => Math.ceil(bytes / 4) * 4;

function object(value: unknown, label: string): GLTFDocument {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new TypeError(`${label} must be an object`);
  return value as GLTFDocument;
}

function integer(value: unknown, label: string, min = 0): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min) {
    throw new RangeError(`Invalid ${label}`);
  }
  return value;
}

function accessorLayout(accessor: GLTFDocument, label: string) {
  const componentType = integer(accessor.componentType, `${label} componentType`) as GLTFComponentType;
  const componentBytes = COMPONENT_BYTES[componentType];
  const components = VECTOR_COMPONENTS.get(accessor.type);
  if (!componentBytes || !components) throw new Error(`${label} has an unsupported Draco accessor format`);
  const count = integer(accessor.count, `${label} count`, 1);
  return { componentType, components, count, elementBytes: componentBytes * components };
}

function checkIndexValues(target: TerraDracoIndexTarget, pointCount: number) {
  const data = new DataView(target.bytes.buffer, target.bytes.byteOffset, target.bytes.byteLength);
  const width = COMPONENT_BYTES[target.componentType];
  const restartIndex = 2 ** (8 * width) - 1;
  for (let offset = 0; offset < data.byteLength; offset += width) {
    const index = width === 1 ? data.getUint8(offset)
      : width === 2 ? data.getUint16(offset, true) : data.getUint32(offset, true);
    if (index >= pointCount || index === restartIndex) throw new RangeError('Decoded Draco index is out of range');
  }
}

/**
 * Expand Draco primitives in a self-contained GLB before passing it to Terra's
 * ordinary importer. The codec is initialized only after the GLB and its planned
 * decoded output fit the byte limit. Without a codec, optional Draco primitives
 * use their ordinary accessors and required Draco primitives fail.
 */
export async function decodeTerraDracoGlb(
  bytes: Uint8Array<ArrayBuffer>,
  decoder?: TerraDracoDecoderSource,
  maxBytes = 64 * 1024 * 1024,
): Promise<Uint8Array<ArrayBuffer>> {
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 32 || maxBytes > 0xffffffff || bytes.byteLength > maxBytes) {
    throw new RangeError('GLB exceeds the Draco byte limit');
  }
  const { json, bin } = parseGLB(bytes);
  const required = Array.isArray(json.extensionsRequired) && json.extensionsRequired.includes(KHR_DRACO_MESH_COMPRESSION);
  const used = Array.isArray(json.extensionsUsed) && json.extensionsUsed.includes(KHR_DRACO_MESH_COMPRESSION);
  const meshes = Array.isArray(json.meshes) ? json.meshes : [];
  const primitives: { primitive: GLTFDocument; extensions: GLTFDocument; label: string }[] = [];

  for (const [meshId, mesh] of meshes.entries()) {
    if (!Array.isArray(mesh?.primitives)) continue;
    for (const [primitiveId, candidate] of mesh.primitives.entries()) {
      if (candidate?.extensions && Object.hasOwn(candidate.extensions, KHR_DRACO_MESH_COMPRESSION)) {
        const label = `meshes[${meshId}].primitives[${primitiveId}]`;
        primitives.push({ primitive: object(candidate, label), extensions: object(candidate.extensions, `${label}.extensions`), label });
      }
    }
  }

  if (!primitives.length) {
    if (required) throw new Error('GLB requires Draco but contains no Draco primitives');
    return bytes;
  }
  if (!used) throw new Error('GLB must declare KHR_draco_mesh_compression in extensionsUsed');
  if (!decoder && required) throw new Error('GLB requires a Draco decoder');
  if (!bin || !Array.isArray(json.buffers) || json.buffers.length !== 1) {
    throw new Error('Draco GLB requires a single embedded BIN buffer');
  }

  const buffer = object(json.buffers[0], 'buffers[0]');
  if (buffer.uri !== undefined) throw new Error('Draco GLB buffer 0 must be embedded');
  const embeddedLength = integer(buffer.byteLength, 'BIN byteLength', 1);
  if (embeddedLength > bin.length || bin.length - embeddedLength > 3) throw new RangeError('Invalid embedded BIN length');

  const sourceViews: unknown[] = Array.isArray(json.bufferViews) ? json.bufferViews : [];
  const sourceAccessors: unknown[] = Array.isArray(json.accessors) ? json.accessors : [];
  const views = [...sourceViews];
  const accessors = [...sourceAccessors];
  const jobs: DecodeJob[] = [];
  const encoder = new TextEncoder();
  const accessorJsonSizes = new WeakMap<GLTFDocument, number>();
  let addedJsonBytes = 0;
  let binaryLength = embeddedLength;

  function embeddedView(index: unknown, label: string) {
    const view = object(sourceViews[integer(index, `${label} bufferView`)], `${label} bufferView`);
    const offset = integer(view.byteOffset ?? 0, `${label} bufferView byteOffset`);
    const length = integer(view.byteLength, `${label} bufferView byteLength`, 1);
    if (view.buffer !== 0 || offset > embeddedLength || length > embeddedLength - offset) {
      throw new RangeError(`${label} bufferView exceeds the embedded BIN`);
    }
    return { view, offset, length };
  }

  function checkFallback(accessor: GLTFDocument, label: string) {
    const { elementBytes, count } = accessorLayout(accessor, label);
    if (accessor.bufferView !== undefined) {
      const { view, length } = embeddedView(accessor.bufferView, `${label} Draco fallback`);
      const stride = integer(view.byteStride ?? elementBytes, `${label} fallback byteStride`, elementBytes);
      const offset = integer(accessor.byteOffset ?? 0, `${label} fallback byteOffset`);
      if (offset + (count - 1) * stride + elementBytes > length) {
        throw new RangeError(`${label} Draco fallback exceeds its bufferView`);
      }
      return;
    }
    if (accessor.sparse !== undefined) {
      const sparse = object(accessor.sparse, `${label} fallback sparse accessor`);
      for (const key of ['indices', 'values']) {
        const entry = object(sparse[key], `${label} fallback sparse ${key}`);
        embeddedView(entry.bufferView, `${label} fallback sparse ${key}`);
      }
      return;
    }
    throw new Error(`${label} has no ordinary Draco fallback data`);
  }

  function addAccessor(accessor: GLTFDocument, count: number, elementBytes: number, stride: number, target: number) {
    const offset = align4(binaryLength);
    const length = count * stride;
    binaryLength = offset + length;
    const view = { buffer: 0, byteOffset: offset, byteLength: length, target };
    const newView = stride === elementBytes ? view : { ...view, byteStride: stride };
    const { bufferView: oldView, byteOffset: oldOffset, sparse, ...layout } = accessor;
    let accessorJsonBytes = accessorJsonSizes.get(accessor);
    if (accessorJsonBytes === undefined) {
      accessorJsonBytes = encoder.encode(JSON.stringify(layout)).length;
      accessorJsonSizes.set(accessor, accessorJsonBytes);
    }
    // Budget repeated metadata too. Several primitives can share one large accessor definition.
    addedJsonBytes += accessorJsonBytes + JSON.stringify(newView).length;
    if (!Number.isSafeInteger(binaryLength) || binaryLength + addedJsonBytes > maxBytes) {
      throw new RangeError('Decoded Draco buffers exceed the GLB byte limit');
    }
    views.push(newView);
    accessors.push({ ...layout, bufferView: views.length - 1 });
    return { offset, length, accessorId: accessors.length - 1 };
  }

  for (const { primitive, extensions, label } of primitives) {
    const entry = object(extensions[KHR_DRACO_MESH_COMPRESSION], `${label} Draco extension`);
    const mapping = object(entry.attributes, `${label} Draco attributes`);
    const attributes = object(primitive.attributes, `${label}.attributes`);
    const position = object(sourceAccessors[integer(attributes.POSITION, `${label} POSITION accessor`)], `${label} POSITION accessor`);
    const pointCount = integer(position.count, `${label} POSITION count`, 1);
    const mode = primitive.mode ?? 4;
    if (mode !== 4 && mode !== 5) throw new Error(`${label} uses an unsupported Draco primitive mode`);
    if (!Object.keys(mapping).length) throw new Error(`${label} has no Draco attributes`);

    const attributePlans: AttributePlan[] = [];
    for (const [semantic, value] of Object.entries(mapping)) {
      const attributeLabel = `${label} ${semantic}`;
      const uniqueId = integer(value, `${attributeLabel} Draco attribute ID`);
      if (uniqueId > 0x7fffffff) throw new RangeError(`${attributeLabel} Draco attribute ID is out of range`);
      const accessor = object(sourceAccessors[integer(attributes[semantic], `${attributeLabel} accessor`)], `${attributeLabel} accessor`);
      const layout = accessorLayout(accessor, attributeLabel);
      if (layout.count !== pointCount) throw new Error(`${attributeLabel} count differs from POSITION`);
      if (!decoder) {
        checkFallback(accessor, attributeLabel);
        continue;
      }
      const byteStride = align4(layout.elementBytes);
      const { offset, length, accessorId } = addAccessor(accessor, pointCount, layout.elementBytes, byteStride, 34962);
      attributes[semantic] = accessorId;
      attributePlans.push({ semantic, uniqueId, componentType: layout.componentType, components: layout.components,
        byteStride, offset, length });
    }

    let indices: IndexPlan | undefined;
    if (primitive.indices !== undefined) {
      const indexLabel = `${label} indices`;
      const accessor = object(sourceAccessors[integer(primitive.indices, indexLabel)], `${indexLabel} accessor`);
      const { count, componentType, components, elementBytes } = accessorLayout(accessor, indexLabel);
      if (components !== 1 || (componentType !== 5121 && componentType !== 5123 && componentType !== 5125) ||
          accessor.normalized === true || count < 3 || (mode === 4 && count % 3 !== 0)) {
        throw new Error(`${label} has an invalid Draco index accessor`);
      }
      if (decoder) {
        const { offset, length, accessorId } = addAccessor(accessor, count, elementBytes, elementBytes, 34963);
        primitive.indices = accessorId;
        indices = { count, componentType, offset, length };
      } else {
        checkFallback(accessor, indexLabel);
      }
    }

    if (decoder) {
      const { offset, length } = embeddedView(entry.bufferView, `${label} Draco source`);
      jobs.push({ label, source: bin.subarray(offset, offset + length), mode, pointCount, attributes: attributePlans, indices });
      delete extensions[KHR_DRACO_MESH_COMPRESSION];
      if (!Object.keys(extensions).length) delete primitive.extensions;
    }
  }

  if (!decoder) return bytes;
  for (const key of ['extensionsUsed', 'extensionsRequired']) {
    if (!Array.isArray(json[key])) continue;
    const other = json[key].filter(value => value !== KHR_DRACO_MESH_COMPRESSION);
    if (other.length) json[key] = other;
    else delete json[key];
  }
  Object.assign(json, { buffers: [{ ...buffer, byteLength: binaryLength }], bufferViews: views, accessors });

  const jsonData = encoder.encode(JSON.stringify(json));
  const jsonLength = align4(jsonData.length);
  const binLength = align4(binaryLength);
  const binOffset = 28 + jsonLength;
  const total = binOffset + binLength;
  if (total > maxBytes) throw new RangeError('Decoded Draco GLB exceeds the GLB byte limit');

  let codec: TerraDracoDecoder;
  try {
    codec = typeof decoder === 'function' ? await decoder() : decoder;
    if (typeof codec?.decodePrimitive !== 'function') throw new Error('Invalid Draco decoder');
  } catch (cause) {
    if (!required) return decodeTerraDracoGlb(bytes, undefined, maxBytes);
    throw new Error('Draco decoder is unavailable', { cause });
  }
  const result = new Uint8Array(total);
  const writer = new DataView(result.buffer);
  writer.setUint32(0, 0x46546c67, true);
  writer.setUint32(4, 2, true);
  writer.setUint32(8, total, true);
  writer.setUint32(12, jsonLength, true);
  writer.setUint32(16, 0x4e4f534a, true);
  writer.setUint32(20 + jsonLength, binLength, true);
  writer.setUint32(24 + jsonLength, 0x004e4942, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(jsonData, 20);
  result.set(bin.subarray(0, embeddedLength), binOffset);

  const destination = <T extends Destination>({ offset, length, ...layout }: T) => ({
    ...layout, bytes: result.subarray(binOffset + offset, binOffset + offset + length),
  });
  for (const job of jobs) {
    const { label, source, mode, pointCount } = job;
    const attributes = job.attributes.map(destination);
    const indices = job.indices && destination(job.indices);
    try {
      await codec.decodePrimitive({ source, mode, pointCount, attributes, indices });
      if (indices) checkIndexValues(indices, pointCount);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : String(cause);
      throw new Error(`Draco decoding failed in ${label}: ${message}`, { cause });
    }
  }
  return result;
}
