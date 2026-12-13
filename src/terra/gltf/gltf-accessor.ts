/**
 * glTF 2.0 accessor decoding for already-resolved binary buffers.
 *
 * This module intentionally handles only embedded/resolved Uint8Array buffers.
 * It does not fetch URIs, decompress extensions, or interpret accessor min/max.
 */
/** Fixed per-accessor cap on the decoded Float64Array allocation. */
export const MAX_ACCESSOR_DECODED_BYTES = 64 * 1024 * 1024;

export type GLTFComponentType = 5120 | 5121 | 5122 | 5123 | 5125 | 5126;
export type GLTFAccessorType = 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT2' | 'MAT3' | 'MAT4';

export interface AccessorReadOptions {
  /** Maximum bytes for this accessor's decoded Float64Array. Defaults to 64 MiB. */
  maxDecodedBytes?: number;
}

export interface AccessorData {
  /** Values are flattened in glTF element order; every integer component is exact. */
  values: Float64Array;
  count: number;
  /** Number of scalar components per element (for example, 16 for MAT4). */
  componentsPerElement: number;
  type: GLTFAccessorType;
  componentType: GLTFComponentType;
  normalized: boolean;
}

export class AccessorError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AccessorError';
  }
}

interface BufferViewDef {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
  target?: number;
}

interface AccessorDef {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  normalized?: boolean;
  count: number;
  type: string;
  sparse?: {
    count: number;
    indices: { bufferView: number; byteOffset?: number; componentType: number };
    values: { bufferView: number; byteOffset?: number };
  };
}

interface DocumentDef {
  buffers?: Array<{ byteLength: number }>;
  bufferViews?: BufferViewDef[];
  accessors?: AccessorDef[];
}

const COMPONENT_BYTES: Record<number, number> = {
  5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4,
};
const COMPONENTS: Record<string, { columns: number; rows: number }> = {
  SCALAR: { columns: 1, rows: 1 },
  VEC2: { columns: 1, rows: 2 },
  VEC3: { columns: 1, rows: 3 },
  VEC4: { columns: 1, rows: 4 },
  MAT2: { columns: 2, rows: 2 },
  MAT3: { columns: 3, rows: 3 },
  MAT4: { columns: 4, rows: 4 },
};

function record(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new AccessorError(`${label} must be an object`);
  }
  return value as Record<string, unknown>;
}

function nonNegativeInteger(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new AccessorError(`${label} must be a non-negative safe integer`);
  }
  return value;
}

function shape(type: string): { columns: number; rows: number } {
  const result = COMPONENTS[type];
  if (!result) throw new AccessorError(`Unsupported accessor type "${type}"`);
  return result;
}

function elementLayout(type: string, componentBytes: number): {
  columns: number; rows: number; columnStride: number; elementBytes: number;
} {
  const { columns, rows } = shape(type);
  // glTF matrix columns are individually aligned to four bytes for 1- and 2-byte components.
  const rawColumnBytes = rows * componentBytes;
  const columnStride = columns > 1 ? Math.ceil(rawColumnBytes / 4) * 4 : rawColumnBytes;
  return { columns, rows, columnStride, elementBytes: columns * columnStride };
}

function componentValue(view: DataView, offset: number, componentType: number): number {
  switch (componentType) {
    case 5120: return view.getInt8(offset);
    case 5121: return view.getUint8(offset);
    case 5122: return view.getInt16(offset, true);
    case 5123: return view.getUint16(offset, true);
    case 5125: return view.getUint32(offset, true);
    case 5126: return view.getFloat32(offset, true);
    default: throw new AccessorError(`Unsupported componentType ${componentType}`);
  }
}

function normalizedValue(value: number, componentType: number): number {
  switch (componentType) {
    case 5120: return Math.max(value / 127, -1);
    case 5121: return value / 255;
    case 5122: return Math.max(value / 32767, -1);
    case 5123: return value / 65535;
    default: return value;
  }
}

function getView(
  document: DocumentDef,
  buffers: readonly Uint8Array[],
  viewIndex: number,
  label: string,
): { bytes: Uint8Array; offset: number; length: number; stride?: number; target?: number } {
  const viewDef = document.bufferViews?.[viewIndex];
  if (!viewDef) throw new AccessorError(`${label} references missing bufferView ${viewIndex}`);
  const bufferIndex = nonNegativeInteger(viewDef.buffer, `${label} bufferView.buffer`);
  const bytes = buffers[bufferIndex];
  if (!(bytes instanceof Uint8Array)) throw new AccessorError(`${label} references missing binary buffer ${bufferIndex}`);
  const bufferOffset = nonNegativeInteger(viewDef.byteOffset ?? 0, `${label} bufferView.byteOffset`);
  const length = nonNegativeInteger(viewDef.byteLength, `${label} bufferView.byteLength`);
  const declaredBuffer = document.buffers?.[bufferIndex];
  if (!declaredBuffer) throw new AccessorError(`${label} references missing buffers[${bufferIndex}] definition`);
  const declaredLength = nonNegativeInteger(declaredBuffer.byteLength, `${label} buffers[${bufferIndex}].byteLength`);
  if (declaredLength > bytes.byteLength) {
    throw new AccessorError(`${label} binary buffer ${bufferIndex} is shorter than declared byteLength`);
  }
  if (bufferOffset + length > declaredLength || bufferOffset + length > bytes.byteLength) {
    throw new AccessorError(`${label} bufferView exceeds its binary buffer bounds`);
  }
  return {
    bytes,
    offset: bufferOffset,
    length,
    ...(viewDef.byteStride === undefined ? {} : { stride: viewDef.byteStride }),
    ...(viewDef.target === undefined ? {} : { target: viewDef.target }),
  };
}

function checkRange(offset: number, size: number, end: number, label: string): void {
  if (offset < 0 || size < 0 || offset + size > end) {
    throw new AccessorError(`${label} data exceeds bufferView bounds`);
  }
}

function allocateValues(count: number, componentsPerElement: number, accessorIndex: number, maxDecodedBytes: number): Float64Array {
  if (count > Math.floor(Number.MAX_SAFE_INTEGER / componentsPerElement)) {
    throw new AccessorError(`accessor ${accessorIndex} decoded element count exceeds safe integer range`);
  }
  const valueCount = count * componentsPerElement;
  const maxValues = Math.floor(maxDecodedBytes / Float64Array.BYTES_PER_ELEMENT);
  if (valueCount > maxValues) {
    throw new AccessorError(
      `accessor ${accessorIndex} decoded data exceeds the maximum decoded size (${maxDecodedBytes} bytes)`,
    );
  }
  const byteLength = valueCount * Float64Array.BYTES_PER_ELEMENT;
  try {
    return new Float64Array(valueCount);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new AccessorError(`accessor ${accessorIndex} could not allocate ${byteLength} decoded bytes: ${detail}`);
  }
}

/**
 * Decode one glTF 2.0 accessor from resolved binary buffers.
 * The return array is flattened by element then component. Matrix column padding
 * is skipped. Sparse overrides are applied after the base accessor is decoded.
 * By default, decoded output is capped at 64 MiB; callers may raise that cap per
 * call with `options.maxDecodedBytes`.
 */
export function readAccessor(
  gltf: unknown,
  buffers: readonly Uint8Array[],
  accessorIndex: number,
  options: AccessorReadOptions = {},
): AccessorData {
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new AccessorError('accessor read options must be an object');
  }
  const maxDecodedBytes = options.maxDecodedBytes === undefined
    ? MAX_ACCESSOR_DECODED_BYTES
    : nonNegativeInteger(options.maxDecodedBytes, 'accessor read options.maxDecodedBytes');
  if (maxDecodedBytes < 1) {
    throw new AccessorError('accessor read options.maxDecodedBytes must be greater than zero');
  }
  const doc = record(gltf, 'glTF document') as DocumentDef;
  const index = nonNegativeInteger(accessorIndex, 'accessor index');
  const accessor = doc.accessors?.[index];
  if (!accessor) throw new AccessorError(`Missing accessor ${index}`);

  const componentType = nonNegativeInteger(accessor.componentType, `accessor ${index} componentType`);
  const componentBytes = COMPONENT_BYTES[componentType];
  if (!componentBytes) throw new AccessorError(`Unsupported componentType ${componentType}`);
  const type = accessor.type;
  if (typeof type !== 'string') throw new AccessorError(`accessor ${index} type must be a string`);
  const { columns, rows, columnStride, elementBytes } = elementLayout(type, componentBytes);
  const componentsPerElement = columns * rows;
  const lastElementBytes = (columns - 1) * columnStride + rows * componentBytes;
  const count = nonNegativeInteger(accessor.count, `accessor ${index} count`);
  if (count < 1) throw new AccessorError(`accessor ${index} count must be at least 1`);
  const accessorOffset = nonNegativeInteger(accessor.byteOffset ?? 0, `accessor ${index} byteOffset`);
  const normalized = accessor.normalized === true;
  if (accessor.normalized !== undefined && typeof accessor.normalized !== 'boolean') {
    throw new AccessorError(`accessor ${index} normalized must be a boolean`);
  }
  if (normalized && componentType !== 5120 && componentType !== 5121 && componentType !== 5122 && componentType !== 5123) {
    throw new AccessorError('normalized accessors must use BYTE, UNSIGNED_BYTE, SHORT, or UNSIGNED_SHORT components');
  }

  const values = allocateValues(count, componentsPerElement, index, maxDecodedBytes);
  if (accessor.bufferView !== undefined) {
    const viewIndex = nonNegativeInteger(accessor.bufferView, `accessor ${index} bufferView`);
    const source = getView(doc, buffers, viewIndex, `accessor ${index}`);
    const stride = source.stride ?? elementBytes;
    if (source.stride !== undefined) {
      if (!Number.isInteger(stride) || stride < 4 || stride > 252 || stride % 4 !== 0) {
        throw new AccessorError(`accessor ${index} byteStride must be a multiple of 4 from 4 through 252`);
      }
      if (stride < elementBytes) throw new AccessorError(`accessor ${index} byteStride is smaller than its element size`);
    }
    if (accessorOffset % componentBytes !== 0 || source.offset % componentBytes !== 0) {
      throw new AccessorError(`accessor ${index} byte offsets are not aligned to component size`);
    }
    if (columns > 1 && componentBytes < 4 && (source.offset + accessorOffset) % 4 !== 0) {
      throw new AccessorError(`accessor ${index} matrix data is not aligned to four-byte column boundaries`);
    }
    const dataView = new DataView(source.bytes.buffer, source.bytes.byteOffset + source.offset, source.length);
    for (let element = 0; element < count; element += 1) {
      const base = accessorOffset + element * stride;
      const mayOmitLastPadding = element === count - 1 && source.length === base + lastElementBytes;
      const requiredBytes = mayOmitLastPadding ? lastElementBytes : elementBytes;
      checkRange(base, requiredBytes, source.length, `accessor ${index}`);
      for (let column = 0; column < columns; column += 1) {
        for (let row = 0; row < rows; row += 1) {
          const raw = componentValue(dataView, base + column * columnStride + row * componentBytes, componentType);
          const out = element * componentsPerElement + column * rows + row;
          values[out] = normalized ? normalizedValue(raw, componentType) : raw;
        }
      }
    }
  } else if (accessor.byteOffset !== undefined) {
    throw new AccessorError(`accessor ${index} byteOffset must not be set when bufferView is absent`);
  }

  if (accessor.sparse !== undefined) {
    const sparse = record(accessor.sparse, `accessor ${index} sparse`) as unknown as NonNullable<AccessorDef['sparse']>;
    const sparseCount = nonNegativeInteger(sparse.count, `accessor ${index} sparse.count`);
    if (sparseCount < 1) throw new AccessorError(`accessor ${index} sparse.count must be at least 1`);
    if (sparseCount > count) throw new AccessorError(`accessor ${index} sparse.count exceeds accessor.count`);
    const indexType = sparse.indices?.componentType;
    if (indexType !== 5121 && indexType !== 5123 && indexType !== 5125) {
      throw new AccessorError(`accessor ${index} sparse indices componentType must be UNSIGNED_BYTE, UNSIGNED_SHORT, or UNSIGNED_INT`);
    }
    const indexBytes = COMPONENT_BYTES[indexType];
    const sparseIndicesOffset = nonNegativeInteger(sparse.indices.byteOffset ?? 0, `accessor ${index} sparse.indices.byteOffset`);
    const indicesView = getView(doc, buffers, sparse.indices.bufferView, `accessor ${index} sparse.indices`);
    if (indicesView.stride !== undefined || indicesView.target !== undefined) {
      throw new AccessorError(`accessor ${index} sparse indices bufferView must not define target or byteStride`);
    }
    if ((indicesView.offset + sparseIndicesOffset) % indexBytes !== 0 || indicesView.offset % indexBytes !== 0) {
      throw new AccessorError(`accessor ${index} sparse indices are not aligned to component size`);
    }
    const indicesData = new DataView(indicesView.bytes.buffer, indicesView.bytes.byteOffset + indicesView.offset, indicesView.length);
    // Validate sparse indices in place, without building a JS number[] whose
    // memory could greatly exceed the bounded decoded accessor allocation.
    let previousSparseIndex = -1;
    for (let i = 0; i < sparseCount; i += 1) {
      const at = sparseIndicesOffset + i * indexBytes;
      checkRange(at, indexBytes, indicesView.length, `accessor ${index} sparse indices`);
      const sparseIndex = componentValue(indicesData, at, indexType);
      if (sparseIndex >= count) throw new AccessorError(`accessor ${index} sparse index ${sparseIndex} is out of range`);
      if (i > 0 && sparseIndex <= previousSparseIndex) {
        throw new AccessorError(`accessor ${index} sparse indices must be strictly increasing`);
      }
      previousSparseIndex = sparseIndex;
    }

    const sparseValuesOffset = nonNegativeInteger(sparse.values.byteOffset ?? 0, `accessor ${index} sparse.values.byteOffset`);
    const sparseValuesView = getView(doc, buffers, sparse.values.bufferView, `accessor ${index} sparse.values`);
    if (sparseValuesView.stride !== undefined || sparseValuesView.target !== undefined) {
      throw new AccessorError(`accessor ${index} sparse values bufferView must not define target or byteStride`);
    }
    if ((sparseValuesView.offset + sparseValuesOffset) % componentBytes !== 0 || sparseValuesView.offset % componentBytes !== 0) {
      throw new AccessorError(`accessor ${index} sparse values are not aligned to component size`);
    }
    if (columns > 1 && componentBytes < 4 && (sparseValuesView.offset + sparseValuesOffset) % 4 !== 0) {
      throw new AccessorError(`accessor ${index} sparse matrix values are not aligned to four-byte column boundaries`);
    }
    const sparseValuesData = new DataView(
      sparseValuesView.bytes.buffer,
      sparseValuesView.bytes.byteOffset + sparseValuesView.offset,
      sparseValuesView.length,
    );
    for (let i = 0; i < sparseCount; i += 1) {
      const elementBase = sparseValuesOffset + i * elementBytes;
      const mayOmitLastPadding = i === sparseCount - 1 && sparseValuesView.length === elementBase + lastElementBytes;
      const requiredBytes = mayOmitLastPadding ? lastElementBytes : elementBytes;
      checkRange(elementBase, requiredBytes, sparseValuesView.length, `accessor ${index} sparse values`);
      const sparseIndexOffset = sparseIndicesOffset + i * indexBytes;
      const sparseIndex = componentValue(indicesData, sparseIndexOffset, indexType);
      const destination = sparseIndex * componentsPerElement;
      for (let column = 0; column < columns; column += 1) {
        for (let row = 0; row < rows; row += 1) {
          const raw = componentValue(sparseValuesData, elementBase + column * columnStride + row * componentBytes, componentType);
          values[destination + column * rows + row] = normalized ? normalizedValue(raw, componentType) : raw;
        }
      }
    }
  }

  return { values, count, componentsPerElement, type: type as GLTFAccessorType, componentType: componentType as GLTFComponentType, normalized };
}
