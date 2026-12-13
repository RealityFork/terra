import { AccessorError, readAccessor, type AccessorData } from '../gltf-accessor.ts';
import {
  GltfGpuMorphError,
  validateGltfGpuMorphSource,
  validateGltfGpuMorphWeights,
  type GltfGpuMorphSource,
} from './gltf-morph-gpu.ts';

const DEFAULT_MAX_DECODED_BYTES = 128 * 1024 * 1024;
const DEFAULT_MAX_PREPARED_BYTES = 128 * 1024 * 1024;

export class GltfGpuMorphAdapterError extends Error {
  constructor(message: string) { super(message); this.name = 'GltfGpuMorphAdapterError'; }
}

export interface GltfGpuMorphSelection {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  /** Optional explicit node instance; if given, it must reference meshIndex. */
  readonly nodeIndex?: number;
}

export interface GltfGpuMorphAdapterOptions {
  /** Aggregate cap for transient Float64 accessor decode arrays. Defaults to 128 MiB. */
  readonly maxDecodedBytes?: number;
  /** Cap for retained dense Float32 source arrays. Defaults to 128 MiB. */
  readonly maxPreparedBytes?: number;
}

export interface PreparedGltfGpuMorphPrimitive {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number | undefined;
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly source: GltfGpuMorphSource;
  /** Exact target-count Float32 array; use with GltfGpuMorphDeformer.updateWeights(). */
  readonly initialWeights: Float32Array;
}

type JsonRecord = Record<string, unknown>;

function record(value: unknown, label: string): JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfGpuMorphAdapterError(`${label} must be an object`);
  }
  return value as JsonRecord;
}

function arrayAt(value: unknown, label: string): readonly unknown[] {
  if (!Array.isArray(value)) throw new GltfGpuMorphAdapterError(`${label} must be an array`);
  return value;
}

function indexValue(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfGpuMorphAdapterError(`${label} must be a non-negative safe integer index`);
  }
  return value;
}

function rejectRequiredExtensions(document: JsonRecord): void {
  if (document.extensionsRequired === undefined) return;
  const required = arrayAt(document.extensionsRequired, 'extensionsRequired');
  if (required.length === 0) {
    throw new GltfGpuMorphAdapterError('extensionsRequired must contain at least one extension when present');
  }
  for (const extension of required) {
    if (typeof extension !== 'string' || extension.length === 0) {
      throw new GltfGpuMorphAdapterError('extensionsRequired entries must be non-empty strings');
    }
  }
  throw new GltfGpuMorphAdapterError(`required glTF extensions are unsupported: ${required.join(', ')}`);
}

function rejectDracoWithoutFallback(
  document: JsonRecord,
  primitive: JsonRecord,
  label: string,
): void {
  if (primitive.extensions === undefined) return;
  const extensions = record(primitive.extensions, `${label}.extensions`);
  if (!Object.prototype.hasOwnProperty.call(extensions, 'KHR_draco_mesh_compression')) return;

  const attributes = record(primitive.attributes, `${label}.attributes`);
  const accessors = arrayAt(document.accessors, 'glTF accessors');
  const fallbackAccessors = Object.entries(attributes).map(([semantic, value]) => {
    const accessorIndex = indexValue(value, `${label}.attributes.${semantic}`);
    const accessorValue = accessors[accessorIndex];
    if (accessorValue === undefined) {
      throw new GltfGpuMorphAdapterError(`${label}.attributes.${semantic} references missing accessor ${accessorIndex}`);
    }
    return { semantic, accessorIndex, accessor: record(accessorValue, `accessor ${accessorIndex}`) };
  });
  if (primitive.indices !== undefined) {
    const accessorIndex = indexValue(primitive.indices, `${label}.indices`);
    const accessorValue = accessors[accessorIndex];
    if (accessorValue === undefined) {
      throw new GltfGpuMorphAdapterError(`${label}.indices references missing accessor ${accessorIndex}`);
    }
    fallbackAccessors.push({ semantic: 'indices', accessorIndex, accessor: record(accessorValue, `accessor ${accessorIndex}`) });
  }
  for (const { semantic, accessorIndex, accessor } of fallbackAccessors) {
    if (accessor.bufferView === undefined && accessor.sparse === undefined) {
      throw new GltfGpuMorphAdapterError(
        `${label} ${semantic} accessor ${accessorIndex} has no core fallback data for KHR_draco_mesh_compression`,
      );
    }
  }
}

interface AttributeRef {
  readonly accessorIndex: number;
  readonly label: string;
}

function accessorReference(value: unknown, label: string): AttributeRef {
  return { accessorIndex: indexValue(value, label), label };
}

function accessorMetadata(document: unknown, ref: AttributeRef, vertexCount?: number): number {
  const doc = record(document, 'glTF document');
  const accessors = arrayAt(doc.accessors, 'glTF accessors');
  const accessor = accessors[ref.accessorIndex];
  if (accessor === undefined) throw new GltfGpuMorphAdapterError(`${ref.label} references missing accessor ${ref.accessorIndex}`);
  const def = record(accessor, `accessor ${ref.accessorIndex}`);
  if (def.type !== 'VEC3' || def.componentType !== 5126 || def.normalized === true) {
    throw new GltfGpuMorphAdapterError(`${ref.label} must be an unnormalized FLOAT VEC3 accessor`);
  }
  const count = indexValue(def.count, `accessor ${ref.accessorIndex} count`);
  if (vertexCount !== undefined && count !== vertexCount) {
    throw new GltfGpuMorphAdapterError(`${ref.label} count ${count} does not match base POSITION count ${vertexCount}`);
  }
  return count;
}

function validatePositionBounds(document: unknown, ref: AttributeRef): void {
  const doc = record(document, 'glTF document');
  const accessors = arrayAt(doc.accessors, 'glTF accessors');
  const def = record(accessors[ref.accessorIndex], `accessor ${ref.accessorIndex}`);
  const min = def.min;
  const max = def.max;
  if (!Array.isArray(min) || min.length !== 3 || !Array.isArray(max) || max.length !== 3) {
    throw new GltfGpuMorphAdapterError(`${ref.label} accessor requires VEC3 min and max bounds`);
  }
  for (let component = 0; component < 3; component += 1) {
    const minValue = min[component];
    const maxValue = max[component];
    if (typeof minValue !== 'number' || typeof maxValue !== 'number' ||
        !Number.isFinite(minValue) || !Number.isFinite(maxValue) ||
        !Number.isFinite(Math.fround(minValue)) || !Number.isFinite(Math.fround(maxValue)) ||
        minValue > maxValue) {
      throw new GltfGpuMorphAdapterError(`${ref.label} min/max bounds must be finite ordered FLOAT VEC3 values`);
    }
  }
}

function readFloatVec3(
  document: unknown,
  buffers: readonly Uint8Array[],
  ref: AttributeRef,
  maxDecodedBytes: number,
  vertexCount?: number,
): Float32Array {
  try {
    const data: AccessorData = readAccessor(document, buffers, ref.accessorIndex, { maxDecodedBytes });
    if (data.type !== 'VEC3' || data.componentType !== 5126 || data.normalized) {
      throw new GltfGpuMorphAdapterError(`${ref.label} must be an unnormalized FLOAT VEC3 accessor`);
    }
    if (vertexCount !== undefined && data.count !== vertexCount) {
      throw new GltfGpuMorphAdapterError(`${ref.label} count ${data.count} does not match base POSITION count ${vertexCount}`);
    }
    const result = new Float32Array(data.values.length);
    for (let i = 0; i < data.values.length; i += 1) {
      const value = data.values[i]!;
      const rounded = Math.fround(value);
      if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
        throw new GltfGpuMorphAdapterError(`${ref.label} component ${i} is not a finite Float32 value`);
      }
      result[i] = rounded;
    }
    return result;
  } catch (error) {
    if (error instanceof GltfGpuMorphAdapterError) throw error;
    if (error instanceof AccessorError) {
      throw new GltfGpuMorphAdapterError(`${ref.label}: ${error.message}`);
    }
    throw error;
  }
}

function readPositionVec3(
  document: unknown,
  buffers: readonly Uint8Array[],
  ref: AttributeRef,
  maxDecodedBytes: number,
  vertexCount: number,
): Float32Array {
  const values = readFloatVec3(document, buffers, ref, maxDecodedBytes, vertexCount);
  const doc = record(document, 'glTF document');
  const accessors = arrayAt(doc.accessors, 'glTF accessors');
  const accessor = record(accessors[ref.accessorIndex], `accessor ${ref.accessorIndex}`);
  const min = accessor.min as number[];
  const max = accessor.max as number[];
  const actualMin = [Infinity, Infinity, Infinity];
  const actualMax = [-Infinity, -Infinity, -Infinity];
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    for (let component = 0; component < 3; component += 1) {
      const value = values[vertex * 3 + component]!;
      actualMin[component] = Math.min(actualMin[component]!, value);
      actualMax[component] = Math.max(actualMax[component]!, value);
    }
  }
  for (let component = 0; component < 3; component += 1) {
    if (Math.fround(min[component]!) !== actualMin[component] || Math.fround(max[component]!) !== actualMax[component]) {
      throw new GltfGpuMorphAdapterError(`${ref.label} min/max bounds do not match accessor data`);
    }
  }
  return values;
}

function selectedWeights(value: unknown, label: string, targetCount: number): Float32Array {
  if (value === undefined) return new Float32Array(targetCount);
  if (!Array.isArray(value)) throw new GltfGpuMorphAdapterError(`${label} must be an array`);
  if (value.length !== targetCount) {
    throw new GltfGpuMorphAdapterError(`${label} length ${value.length} must match target count ${targetCount}`);
  }
  try {
    return validateGltfGpuMorphWeights(value as number[], targetCount).slice(0, targetCount);
  } catch (error) {
    if (error instanceof GltfGpuMorphError) {
      throw new GltfGpuMorphAdapterError(`${label}: ${error.message}`);
    }
    throw error;
  }
}

/**
 * Read one explicitly selected glTF primitive's POSITION/NORMAL and morph
 * target deltas into the input contract accepted by createGltfGpuMorphDeformer.
 * Node weights override mesh weights; absent weights default to zero.
 *
 * Only target POSITION and NORMAL are supported. TANGENT or any other target
 * semantic fails explicitly. Base NORMAL is required because this prototype
 * always computes both output attributes. This adapter does not import animation
 * clips/weight channels, topology, material, skin, or viewer integration.
 * Required extensions are rejected. Optional Draco compression is ignored only
 * when core attributes and indices have explicit bufferView or sparse fallbacks;
 * implicit zero-initialized accessors are rejected.
 */
export function prepareGltfGpuMorphPrimitive(
  document: unknown,
  buffers: readonly Uint8Array[],
  selection: GltfGpuMorphSelection,
  options: GltfGpuMorphAdapterOptions = {},
): PreparedGltfGpuMorphPrimitive {
  if (!Array.isArray(buffers) || buffers.some((buffer) => !(buffer instanceof Uint8Array))) {
    throw new GltfGpuMorphAdapterError('buffers must contain resolved Uint8Array data');
  }
  if (options === null || typeof options !== 'object') throw new GltfGpuMorphAdapterError('options must be an object');
  const maxDecodedBytes = options.maxDecodedBytes ?? DEFAULT_MAX_DECODED_BYTES;
  const maxPreparedBytes = options.maxPreparedBytes ?? DEFAULT_MAX_PREPARED_BYTES;
  for (const [label, value] of [['maxDecodedBytes', maxDecodedBytes], ['maxPreparedBytes', maxPreparedBytes]] as const) {
    if (!Number.isSafeInteger(value) || value < 1) throw new GltfGpuMorphAdapterError(`${label} must be a positive safe integer`);
  }

  const meshIndex = indexValue(selection?.meshIndex, 'meshIndex');
  const primitiveIndex = indexValue(selection?.primitiveIndex, 'primitiveIndex');
  const nodeIndex = selection?.nodeIndex === undefined ? undefined : indexValue(selection.nodeIndex, 'nodeIndex');
  const doc = record(document, 'glTF document');
  rejectRequiredExtensions(doc);
  const meshes = arrayAt(doc.meshes, 'glTF meshes');
  const meshValue = meshes[meshIndex];
  if (meshValue === undefined) throw new GltfGpuMorphAdapterError(`meshIndex ${meshIndex} is out of range`);
  const mesh = record(meshValue, `mesh ${meshIndex}`);
  const primitives = arrayAt(mesh.primitives, `mesh ${meshIndex} primitives`);
  const primitiveValue = primitives[primitiveIndex];
  if (primitiveValue === undefined) throw new GltfGpuMorphAdapterError(`primitiveIndex ${primitiveIndex} is out of range for mesh ${meshIndex}`);
  const primitive = record(primitiveValue, `mesh ${meshIndex} primitive ${primitiveIndex}`);
  const primitiveLabel = `mesh ${meshIndex} primitive ${primitiveIndex}`;
  rejectDracoWithoutFallback(doc, primitive, primitiveLabel);
  const attributes = record(primitive.attributes, 'primitive attributes');
  const positionRef = accessorReference(attributes.POSITION, 'base POSITION');
  const normalRef = accessorReference(attributes.NORMAL, 'base NORMAL');
  const vertexCount = accessorMetadata(document, positionRef);
  if (vertexCount < 1) throw new GltfGpuMorphAdapterError('base POSITION accessor must contain at least one vertex');
  validatePositionBounds(document, positionRef);
  accessorMetadata(document, normalRef, vertexCount);

  const targetValues = primitive.targets === undefined
    ? []
    : arrayAt(primitive.targets, 'primitive targets');
  const targetRefs: Array<{ position?: AttributeRef; normal?: AttributeRef }> = [];
  for (let targetIndex = 0; targetIndex < targetValues.length; targetIndex += 1) {
    const target = record(targetValues[targetIndex], `morph target ${targetIndex}`);
    for (const semantic of Object.keys(target)) {
      if (semantic !== 'POSITION' && semantic !== 'NORMAL') {
        throw new GltfGpuMorphAdapterError(`morph target ${targetIndex} semantic ${semantic} is unsupported (only POSITION and NORMAL are supported)`);
      }
    }
    const position = target.POSITION === undefined ? undefined : accessorReference(target.POSITION, `target ${targetIndex} POSITION`);
    const normal = target.NORMAL === undefined ? undefined : accessorReference(target.NORMAL, `target ${targetIndex} NORMAL`);
    if (position !== undefined) {
      accessorMetadata(document, position, vertexCount);
      validatePositionBounds(document, position);
    }
    if (normal !== undefined) accessorMetadata(document, normal, vertexCount);
    targetRefs.push({ position, normal });
  }

  let decodedBytes = 0;
  let preparedBytes = 0;
  const refs = [positionRef, normalRef, ...targetRefs.flatMap((target) => [target.position, target.normal].filter((ref): ref is AttributeRef => ref !== undefined))];
  for (const ref of refs) {
    const components = accessorMetadata(document, ref, vertexCount) * 3;
    const decoded = components * Float64Array.BYTES_PER_ELEMENT;
    const prepared = components * Float32Array.BYTES_PER_ELEMENT;
    decodedBytes += decoded;
    preparedBytes += prepared;
    if (!Number.isSafeInteger(decodedBytes) || decodedBytes > maxDecodedBytes) {
      throw new GltfGpuMorphAdapterError(`accessor decoding exceeds maxDecodedBytes (${maxDecodedBytes})`);
    }
    if (!Number.isSafeInteger(preparedBytes) || preparedBytes > maxPreparedBytes) {
      throw new GltfGpuMorphAdapterError(`prepared morph arrays exceed maxPreparedBytes (${maxPreparedBytes})`);
    }
  }

  const positions = readPositionVec3(document, buffers, positionRef, maxDecodedBytes, vertexCount);
  const normals = readFloatVec3(document, buffers, normalRef, maxDecodedBytes, vertexCount);
  const targets = targetRefs.map((target, targetIndex) => ({
    ...(target.position === undefined ? {} : {
      positionDeltas: readPositionVec3(document, buffers, target.position, maxDecodedBytes, vertexCount),
    }),
    ...(target.normal === undefined ? {} : {
      normalDeltas: readFloatVec3(document, buffers, target.normal, maxDecodedBytes, vertexCount),
    }),
  }));
  const source: GltfGpuMorphSource = { positions, normals, targets };
  try {
    validateGltfGpuMorphSource(source);
  } catch (error) {
    if (error instanceof GltfGpuMorphError) throw new GltfGpuMorphAdapterError(error.message);
    throw error;
  }

  let initialWeights = selectedWeights(mesh.weights, `mesh ${meshIndex} weights`, targetRefs.length);
  if (nodeIndex !== undefined) {
    const nodes = arrayAt(doc.nodes, 'glTF nodes');
    const nodeValue = nodes[nodeIndex];
    if (nodeValue === undefined) throw new GltfGpuMorphAdapterError(`nodeIndex ${nodeIndex} is out of range`);
    const node = record(nodeValue, `node ${nodeIndex}`);
    const nodeMesh = indexValue(node.mesh, `node ${nodeIndex} mesh`);
    if (nodeMesh !== meshIndex) {
      throw new GltfGpuMorphAdapterError(`node ${nodeIndex} references mesh ${nodeMesh}, not selected mesh ${meshIndex}`);
    }
    if (node.weights !== undefined) {
      initialWeights = selectedWeights(node.weights, `node ${nodeIndex} weights`, targetRefs.length);
    }
  }
  return { meshIndex, primitiveIndex, nodeIndex, vertexCount, targetCount: targetRefs.length, source, initialWeights };
}
