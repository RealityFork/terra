import { AccessorError, readAccessor, type AccessorData } from '../gltf-accessor.ts';
import { parseGLB } from '../glb.ts';
import { estimateGltfGpuMorphInstanceBufferBytes } from './gltf-morph-instance.ts';
import type { GltfGpuMorphSource, GltfGpuMorphTarget } from './gltf-morph-gpu.ts';
import { estimateGltfMorphTangentGpuBufferBytes, type GltfMorphTangentSource } from './gltf-morph-tangent.ts';

const DEFAULT_MAX_DECODED_BYTES = 128 * 1024 * 1024;
const DEFAULT_MAX_PREPARED_BYTES = 128 * 1024 * 1024;
const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;
const GATE_BYTES = 44;
const sharedBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;
const typedArrayPrototype = Object.getPrototypeOf(Uint8Array.prototype) as object;
const typedArrayBuffer = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')?.get;
const typedArrayLength = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'length')?.get;
const typedArrayTag = Object.getOwnPropertyDescriptor(typedArrayPrototype, Symbol.toStringTag)?.get;

export class GltfGpuMorphPntAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuMorphPntAdapterError';
  }
}

export interface GltfGpuMorphPntSelection {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex?: number;
}

export interface GltfGpuMorphPntAdapterOptions {
  readonly maxDecodedBytes?: number;
  readonly maxPreparedBytes?: number;
  /** Preflight fixed P/N/T instance buffers plus the combined gate. */
  readonly maxGpuBufferBytes?: number;
  readonly maxVertices?: number;
  readonly maxTargets?: number;
}

export interface GltfGpuMorphPntAccessorIndices {
  readonly position: number;
  readonly normal: number;
  readonly tangent: number;
  readonly indices: number;
  readonly targets: readonly {
    readonly position?: number;
    readonly normal?: number;
    readonly tangent?: number;
  }[];
}

export interface PreparedGltfGpuMorphPntPrimitive {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number | undefined;
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly source: GltfGpuMorphSource;
  readonly tangentSource: GltfMorphTangentSource;
  /** Initial node weights override mesh weights; defaults to zero and preserves glTF target order. */
  readonly initialWeights: Float32Array;
  readonly indices: Uint16Array | Uint32Array;
  readonly indexFormat: GPUIndexFormat;
  readonly indexCount: number;
  readonly accessorIndices: GltfGpuMorphPntAccessorIndices;
  readonly preparedBytes: number;
  readonly fixedGpuBufferBytes: number;
}

type RecordValue = Record<string, unknown>;

function record(value: unknown, label: string): RecordValue {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfGpuMorphPntAdapterError(label + ' must be an object');
  }
  return value as RecordValue;
}

function array(value: unknown, label: string): readonly unknown[] {
  if (!Array.isArray(value)) throw new GltfGpuMorphPntAdapterError(label + ' must be an array');
  return value;
}

function index(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfGpuMorphPntAdapterError(label + ' must be a non-negative safe integer');
  }
  return value;
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) {
    throw new GltfGpuMorphPntAdapterError(label + ' must be a positive safe integer');
  }
  return result;
}

function isShared(buffer: ArrayBufferLike): boolean {
  if (!sharedBufferByteLength) return false;
  try {
    sharedBufferByteLength.call(buffer);
    return true;
  } catch {
    return false;
  }
}

function assertOwnedByteView(value: unknown, label: string): asserts value is Uint8Array {
  if (!ArrayBuffer.isView(value) || !typedArrayBuffer || !typedArrayLength || !typedArrayTag) {
    throw new GltfGpuMorphPntAdapterError(label + ' must be a Uint8Array view');
  }
  let buffer: ArrayBufferLike;
  let tag: string | undefined;
  try {
    buffer = typedArrayBuffer.call(value) as ArrayBufferLike;
    typedArrayLength.call(value);
    tag = typedArrayTag.call(value) as string | undefined;
  } catch {
    throw new GltfGpuMorphPntAdapterError(label + ' must be an attached Uint8Array view');
  }
  if (tag !== 'Uint8Array' || isShared(buffer)) {
    throw new GltfGpuMorphPntAdapterError(label + ' must use owned Uint8Array data, not SharedArrayBuffer');
  }
}

function ensureExtensionsSupported(document: RecordValue): void {
  const required = document.extensionsRequired;
  if (required !== undefined) {
    const list = array(required, 'extensionsRequired');
    if (list.length > 0) throw new GltfGpuMorphPntAdapterError('required glTF extensions are unsupported: ' + list.join(', '));
  }
}

function accessorDef(document: RecordValue, accessorIndex: number, label: string): RecordValue {
  const accessors = array(document.accessors, 'glTF accessors');
  const value = accessors[accessorIndex];
  if (value === undefined) throw new GltfGpuMorphPntAdapterError(label + ' references missing accessor ' + accessorIndex);
  return record(value, 'accessor ' + accessorIndex);
}

function getAccessorShape(
  document: RecordValue,
  accessorIndex: number,
  type: 'VEC3' | 'VEC4' | 'SCALAR',
  label: string,
  expectedCount?: number,
): { readonly count: number; readonly componentType: number } {
  const def = accessorDef(document, accessorIndex, label);
  if (def.type !== type || def.normalized === true ||
      (type === 'SCALAR' ? ![5121, 5123, 5125].includes(def.componentType as number) : def.componentType !== 5126)) {
    throw new GltfGpuMorphPntAdapterError(label + ' must be an unnormalized ' + (type === 'SCALAR' ? 'unsigned integer ' : 'FLOAT ') + type + ' accessor');
  }
  const count = index(def.count, 'accessor ' + accessorIndex + ' count');
  if (count < 1 && type !== 'SCALAR') throw new GltfGpuMorphPntAdapterError(label + ' must contain at least one element');
  if (expectedCount !== undefined && count !== expectedCount) {
    throw new GltfGpuMorphPntAdapterError(label + ' count ' + count + ' does not match vertex count ' + expectedCount);
  }
  return { count, componentType: def.componentType as number };
}

function readAccessorData(
  document: unknown,
  buffers: readonly Uint8Array[],
  accessorIndex: number,
  maxDecodedBytes: number,
  label: string,
): AccessorData {
  try {
    return readAccessor(document, buffers, accessorIndex, { maxDecodedBytes });
  } catch (error) {
    if (error instanceof AccessorError) throw new GltfGpuMorphPntAdapterError(label + ': ' + error.message);
    throw error;
  }
}

function readFloatAccessor(
  document: unknown,
  buffers: readonly Uint8Array[],
  accessorIndex: number,
  type: 'VEC3' | 'VEC4',
  vertexCount: number,
  maxDecodedBytes: number,
  label: string,
): Float32Array {
  const data = readAccessorData(document, buffers, accessorIndex, maxDecodedBytes, label);
  if (data.type !== type || data.componentType !== 5126 || data.normalized || data.count !== vertexCount) {
    throw new GltfGpuMorphPntAdapterError(label + ' must be an unnormalized FLOAT ' + type + ' with ' + vertexCount + ' elements');
  }
  const result = new Float32Array(data.values.length);
  for (let component = 0; component < result.length; component += 1) {
    const value = data.values[component]!;
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new GltfGpuMorphPntAdapterError(label + ' component ' + component + ' is not a finite Float32 value');
    }
    result[component] = rounded;
  }
  return result;
}

function readIndices(
  document: unknown,
  buffers: readonly Uint8Array[],
  accessorIndex: number,
  vertexCount: number,
  maxDecodedBytes: number,
): { readonly values: Uint16Array | Uint32Array; readonly format: GPUIndexFormat } {
  const metadata = getAccessorShape(document as RecordValue, accessorIndex, 'SCALAR', 'primitive indices');
  const data = readAccessorData(document, buffers, accessorIndex, maxDecodedBytes, 'primitive indices');
  if (data.type !== 'SCALAR' || data.normalized || data.count !== metadata.count ||
      (data.componentType !== 5121 && data.componentType !== 5123 && data.componentType !== 5125)) {
    throw new GltfGpuMorphPntAdapterError('primitive indices must be unnormalized UNSIGNED_BYTE/SHORT/INT SCALAR');
  }
  const use32Bit = data.componentType === 5125;
  const values = use32Bit ? new Uint32Array(data.values.length) : new Uint16Array(data.values.length);
  if (values.length === 0 || values.length % 3 !== 0) {
    throw new GltfGpuMorphPntAdapterError('TRIANGLES index count must be positive and divisible by 3');
  }
  for (let at = 0; at < values.length; at += 1) {
    const value = data.values[at]!;
    if (!Number.isSafeInteger(value) || value < 0 || value >= vertexCount) {
      throw new GltfGpuMorphPntAdapterError('index ' + at + ' is outside the selected primitive vertex range');
    }
    values[at] = value;
  }
  return { values, format: use32Bit ? 'uint32' : 'uint16' };
}

function initialWeights(value: unknown, label: string, targetCount: number): Float32Array {
  if (value === undefined) return new Float32Array(targetCount);
  if (!Array.isArray(value) || value.length !== targetCount) {
    throw new GltfGpuMorphPntAdapterError(label + ' must be an array with one value per morph target');
  }
  const weights = new Float32Array(targetCount);
  for (let target = 0; target < targetCount; target += 1) {
    const valueAtTarget = value[target];
    const rounded = Math.fround(valueAtTarget as number);
    if (typeof valueAtTarget !== 'number' || !Number.isFinite(valueAtTarget) || !Number.isFinite(rounded)) {
      throw new GltfGpuMorphPntAdapterError(label + '[' + target + '] is not a finite Float32 value');
    }
    weights[target] = rounded;
  }
  return weights;
}

/**
 * Decode a GLB and prepare one selected primitive for the standalone P/N/T
 * instance. Base TANGENT is FLOAT VEC4; target TANGENT is FLOAT VEC3. Targets
 * stay in original order and node weights override mesh weights.
 */
export function prepareGltfGpuMorphPntGlb(
  input: ArrayBuffer | Uint8Array,
  selection: GltfGpuMorphPntSelection,
  options?: GltfGpuMorphPntAdapterOptions,
): PreparedGltfGpuMorphPntPrimitive {
  if (ArrayBuffer.isView(input)) assertOwnedByteView(input, 'GLB input');
  else if (isShared(input as ArrayBufferLike)) throw new GltfGpuMorphPntAdapterError('GLB input cannot use SharedArrayBuffer');
  let parsed;
  try {
    parsed = parseGLB(input);
  } catch (error) {
    throw new GltfGpuMorphPntAdapterError(error instanceof Error ? error.message : String(error));
  }
  if (parsed.bin === undefined) throw new GltfGpuMorphPntAdapterError('GLB is missing its BIN chunk');
  return prepareGltfGpuMorphPntPrimitive(parsed.json, [parsed.bin], selection, options);
}

/** Prepare an already parsed glTF document and its resolved core buffer bytes. */
export function prepareGltfGpuMorphPntPrimitive(
  inputDocument: unknown,
  buffers: readonly Uint8Array[],
  selection: GltfGpuMorphPntSelection,
  options: GltfGpuMorphPntAdapterOptions = {},
): PreparedGltfGpuMorphPntPrimitive {
  if (!Array.isArray(buffers)) throw new GltfGpuMorphPntAdapterError('buffers must be an array');
  for (let bufferIndex = 0; bufferIndex < buffers.length; bufferIndex += 1) {
    assertOwnedByteView(buffers[bufferIndex], 'buffers[' + bufferIndex + ']');
  }
  if (!selection || typeof selection !== 'object') throw new GltfGpuMorphPntAdapterError('selection must be an object');
  if (!options || typeof options !== 'object') throw new GltfGpuMorphPntAdapterError('options must be an object');
  const maxDecodedBytes = positiveLimit(options.maxDecodedBytes, DEFAULT_MAX_DECODED_BYTES, 'maxDecodedBytes');
  const maxPreparedBytes = positiveLimit(options.maxPreparedBytes, DEFAULT_MAX_PREPARED_BYTES, 'maxPreparedBytes');
  const maxGpuBufferBytes = positiveLimit(options.maxGpuBufferBytes, DEFAULT_MAX_GPU_BYTES, 'maxGpuBufferBytes');
  const maxVertices = positiveLimit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxTargets = positiveLimit(options.maxTargets, DEFAULT_MAX_TARGETS, 'maxTargets');
  const meshIndex = index(selection.meshIndex, 'meshIndex');
  const primitiveIndex = index(selection.primitiveIndex, 'primitiveIndex');
  const nodeIndex = selection.nodeIndex === undefined ? undefined : index(selection.nodeIndex, 'nodeIndex');
  const document = record(inputDocument, 'glTF document');
  ensureExtensionsSupported(document);
  if (document.asset === undefined || record(document.asset, 'asset').version !== '2.0') {
    throw new GltfGpuMorphPntAdapterError('glTF asset version must be 2.0');
  }
  const meshes = array(document.meshes, 'glTF meshes');
  const meshValue = meshes[meshIndex];
  if (meshValue === undefined) throw new GltfGpuMorphPntAdapterError('meshIndex is out of range');
  const mesh = record(meshValue, 'selected mesh');
  const primitives = array(mesh.primitives, 'selected mesh primitives');
  const primitiveValue = primitives[primitiveIndex];
  if (primitiveValue === undefined) throw new GltfGpuMorphPntAdapterError('primitiveIndex is out of range');
  const primitive = record(primitiveValue, 'selected primitive');
  if ((primitive.mode ?? 4) !== 4) throw new GltfGpuMorphPntAdapterError('only TRIANGLES primitives (mode 4) are supported');
  if (primitive.extensions !== undefined) {
    const extensions = record(primitive.extensions, 'primitive extensions');
    if (Object.prototype.hasOwnProperty.call(extensions, 'KHR_draco_mesh_compression')) {
      throw new GltfGpuMorphPntAdapterError('KHR_draco_mesh_compression is unsupported by this adapter');
    }
  }
  const attributes = record(primitive.attributes, 'primitive attributes');
  if (attributes.JOINTS_0 !== undefined || attributes.WEIGHTS_0 !== undefined ||
      attributes.JOINTS_1 !== undefined || attributes.WEIGHTS_1 !== undefined) {
    throw new GltfGpuMorphPntAdapterError('skinned primitive attributes are unsupported by the P/N/T instance adapter');
  }
  const positionAccessor = index(attributes.POSITION, 'base POSITION');
  const normalAccessor = index(attributes.NORMAL, 'base NORMAL');
  const tangentAccessor = index(attributes.TANGENT, 'base TANGENT');
  const positionMeta = getAccessorShape(document, positionAccessor, 'VEC3', 'base POSITION');
  const vertexCount = positionMeta.count;
  if (vertexCount > maxVertices) throw new GltfGpuMorphPntAdapterError('vertex count exceeds maxVertices (' + maxVertices + ')');
  getAccessorShape(document, normalAccessor, 'VEC3', 'base NORMAL', vertexCount);
  getAccessorShape(document, tangentAccessor, 'VEC4', 'base TANGENT', vertexCount);
  if (primitive.indices === undefined) throw new GltfGpuMorphPntAdapterError('selected primitive must be indexed');
  const indexAccessor = index(primitive.indices, 'primitive indices');

  const targetRecords = primitive.targets === undefined ? [] : array(primitive.targets, 'primitive targets');
  if (targetRecords.length > maxTargets) throw new GltfGpuMorphPntAdapterError('target count exceeds maxTargets (' + maxTargets + ')');
  const refs: Array<{ position?: number; normal?: number; tangent?: number }> = [];
  for (let targetIndex = 0; targetIndex < targetRecords.length; targetIndex += 1) {
    const target = record(targetRecords[targetIndex], 'morph target ' + targetIndex);
    for (const semantic of Object.keys(target)) {
      if (semantic !== 'POSITION' && semantic !== 'NORMAL' && semantic !== 'TANGENT') {
        throw new GltfGpuMorphPntAdapterError('morph target ' + targetIndex + ' semantic ' + semantic + ' is unsupported');
      }
    }
    const position = target.POSITION === undefined ? undefined : index(target.POSITION, 'target ' + targetIndex + ' POSITION');
    const normal = target.NORMAL === undefined ? undefined : index(target.NORMAL, 'target ' + targetIndex + ' NORMAL');
    const tangent = target.TANGENT === undefined ? undefined : index(target.TANGENT, 'target ' + targetIndex + ' TANGENT');
    if (position !== undefined) getAccessorShape(document, position, 'VEC3', 'target ' + targetIndex + ' POSITION', vertexCount);
    if (normal !== undefined) getAccessorShape(document, normal, 'VEC3', 'target ' + targetIndex + ' NORMAL', vertexCount);
    if (tangent !== undefined) getAccessorShape(document, tangent, 'VEC3', 'target ' + targetIndex + ' TANGENT', vertexCount);
    refs.push({ position, normal, tangent });
  }
  const fixedGpuBufferBytes =
    estimateGltfGpuMorphInstanceBufferBytes(vertexCount, refs.length) +
    estimateGltfMorphTangentGpuBufferBytes(vertexCount, refs.length) + GATE_BYTES;
  if (!Number.isSafeInteger(fixedGpuBufferBytes) || fixedGpuBufferBytes > maxGpuBufferBytes) {
    throw new GltfGpuMorphPntAdapterError('fixed P/N/T GPU buffers exceed maxGpuBufferBytes (' + maxGpuBufferBytes + ')');
  }

  let decodedBytes = 0;
  let preparedBytes = 0;
  const noteAccessor = (accessorIndex: number, components: number, outputBytes: number, label: string) => {
    const count = getAccessorShape(document, accessorIndex, components === 4 ? 'VEC4' : components === 1 ? 'SCALAR' : 'VEC3', label).count;
    const decoded = count * components * 8;
    decodedBytes += decoded;
    preparedBytes += outputBytes;
    if (!Number.isSafeInteger(decodedBytes) || decodedBytes > maxDecodedBytes) {
      throw new GltfGpuMorphPntAdapterError('accessor decoding exceeds maxDecodedBytes (' + maxDecodedBytes + ')');
    }
    if (!Number.isSafeInteger(preparedBytes) || preparedBytes > maxPreparedBytes) {
      throw new GltfGpuMorphPntAdapterError('prepared P/N/T arrays exceed maxPreparedBytes (' + maxPreparedBytes + ')');
    }
  };
  noteAccessor(positionAccessor, 3, vertexCount * 12, 'base POSITION');
  noteAccessor(normalAccessor, 3, vertexCount * 12, 'base NORMAL');
  noteAccessor(tangentAccessor, 4, vertexCount * 16, 'base TANGENT');
  for (let targetIndex = 0; targetIndex < refs.length; targetIndex += 1) {
    const ref = refs[targetIndex]!;
    if (ref.position !== undefined) noteAccessor(ref.position, 3, vertexCount * 12, 'target ' + targetIndex + ' POSITION');
    if (ref.normal !== undefined) noteAccessor(ref.normal, 3, vertexCount * 12, 'target ' + targetIndex + ' NORMAL');
    if (ref.tangent !== undefined) noteAccessor(ref.tangent, 3, vertexCount * 12, 'target ' + targetIndex + ' TANGENT');
  }
  // Indices are decoded to Float64 by readAccessor, then retained as u16/u32.
  const indexMeta = getAccessorShape(document, indexAccessor, 'SCALAR', 'primitive indices');
  const indexBytes = indexMeta.componentType === 5125 ? 4 : 2;
  const indexDecodedBytes = indexMeta.count * 8;
  decodedBytes += indexDecodedBytes;
  preparedBytes += indexMeta.count * indexBytes;
  if (!Number.isSafeInteger(decodedBytes) || decodedBytes > maxDecodedBytes) {
    throw new GltfGpuMorphPntAdapterError('accessor decoding exceeds maxDecodedBytes (' + maxDecodedBytes + ')');
  }
  if (!Number.isSafeInteger(preparedBytes) || preparedBytes > maxPreparedBytes) {
    throw new GltfGpuMorphPntAdapterError('prepared P/N/T arrays exceed maxPreparedBytes (' + maxPreparedBytes + ')');
  }
  if (indexMeta.count === 0 || indexMeta.count % 3 !== 0) {
    throw new GltfGpuMorphPntAdapterError('TRIANGLES index count must be positive and divisible by 3');
  }

  const pnTargets: GltfGpuMorphTarget[] = [];
  const tangentTargets: Array<Float32Array | undefined> = [];
  const targetAccessorIndices = [];
  for (const ref of refs) {
    pnTargets.push({
      ...(ref.position === undefined ? {} : {
        positionDeltas: readFloatAccessor(document, buffers, ref.position, 'VEC3', vertexCount, maxDecodedBytes, 'target POSITION'),
      }),
      ...(ref.normal === undefined ? {} : {
        normalDeltas: readFloatAccessor(document, buffers, ref.normal, 'VEC3', vertexCount, maxDecodedBytes, 'target NORMAL'),
      }),
    });
    tangentTargets.push(ref.tangent === undefined ? undefined :
      readFloatAccessor(document, buffers, ref.tangent, 'VEC3', vertexCount, maxDecodedBytes, 'target TANGENT'));
    targetAccessorIndices.push(Object.freeze({
      ...(ref.position === undefined ? {} : { position: ref.position }),
      ...(ref.normal === undefined ? {} : { normal: ref.normal }),
      ...(ref.tangent === undefined ? {} : { tangent: ref.tangent }),
    }));
  }
  const positions = readFloatAccessor(document, buffers, positionAccessor, 'VEC3', vertexCount, maxDecodedBytes, 'base POSITION');
  const normals = readFloatAccessor(document, buffers, normalAccessor, 'VEC3', vertexCount, maxDecodedBytes, 'base NORMAL');
  const tangents = readFloatAccessor(document, buffers, tangentAccessor, 'VEC4', vertexCount, maxDecodedBytes, 'base TANGENT');
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const handedness = tangents[vertex * 4 + 3]!;
    if (handedness !== -1 && handedness !== 1) {
      throw new GltfGpuMorphPntAdapterError('base TANGENT W must be exactly -1 or +1 at vertex ' + vertex);
    }
  }
  const indexData = readIndices(document, buffers, indexAccessor, vertexCount, maxDecodedBytes);
  const source: GltfGpuMorphSource = { positions, normals, targets: pnTargets };
  const tangentSource: GltfMorphTangentSource = { tangents, targets: tangentTargets };
  let weights: Float32Array | undefined;
  if (mesh.weights !== undefined) weights = initialWeights(mesh.weights, 'mesh weights', refs.length);
  if (nodeIndex !== undefined) {
    const nodes = array(document.nodes, 'glTF nodes');
    const node = record(nodes[nodeIndex], 'node ' + nodeIndex);
    if (node.mesh === undefined || index(node.mesh, 'node mesh') !== meshIndex) {
      throw new GltfGpuMorphPntAdapterError('selected node does not reference selected mesh');
    }
    if (node.skin !== undefined) throw new GltfGpuMorphPntAdapterError('morph+skin is unsupported by the P/N/T instance adapter');
    if (node.weights !== undefined) weights = initialWeights(node.weights, 'node weights', refs.length);
  }
  weights ??= new Float32Array(refs.length);

  const accessorIndices = Object.freeze({
    position: positionAccessor,
    normal: normalAccessor,
    tangent: tangentAccessor,
    indices: indexAccessor,
    targets: Object.freeze(targetAccessorIndices),
  });
  return Object.freeze({
    meshIndex,
    primitiveIndex,
    nodeIndex,
    vertexCount,
    targetCount: refs.length,
    source: Object.freeze({ positions, normals, targets: Object.freeze(pnTargets) }),
    tangentSource: Object.freeze({ tangents, targets: Object.freeze(tangentTargets) }),
    initialWeights: weights,
    indices: indexData.values,
    indexFormat: indexData.format,
    indexCount: indexData.values.length,
    accessorIndices,
    preparedBytes,
    fixedGpuBufferBytes,
  });
}
