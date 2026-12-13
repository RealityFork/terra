import { readAccessor, type AccessorData } from '../gltf-accessor.ts';
import { parseGLB } from '../glb.ts';
import {
  prepareGltfGpuMorphPntPrimitive,
  type GltfGpuMorphPntSelection,
  type GltfGpuMorphPntAdapterOptions,
  type PreparedGltfGpuMorphPntPrimitive,
} from './gltf-morph-pnt-gltf-adapter.ts';

const DEFAULT_MAX_GLB_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_JOINTS = 256;
const sharedArrayBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;

function isSharedBuffer(buffer: ArrayBufferLike): boolean {
  if (!sharedArrayBufferByteLength) return false;
  try {
    sharedArrayBufferByteLength.call(buffer);
    return true;
  } catch {
    return false;
  }
}

export class GltfGpuMorphSkinPntAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuMorphSkinPntAdapterError';
  }
}

export interface GltfGpuMorphSkinPntSource {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly tangents: Float32Array;
  readonly jointIndices0: Uint32Array;
  readonly weights0: Float32Array;
  readonly jointCount: number;
}

export interface GltfGpuMorphSkinPntSelection extends GltfGpuMorphPntSelection {
  readonly nodeIndex: number;
}

export interface GltfGpuMorphSkinPntAdapterOptions extends GltfGpuMorphPntAdapterOptions {
  /** Limit for the complete self-contained GLB byte input. Defaults to 64 MiB. */
  readonly maxGlbBytes?: number;
  readonly maxJointCount?: number;
}

export interface PreparedGltfGpuMorphSkinPntPrimitive {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number;
  readonly skinIndex: number;
  readonly jointNodeIndices: readonly number[];
  readonly morph: PreparedGltfGpuMorphPntPrimitive;
  readonly source: GltfGpuMorphSkinPntSource;
  readonly preparedBytes: number;
}

type JsonRecord = Record<string, unknown>;

function record(value: unknown, label: string): JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfGpuMorphSkinPntAdapterError(label + ' must be an object');
  }
  return value as JsonRecord;
}

function array(value: unknown, label: string): readonly unknown[] {
  if (!Array.isArray(value)) throw new GltfGpuMorphSkinPntAdapterError(label + ' must be an array');
  return value;
}

function idx(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfGpuMorphSkinPntAdapterError(label + ' must be a non-negative safe integer');
  }
  return value;
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) {
    throw new GltfGpuMorphSkinPntAdapterError(label + ' must be a positive safe integer');
  }
  return result;
}

function readAccessorShape(document: JsonRecord, accessorIndex: number, label: string): JsonRecord {
  const accessors = array(document.accessors, 'glTF accessors');
  const definition = accessors[accessorIndex];
  if (definition === undefined) throw new GltfGpuMorphSkinPntAdapterError(label + ' references missing accessor');
  return record(definition, label + ' accessor');
}

function readData(
  document: JsonRecord,
  bin: Uint8Array,
  accessorIndex: number,
  expectedType: 'VEC4',
  expectedComponents: readonly number[],
  vertexCount: number,
  maxDecodedBytes: number,
  label: string,
): AccessorData {
  const definition = readAccessorShape(document, accessorIndex, label);
  if (definition.type !== expectedType || !expectedComponents.includes(definition.componentType as number) ||
      definition.normalized === true || definition.count !== vertexCount) {
    throw new GltfGpuMorphSkinPntAdapterError(
      label + ' must be an unnormalized supported ' + expectedType + ' with ' + vertexCount + ' vertices',
    );
  }
  try {
    return readAccessor(document, [bin], accessorIndex, { maxDecodedBytes });
  } catch (error) {
    throw new GltfGpuMorphSkinPntAdapterError(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
}

/**
 * Parse a deliberately narrow joint+morph GLB subset. It accepts an indexed
 * TRIANGLES OPAQUE skinned primitive, base POSITION/NORMAL/TANGENT VEC3/VEC3/VEC4,
 * POSITION/NORMAL morph deltas, JOINTS_0 as u8/u16 VEC4 and WEIGHTS_0 as FLOAT
 * VEC4. Tangent morphs, secondary influences, extensions and non-OPAQUE
 * materials are rejected. Joint matrices are supplied per frame by the caller
 * in mesh-local column-major order.
 */
export function prepareGltfGpuMorphSkinPntGlb(
  input: ArrayBuffer | Uint8Array,
  selection: GltfGpuMorphSkinPntSelection,
  options: GltfGpuMorphSkinPntAdapterOptions = {},
): PreparedGltfGpuMorphSkinPntPrimitive {
  if (input instanceof Uint8Array && Object.getPrototypeOf(input) !== Uint8Array.prototype) {
    throw new GltfGpuMorphSkinPntAdapterError('GLB input must be an owned Uint8Array');
  }
  const inputBuffer = input instanceof Uint8Array ? input.buffer : input;
  if (isSharedBuffer(inputBuffer)) {
    throw new GltfGpuMorphSkinPntAdapterError('GLB input cannot use SharedArrayBuffer');
  }
  const maxGlbBytes = positiveLimit(options.maxGlbBytes, DEFAULT_MAX_GLB_BYTES, 'maxGlbBytes');
  const maxJointCount = positiveLimit(options.maxJointCount, DEFAULT_MAX_JOINTS, 'maxJointCount');
  const byteLength = input.byteLength;
  if (byteLength === 0 || byteLength > maxGlbBytes) {
    throw new GltfGpuMorphSkinPntAdapterError('GLB input is empty or exceeds maxGlbBytes');
  }
  let parsed;
  try {
    parsed = parseGLB(input);
  } catch (error) {
    throw new GltfGpuMorphSkinPntAdapterError(error instanceof Error ? error.message : String(error));
  }
  if (!parsed.bin) throw new GltfGpuMorphSkinPntAdapterError('GLB must contain an embedded BIN chunk');
  const document = record(parsed.json, 'glTF document');
  const meshIndex = idx(selection.meshIndex, 'meshIndex');
  const primitiveIndex = idx(selection.primitiveIndex, 'primitiveIndex');
  const nodeIndex = idx(selection.nodeIndex, 'nodeIndex');
  const meshes = array(document.meshes, 'meshes');
  const mesh = record(meshes[meshIndex], 'selected mesh');
  const primitives = array(mesh.primitives, 'selected mesh primitives');
  const primitive = record(primitives[primitiveIndex], 'selected primitive');
  if ((primitive.mode ?? 4) !== 4) {
    throw new GltfGpuMorphSkinPntAdapterError('only TRIANGLES primitives are supported');
  }
  const materials = array(document.materials ?? [], 'materials');
  if (primitive.material !== undefined) {
    const materialIndex = idx(primitive.material, 'primitive material');
    const material = record(materials[materialIndex], 'selected material');
    if (material.alphaMode !== undefined && material.alphaMode !== 'OPAQUE') {
      throw new GltfGpuMorphSkinPntAdapterError('only OPAQUE materials are supported');
    }
  }
  const nodes = array(document.nodes, 'nodes');
  const node = record(nodes[nodeIndex], 'selected mesh node');
  if (idx(node.mesh, 'selected node mesh') !== meshIndex) {
    throw new GltfGpuMorphSkinPntAdapterError('selected node does not reference selected mesh');
  }
  const skinIndex = idx(node.skin, 'selected node skin');
  const skins = array(document.skins, 'skins');
  const skin = record(skins[skinIndex], 'selected skin');
  const jointNodeIndices = array(skin.joints, 'skin joints').map((value, joint) => idx(value, 'skin joint ' + joint));
  if (jointNodeIndices.length === 0 || jointNodeIndices.length > maxJointCount) {
    throw new GltfGpuMorphSkinPntAdapterError('skin joint count is empty or exceeds maxJointCount');
  }
  if (jointNodeIndices.some((jointNodeIndex) => jointNodeIndex >= nodes.length)) {
    throw new GltfGpuMorphSkinPntAdapterError('skin.joints contains a node index outside glTF nodes');
  }

  const attributes = record(primitive.attributes, 'selected primitive attributes');
  const jointAccessor = idx(attributes.JOINTS_0, 'JOINTS_0 accessor');
  const weightAccessor = idx(attributes.WEIGHTS_0, 'WEIGHTS_0 accessor');
  if (attributes.JOINTS_1 !== undefined || attributes.WEIGHTS_1 !== undefined) {
    throw new GltfGpuMorphSkinPntAdapterError('JOINTS_1/WEIGHTS_1 are unsupported');
  }
  const maxDecodedBytes = positiveLimit(options.maxDecodedBytes, 128 * 1024 * 1024, 'maxDecodedBytes');
  const maxPreparedBytes = positiveLimit(options.maxPreparedBytes, 128 * 1024 * 1024, 'maxPreparedBytes');
  const positionAccessor = idx(attributes.POSITION, 'POSITION accessor');
  const positionDefinition = readAccessorShape(document, positionAccessor, 'POSITION');
  if (positionDefinition.type !== 'VEC3' || positionDefinition.componentType !== 5126 ||
      positionDefinition.normalized === true) {
    throw new GltfGpuMorphSkinPntAdapterError('POSITION must be an unnormalized FLOAT VEC3 accessor');
  }
  const vertexCount = positiveLimit(positionDefinition.count, 1_000_000, 'POSITION vertex count');
  const targetDefinitions = primitive.targets === undefined ? [] : array(primitive.targets, 'primitive targets');
  const decodedSize = (accessorIndex: number, label: string, type: string, components: number, expectedCount?: number): number => {
    const definition = readAccessorShape(document, accessorIndex, label);
    if (definition.type !== type || !Number.isSafeInteger(definition.count) || (definition.count as number) < 1 ||
        (expectedCount !== undefined && definition.count !== expectedCount)) {
      throw new GltfGpuMorphSkinPntAdapterError(label + ' has an unsupported accessor shape');
    }
    const size = (definition.count as number) * components * Float64Array.BYTES_PER_ELEMENT;
    if (!Number.isSafeInteger(size)) throw new GltfGpuMorphSkinPntAdapterError(label + ' decoded byte size overflows');
    return size;
  };
  let morphDecodedBytes =
    decodedSize(positionAccessor, 'POSITION', 'VEC3', 3, vertexCount) +
    decodedSize(idx(attributes.NORMAL, 'NORMAL accessor'), 'NORMAL', 'VEC3', 3, vertexCount) +
    decodedSize(idx(attributes.TANGENT, 'TANGENT accessor'), 'TANGENT', 'VEC4', 4, vertexCount);
  let morphPreparedBytes = vertexCount * (3 + 3 + 4) * Float32Array.BYTES_PER_ELEMENT;
  for (let targetIndex = 0; targetIndex < targetDefinitions.length; targetIndex += 1) {
    const target = record(targetDefinitions[targetIndex], 'morph target ' + targetIndex);
    for (const semantic of Object.keys(target)) {
      if (semantic !== 'POSITION' && semantic !== 'NORMAL') {
        throw new GltfGpuMorphSkinPntAdapterError('morph target ' + targetIndex + ' semantic ' + semantic + ' is unsupported for morph+skin');
      }
    }
    if (target.POSITION !== undefined) {
      morphDecodedBytes += decodedSize(idx(target.POSITION, 'target POSITION accessor'), 'target POSITION', 'VEC3', 3, vertexCount);
      morphPreparedBytes += vertexCount * 3 * Float32Array.BYTES_PER_ELEMENT;
    }
    if (target.NORMAL !== undefined) {
      morphDecodedBytes += decodedSize(idx(target.NORMAL, 'target NORMAL accessor'), 'target NORMAL', 'VEC3', 3, vertexCount);
      morphPreparedBytes += vertexCount * 3 * Float32Array.BYTES_PER_ELEMENT;
    }
  }
  const indexAccessor = idx(primitive.indices, 'primitive indices accessor');
  const indexDefinition = readAccessorShape(document, indexAccessor, 'primitive indices');
  if (indexDefinition.type !== 'SCALAR' || (indexDefinition.componentType !== 5123 && indexDefinition.componentType !== 5125) ||
      !Number.isSafeInteger(indexDefinition.count) || (indexDefinition.count as number) < 1 ||
      (indexDefinition.count as number) % 3 !== 0) {
    throw new GltfGpuMorphSkinPntAdapterError('indices must be nonempty u16/u32 TRIANGLES');
  }
  morphDecodedBytes += decodedSize(indexAccessor, 'primitive indices', 'SCALAR', 1);
  morphPreparedBytes += (indexDefinition.count as number) * (vertexCount > 65535 ? 4 : 2);
  const skinDecodedBytes =
    decodedSize(jointAccessor, 'JOINTS_0', 'VEC4', 4, vertexCount) +
    decodedSize(weightAccessor, 'WEIGHTS_0', 'VEC4', 4, vertexCount);
  const aggregateDecodedBytes = morphDecodedBytes + skinDecodedBytes;
  if (!Number.isSafeInteger(aggregateDecodedBytes) || aggregateDecodedBytes > maxDecodedBytes) {
    throw new GltfGpuMorphSkinPntAdapterError(
      'combined morph+skin accessor decoding exceeds maxDecodedBytes (' + maxDecodedBytes + ')',
    );
  }
  const skinPreparedBytes = vertexCount * 4 * (Uint32Array.BYTES_PER_ELEMENT + Float32Array.BYTES_PER_ELEMENT);
  const aggregatePreparedBytes = morphPreparedBytes + skinPreparedBytes;
  if (!Number.isSafeInteger(aggregatePreparedBytes) || aggregatePreparedBytes > maxPreparedBytes) {
    throw new GltfGpuMorphSkinPntAdapterError(
      'combined morph+skin prepared arrays exceed maxPreparedBytes (' + maxPreparedBytes + ')',
    );
  }
  const jointData = readData(
    document, parsed.bin, jointAccessor, 'VEC4', [5121, 5123], vertexCount, maxDecodedBytes, 'JOINTS_0',
  );
  const morphDocument = {
    ...document,
    nodes: nodes.map((entry, index) => {
      const original = record(entry, 'node ' + index);
      const { skin: _skin, ...copy } = original;
      return copy;
    }),
    meshes: meshes.map((meshEntry, index) => {
      if (index !== meshIndex) return meshEntry;
      const originalMesh = record(meshEntry, 'mesh ' + index);
      return {
        ...originalMesh,
        primitives: primitives.map((primitiveEntry, selectedPrimitiveIndex) => {
          if (selectedPrimitiveIndex !== primitiveIndex) return primitiveEntry;
          const originalPrimitive = record(primitiveEntry, 'primitive ' + selectedPrimitiveIndex);
          const originalAttributes = record(originalPrimitive.attributes, 'primitive attributes');
          const { JOINTS_0: _joints, WEIGHTS_0: _weights, ...morphAttributes } = originalAttributes;
          return { ...originalPrimitive, attributes: morphAttributes };
        }),
      };
    }),
  };
  let morph: PreparedGltfGpuMorphPntPrimitive;
  try {
    morph = prepareGltfGpuMorphPntPrimitive(
      morphDocument,
      [parsed.bin],
      { meshIndex, primitiveIndex, nodeIndex },
      {
        ...options,
        maxDecodedBytes: maxDecodedBytes - skinDecodedBytes,
        maxPreparedBytes: maxPreparedBytes - skinPreparedBytes,
      },
    );
  } catch (error) {
    throw new GltfGpuMorphSkinPntAdapterError(error instanceof Error ? error.message : String(error));
  }
  if (morph.tangentSource.targets.some((delta) => delta !== undefined)) {
    throw new GltfGpuMorphSkinPntAdapterError('TANGENT morph deltas are unsupported in morph+skin composition');
  }

  if (morph.vertexCount !== vertexCount || jointData.count !== vertexCount) {
    throw new GltfGpuMorphSkinPntAdapterError('JOINTS_0 count does not match selected primitive vertex count');
  }
  const jointDefinition = readAccessorShape(document, jointAccessor, 'JOINTS_0');
  const weightData = readData(
    document, parsed.bin, weightAccessor, 'VEC4', [5126], vertexCount, maxDecodedBytes, 'WEIGHTS_0',
  );
  if (jointDefinition.componentType !== 5121 && jointDefinition.componentType !== 5123) {
    throw new GltfGpuMorphSkinPntAdapterError('JOINTS_0 must use u8 or u16 components');
  }
  const jointIndices0 = new Uint32Array(vertexCount * 4);
  const weights0 = new Float32Array(vertexCount * 4);
  const preparedBytes = morph.preparedBytes + jointIndices0.byteLength + weights0.byteLength;
  if (!Number.isSafeInteger(preparedBytes) || preparedBytes > maxPreparedBytes) {
    throw new GltfGpuMorphSkinPntAdapterError('combined morph+skin prepared arrays exceed maxPreparedBytes');
  }
  for (let component = 0; component < jointIndices0.length; component += 1) {
    const joint = jointData.values[component]!;
    const weight = weightData.values[component]!;
    const rounded = Math.fround(weight);
    if (!Number.isInteger(joint) || joint < 0 || joint >= jointNodeIndices.length) {
      throw new GltfGpuMorphSkinPntAdapterError('JOINTS_0 component ' + component + ' is out of range');
    }
    if (!Number.isFinite(weight) || weight < 0 || !Number.isFinite(rounded)) {
      throw new GltfGpuMorphSkinPntAdapterError('WEIGHTS_0 component ' + component + ' must be finite non-negative Float32');
    }
    jointIndices0[component] = joint;
    weights0[component] = rounded;
  }
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const at = vertex * 4;
    const sum = weights0[at]! + weights0[at + 1]! + weights0[at + 2]! + weights0[at + 3]!;
    if (!Number.isFinite(sum) || Math.abs(sum - 1) > 1e-4) {
      throw new GltfGpuMorphSkinPntAdapterError('WEIGHTS_0 at vertex ' + vertex + ' must sum to one');
    }
  }
  const source: GltfGpuMorphSkinPntSource = Object.freeze({
    positions: morph.source.positions,
    normals: morph.source.normals,
    tangents: morph.tangentSource.tangents,
    jointIndices0,
    weights0,
    jointCount: jointNodeIndices.length,
  });
  return Object.freeze({
    meshIndex,
    primitiveIndex,
    nodeIndex,
    skinIndex,
    jointNodeIndices: Object.freeze(jointNodeIndices),
    morph,
    source,
    preparedBytes,
  });
}
