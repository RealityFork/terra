import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  GltfGpuMorphPntAdapterError,
  prepareGltfGpuMorphPntGlb,
} from '../src/terra/gltf/animation/gltf-morph-pnt-gltf-adapter.ts';
import { morphGltfTangentsCpu } from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

interface ChunkSpec {
  readonly values: readonly number[];
  readonly componentType: number;
  readonly type: string;
  readonly count: number;
}

function floatChunk(values: readonly number[], type: string): ChunkSpec {
  return { values, componentType: 5126, type, count: values.length / (type === 'VEC4' ? 4 : type === 'VEC3' ? 3 : 1) };
}

function buildGlb(
  mutateDocument: (document: Record<string, any>) => void = () => {},
  options: { readonly tangentW?: number; readonly indices?: readonly number[]; readonly badTangent?: number } = {},
): Uint8Array {
  const positions = [-0.8, -0.8, 0, 0.8, -0.8, 0, 0, 0.8, 0];
  const normals = [0, 0, 1, 0, 0, 1, 0, 0, 1];
  const tangents = [1, 0, 0, options.tangentW ?? 1, 1, 0, 0, -1, 0, 1, 0, 1];
  const indices = options.indices ?? [0, 1, 2];
  const chunks: ChunkSpec[] = [
    floatChunk(positions, 'VEC3'),
    floatChunk(normals, 'VEC3'),
    floatChunk(tangents, 'VEC4'),
    { values: indices, componentType: 5121, type: 'SCALAR', count: indices.length },
    floatChunk([0, 0, 0, 0.1, 0, 0, 0, 0, 0], 'VEC3'),
    floatChunk([0, 0, 0, 0, 1, 0, 0, 0, 0], 'VEC3'),
    floatChunk([0, 1, 0, 0, 0, 1, 1, 0, 0], 'VEC3'),
    floatChunk([0, 0, -1, 0, 0, 0, 0, -1, 0], 'VEC3'),
  ];
  if (options.badTangent !== undefined) chunks[7] = floatChunk([0, 0, options.badTangent, 0, 0, 0, 0, -1, 0], 'VEC3');

  const views: Array<Record<string, unknown>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  const parts: Uint8Array[] = [];
  let offset = 0;
  for (const chunk of chunks) {
    const aligned = (offset + 3) & ~3;
    if (aligned > offset) parts.push(new Uint8Array(aligned - offset));
    offset = aligned;
    const bytesPerElement = chunk.componentType === 5126 ? 4 : 1;
    const bytes = new Uint8Array(chunk.values.length * bytesPerElement);
    const view = new DataView(bytes.buffer);
    chunk.values.forEach((value, item) => {
      if (chunk.componentType === 5126) view.setFloat32(item * 4, value, true);
      else view.setUint8(item, value);
    });
    views.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength });
    accessors.push({
      bufferView: views.length - 1,
      componentType: chunk.componentType,
      count: chunk.count,
      type: chunk.type,
    });
    parts.push(bytes);
    offset += bytes.byteLength;
  }
  const binary = new Uint8Array((offset + 3) & ~3);
  let partOffset = 0;
  for (const part of parts) {
    binary.set(part, partOffset);
    partOffset += part.byteLength;
  }
  const document: Record<string, any> = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: views,
    accessors,
    meshes: [{
      weights: [0.25, 0.5],
      primitives: [{
        attributes: { POSITION: 0, NORMAL: 1, TANGENT: 2 },
        indices: 3,
        mode: 4,
        targets: [
          { POSITION: 4, NORMAL: 5, TANGENT: 6 },
          { TANGENT: 7 },
        ],
      }],
    }],
    nodes: [{ mesh: 0, weights: [-0.5, 0.75] }],
  };
  mutateDocument(document);
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (jsonBytes.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binary.byteLength;
  const glb = new Uint8Array(totalLength);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, binary.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

const selectNode = { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 };
const expectFailure = (
  glb: Uint8Array,
  pattern: RegExp,
  options?: Parameters<typeof prepareGltfGpuMorphPntGlb>[2],
  selection = selectNode,
): void => {
  assert.throws(() => prepareGltfGpuMorphPntGlb(glb, selection, options), pattern);
};

test('parses real GLB container into aligned P/N/T sources, target order, indices, and node weights', () => {
  const glb = buildGlb();
  const parsed = parseGLB(glb);
  assert.ok(parsed.bin);
  const prepared = prepareGltfGpuMorphPntGlb(glb, selectNode);
  assert.equal(prepared.vertexCount, 3);
  assert.equal(prepared.targetCount, 2);
  assert.equal(prepared.indexCount, 3);
  assert.equal(prepared.indexFormat, 'uint16', 'UNSIGNED_BYTE indices are widened for WebGPU');
  assert.deepEqual([...prepared.indices], [0, 1, 2]);
  assert.deepEqual([...prepared.initialWeights], [-0.5, 0.75]);
  assert.deepEqual(prepared.accessorIndices.targets, [
    { position: 4, normal: 5, tangent: 6 },
    { tangent: 7 },
  ]);
  assert.deepEqual([...prepared.source.targets[0]!.positionDeltas!], [0, 0, 0, Math.fround(0.1), 0, 0, 0, 0, 0]);
  assert.equal(prepared.source.targets[1]!.positionDeltas, undefined);
  assert.equal(prepared.source.targets[1]!.normalDeltas, undefined);
  assert.deepEqual([...prepared.tangentSource.targets[0]!], [0, 1, 0, 0, 0, 1, 1, 0, 0]);
  assert.deepEqual([...prepared.tangentSource.targets[1]!], [0, 0, -1, 0, 0, 0, 0, -1, 0]);
  assert.deepEqual([...morphGltfTangentsCpu(prepared.tangentSource, prepared.initialWeights).tangents.filter((_, i) => i % 4 === 3)], [1, -1, 1]);
  assert.equal(prepared.preparedBytes, 270);
  assert.equal(prepared.fixedGpuBufferBytes, 692);

  glb.fill(0);
  assert.equal(prepared.source.positions[0], Math.fround(-0.8), 'prepared arrays must be independent copies of caller GLB bytes');
});

test('uses mesh defaults or zero weights when node/mesh weights are absent', () => {
  const meshDefaults = prepareGltfGpuMorphPntGlb(buildGlb(), { meshIndex: 0, primitiveIndex: 0 });
  assert.deepEqual([...meshDefaults.initialWeights], [0.25, 0.5]);
  const zero = prepareGltfGpuMorphPntGlb(buildGlb((doc) => {
    delete doc.meshes[0].weights;
    delete doc.nodes[0].weights;
  }), selectNode);
  assert.deepEqual([...zero.initialWeights], [0, 0]);
});

test('rejects unsupported target semantics, skin, extensions, topology, and non-indexed primitives', () => {
  expectFailure(buildGlb((doc) => { doc.meshes[0].primitives[0].targets[0].COLOR_0 = 8; }), /semantic COLOR_0 is unsupported/);
  expectFailure(buildGlb((doc) => { doc.meshes[0].primitives[0].attributes.JOINTS_0 = 8; }), /skinned primitive attributes are unsupported/);
  expectFailure(buildGlb((doc) => { doc.nodes[0].skin = 0; }), /morph\+skin is unsupported/);
  expectFailure(buildGlb((doc) => { doc.extensionsRequired = ['EXT_required']; }), /required glTF extensions are unsupported/);
  expectFailure(buildGlb((doc) => { doc.meshes[0].primitives[0].mode = 5; }), /only TRIANGLES/);
  expectFailure(buildGlb((doc) => { delete doc.meshes[0].primitives[0].indices; }), /must be indexed/);
  expectFailure(buildGlb((doc) => { doc.meshes[0].primitives[0].extensions = { KHR_draco_mesh_compression: {} }; }), /KHR_draco_mesh_compression is unsupported/);
});

test('requires glTF FLOAT VEC4 base tangent and FLOAT VEC3 target tangent with matching vertex count', () => {
  expectFailure(buildGlb((doc) => { doc.accessors[2].type = 'VEC3'; }), /base TANGENT must be an unnormalized FLOAT VEC4/);
  expectFailure(buildGlb((doc) => { doc.accessors[6].type = 'VEC4'; }), /target 0 TANGENT must be an unnormalized FLOAT VEC3/);
  expectFailure(buildGlb((doc) => { doc.accessors[7].count = 2; }), /target 1 TANGENT count 2 does not match vertex count 3/);
  expectFailure(buildGlb((doc) => { delete doc.meshes[0].primitives[0].attributes.TANGENT; }), /base TANGENT must be a non-negative safe integer/);
  expectFailure(buildGlb((doc) => { doc.nodes[0].weights = [1]; }), /node weights must be an array with one value per morph target/);
});

test('validates handedness, finite data, index range, byte caps, target caps and exact GPU estimate', () => {
  expectFailure(buildGlb(() => {}, { tangentW: 0 }), /base TANGENT W must be exactly -1 or \+1/);
  expectFailure(buildGlb(() => {}, { badTangent: Number.NaN }), /is not a finite Float32 value/);
  expectFailure(buildGlb(() => {}, { indices: [0, 1, 3] }), /outside the selected primitive vertex range/);
  expectFailure(buildGlb(), /accessor decoding exceeds maxDecodedBytes/, { maxDecodedBytes: 551 });
  expectFailure(buildGlb(), /prepared P\/N\/T arrays exceed maxPreparedBytes/, { maxPreparedBytes: 269 });
  expectFailure(buildGlb(), /fixed P\/N\/T GPU buffers exceed maxGpuBufferBytes/, { maxGpuBufferBytes: 691 });
  expectFailure(buildGlb(), /target count exceeds maxTargets/, { maxTargets: 1 });
  expectFailure(buildGlb(), /vertex count exceeds maxVertices/, { maxVertices: 2 });
});

test('rejects malformed GLB and shared input storage', () => {
  assert.throws(() => prepareGltfGpuMorphPntGlb(new Uint8Array([1, 2, 3]), selectNode), GltfGpuMorphPntAdapterError);
  if (typeof SharedArrayBuffer !== 'undefined') {
    const shared = new Uint8Array(new SharedArrayBuffer(128));
    assert.throws(() => prepareGltfGpuMorphPntGlb(shared, selectNode), /SharedArrayBuffer/);
  }
});
