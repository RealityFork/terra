import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import {
  createViewerHiZGltfClusterAdapter,
  type ViewerHiZGltfClusterCommand,
} from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { projectViewerHiZAabb } from '../src/terra/viewer/geometry/viewer-hiz-projection.ts';

function makeStaticClusterGlb(): Uint8Array {
  const positions = new Float32Array([
    0, 0, 0, 2, 0, 0, 0, 1, 0, 2, 1, 0,
  ]);
  const indices = new Uint16Array([0, 1, 2, 2, 1, 3]);
  const binary = new Uint8Array(positions.byteLength + indices.byteLength);
  binary.set(new Uint8Array(positions.buffer), 0);
  binary.set(new Uint8Array(indices.buffer), positions.byteLength);
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: positions.byteLength, byteLength: indices.byteLength, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3', min: [0, 0, 0], max: [2, 1, 0] },
      { bufferView: 1, componentType: 5123, count: 6, type: 'SCALAR' },
    ],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    nodes: [
      { translation: [3, 2, -4], scale: [-2, 0.5, 3], mesh: 0 },
      { translation: [-7, 1, -9], mesh: 0 },
    ],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binLength = Math.ceil(binary.byteLength / 4) * 4;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function setup() {
  const imported = parseStaticSceneGLB(makeStaticClusterGlb());
  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 1 });
  return { imported, prepared };
}

function transform(matrix: ArrayLike<number>, x: number, y: number, z: number): [number, number, number] {
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

function assertEnclosesTransformedLocalBounds(command: ViewerHiZGltfClusterCommand, node: { worldMatrix: ArrayLike<number> }, local: {
  min: ArrayLike<number>; max: ArrayLike<number>;
}): void {
  const matrix = node.worldMatrix;
  for (let mask = 0; mask < 8; mask += 1) {
    const point = transform(
      matrix,
      local[mask & 1 ? 'max' : 'min'][0]!,
      local[mask & 2 ? 'max' : 'min'][1]!,
      local[mask & 4 ? 'max' : 'min'][2]!,
    );
    for (let axis = 0; axis < 3; axis += 1) {
      assert.ok(command.bounds.min[axis]! <= point[axis]!, `axis ${axis} lower bound`);
      assert.ok(command.bounds.max[axis]! >= point[axis]!, `axis ${axis} upper bound`);
    }
  }
}

test('adapts parsed GLB cluster bounds to current per-instance world AABBs and indexed descriptors', () => {
  const { imported, prepared } = setup();
  const sourceIndices = imported.primitives[0]!.indices.slice();
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const first = adapter.updateWorldBounds();
  assert.equal(first.state, 'ready');
  if (first.state !== 'ready') return;
  assert.equal(first.commands.length, 4);
  assert.equal(first.failOpenCommandCount, 0);
  assert.equal(new Set(first.commands.map((command) => command.nodeIndex)).size, 2);
  for (const command of first.commands) {
    assert.equal(command.sourcePrimitiveIndex, 0);
    assert.equal(command.meshIndex, 0);
    assert.equal(command.draw.indexCount, 3);
    assert.ok(command.draw.firstIndex === 0 || command.draw.firstIndex === 3);
    assert.equal(command.primitiveArrayIndex, 0);
    const sourceCluster = prepared.clusters[command.clusterIndex + command.nodeIndex * 2]!;
    assertEnclosesTransformedLocalBounds(command, sourceCluster.node, sourceCluster.localBounds);
  }

  const node = imported.scene.getNode(1)!;
  const oldBounds = first.commands.find((command) => command.nodeIndex === 1)!.bounds;
  const movedMatrix = node.localMatrix;
  movedMatrix[12] = 11;
  movedMatrix[13] = -3;
  movedMatrix[14] = -20;
  node.setLocalMatrix(movedMatrix);
  const moved = adapter.updateWorldBounds();
  assert.equal(moved.state, 'ready');
  if (moved.state !== 'ready') return;
  const newBounds = moved.commands.find((command) => command.nodeIndex === 1)!.bounds;
  assert.notDeepEqual(newBounds.min, oldBounds.min);
  assert.notDeepEqual(newBounds.max, oldBounds.max);
  assert.deepEqual(imported.primitives[0]!.indices, sourceIndices);
});

test('skinned and morphed source links become fail-open visible commands', () => {
  const { prepared } = setup();
  const adapter = createViewerHiZGltfClusterAdapter(prepared, {
    skinnedNodeIndices: [0],
    morphedMeshIndices: [0],
  });
  const result = adapter.updateWorldBounds();
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.failOpenCommandCount, 4);
  assert.ok(result.commands.every((command) => command.bounds.min[0] === -Infinity));
  const projection = projectViewerHiZAabb(result.commands[0]!.bounds, new Float32Array([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
  ]), { viewportWidth: 64, viewportHeight: 64 });
  assert.deepEqual(projection, { state: 'fail-open', visible: true, reason: 'invalid-input' });
});

test('invalid live transforms fail open and scene caps request the caller fallback', () => {
  const { imported, prepared } = setup();
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const node = imported.scene.getNode(1)!;
  const projective = node.worldMatrix;
  projective[3] = 0.25;
  node.setLocalMatrix(projective);
  const result = adapter.updateWorldBounds();
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.failOpenCommandCount, 2);
  assert.ok(result.commands.filter((command) => command.nodeIndex === 1)
    .every((command) => command.bounds.max[1] === Infinity));

  const clusterCap = createViewerHiZGltfClusterAdapter(prepared, { maxClusterCount: 3 }).updateWorldBounds();
  assert.equal(clusterCap.state, 'fallback');
  if (clusterCap.state === 'fallback') assert.equal(clusterCap.reason, 'cluster-count-cap');
  const indexCap = createViewerHiZGltfClusterAdapter(prepared, { maxPackedIndexBytes: 4 }).updateWorldBounds();
  assert.equal(indexCap.state, 'fallback');
  if (indexCap.state === 'fallback') assert.equal(indexCap.reason, 'index-byte-cap');
});
