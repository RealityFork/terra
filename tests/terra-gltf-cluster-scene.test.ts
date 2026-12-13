import assert from 'node:assert/strict';
import test from 'node:test';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { GltfClusterSceneError, prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function makeAnimatedSharedMeshGlb(): Uint8Array {
  const chunks: Uint8Array[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let byteOffset = 0;

  const addFloatAccessor = (
    values: number[],
    type: 'SCALAR' | 'VEC3',
    bounds?: { min: number[]; max: number[] },
  ): number => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setFloat32(index * 4, value, true));
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.byteLength });
    chunks.push(bytes);
    const componentCount = type === 'SCALAR' ? 1 : 3;
    const accessorIndex = accessors.length;
    accessors.push({
      bufferView: bufferViews.length - 1,
      componentType: 5126,
      count: values.length / componentCount,
      type,
      ...(bounds === undefined ? {} : { min: bounds.min, max: bounds.max }),
    });
    byteOffset += bytes.byteLength;
    return accessorIndex;
  };

  const positions = addFloatAccessor(
    [0, 0, 0, 1, 0, 0, 0, 1, 0],
    'VEC3',
    { min: [0, 0, 0], max: [1, 1, 0] },
  );
  const times = addFloatAccessor([0, 1], 'SCALAR', { min: [0], max: [1] });
  const translations = addFloatAccessor([1, 0, 0, 3, 0, 0], 'VEC3');

  const binary = new Uint8Array(byteOffset);
  let cursor = 0;
  for (const chunk of chunks) {
    binary.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
    materials: [{ name: 'shared material', pbrMetallicRoughness: { baseColorFactor: [0.2, 0.7, 0.9, 1] } }],
    meshes: [{
      name: 'shared triangle mesh',
      primitives: [{ attributes: { POSITION: positions }, material: 0 }],
    }],
    nodes: [
      { name: 'scaled negative parent', translation: [2, 0, 0], scale: [-2, 3, 0.5], children: [1] },
      { name: 'animated shared mesh instance', translation: [1, 0, 0], mesh: 0 },
      { name: 'second shared mesh instance', translation: [10, 0, 0], mesh: 0 },
    ],
    scenes: [{ nodes: [0, 2] }],
    scene: 0,
    animations: [{
      samplers: [{ input: times, output: translations, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
    }],
  };

  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binLength = Math.ceil(binary.byteLength / 4) * 4;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const glbView = new DataView(glb.buffer);
  glbView.setUint32(0, 0x46546c67, true);
  glbView.setUint32(4, 2, true);
  glbView.setUint32(8, totalLength, true);
  glbView.setUint32(12, jsonLength, true);
  glbView.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  glbView.setUint32(binHeader, binLength, true);
  glbView.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function transformedPoint(matrix: ArrayLike<number>, x: number, y: number, z: number): [number, number, number] {
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

function assertInstanceSpheresContainVertices(
  prepared: ReturnType<typeof prepareGltfClusterScene>,
  positions: Float32Array,
): void {
  for (const cluster of prepared.clusters) {
    const matrix = cluster.node.worldMatrix;
    for (let offset = cluster.firstIndex; offset < cluster.firstIndex + cluster.indexCount; offset += 1) {
      const vertexIndex = cluster.primitiveClusters.indices[offset]! * 3;
      const point = transformedPoint(
        matrix,
        positions[vertexIndex]!,
        positions[vertexIndex + 1]!,
        positions[vertexIndex + 2]!,
      );
      const [cx, cy, cz] = cluster.center;
      assert.ok(
        Math.hypot(point[0] - cx, point[1] - cy, point[2] - cz) <= cluster.radius + 1e-5,
        'world sphere must contain every transformed primitive vertex',
      );
    }
  }
}

test('instance cluster expansion is bounded before world transform preparation', () => {
  const loaded = parseAnimatedSceneGLB(makeAnimatedSharedMeshGlb());
  const input = { scene: loaded.scene, primitives: loaded.primitives, materials: loaded.materials };
  assert.equal(prepareGltfClusterScene(input, { maxInstanceClusters: 2 }).clusters.length, 2);
  assert.throws(() => prepareGltfClusterScene(input, { maxInstanceClusters: 1 }), /maxInstanceClusters/);
  assert.throws(() => prepareGltfClusterScene(input, { maxInstanceClusters: 0 }), /positive safe integer/);
});

test('clusters a shared imported primitive once and maps bounds to both scene instances', () => {
  const loaded = parseAnimatedSceneGLB(makeAnimatedSharedMeshGlb());
  const sourcePositions = loaded.primitives[0]!.positions.slice();
  const sourceIndices = loaded.primitives[0]!.indices.slice();
  const prepared = prepareGltfClusterScene(loaded, { maxTrianglesPerCluster: 1 });

  assert.equal(prepared.primitives.length, 1, 'one mesh primitive is clustered once');
  assert.equal(prepared.primitives[0]!.sourceTriangleCount, 1);
  assert.equal(prepared.primitives[0]!.material, loaded.materials[0]);
  assert.equal(prepared.primitives[0]!.indices.length, 3);
  assert.equal(prepared.clusters.length, 2, 'one local cluster is instanced twice');
  assert.deepEqual(prepared.clusters.map((cluster) => cluster.commandIndex), [0, 1]);
  assert.deepEqual(prepared.clusters.map((cluster) => cluster.nodeIndex), [1, 2]);
  assert.ok(prepared.clusters.every((cluster) => cluster.primitiveClusters === prepared.primitives[0]));
  assert.ok(prepared.clusters.every((cluster) => cluster.firstIndex === 0 && cluster.indexCount === 3));
  assert.ok(prepared.clusters.every((cluster) => cluster.materialIndex === 0 && cluster.material === loaded.materials[0]));
  assert.equal(prepared.cullInputs[0], prepared.clusters[0]);
  assert.equal(prepared.cullInputs[1], prepared.clusters[1]);

  const animatedInstance = prepared.clusters[0]!;
  const otherInstance = prepared.clusters[1]!;
  assert.ok(animatedInstance.radius >= 0.707106 * 3, 'negative nonuniform parent scale uses a conservative max stretch');
  assert.ok(otherInstance.radius >= 0.707106);
  assertInstanceSpheresContainVertices(prepared, loaded.primitives[0]!.positions);

  const originalIndexBuffer = prepared.primitives[0]!.indices;
  const originalClusterRecords = prepared.clusters;
  const initialAnimatedCenter = [...animatedInstance.center];
  const initialOtherCenter = [...otherInstance.center];
  const mutableInstances = loaded.scene.meshInstances as unknown as Array<{
    meshIndex: number;
    nodeIndex: number;
    node: Node;
  }>;
  mutableInstances[0]!.node = loaded.scene.getNode(2)!;
  mutableInstances[0]!.nodeIndex = 2;
  mutableInstances[0]!.meshIndex = 999;

  loaded.animations[0]!.update(0.5);
  prepared.updateWorldBounds();
  assert.notDeepEqual(Array.from(animatedInstance.center), initialAnimatedCenter);
  assert.deepEqual(Array.from(otherInstance.center), initialOtherCenter);
  assert.equal(animatedInstance.node, loaded.scene.getNode(1));
  assert.equal(animatedInstance.nodeIndex, 1);
  assert.equal(animatedInstance.meshIndex, 0,
    'mutating source instance records must not change the prepared primitive link');
  assertInstanceSpheresContainVertices(prepared, loaded.primitives[0]!.positions);
  assert.equal(prepared.primitives[0]!.indices, originalIndexBuffer, 'sphere updates do not recluster or repack indices');
  assert.equal(prepared.clusters, originalClusterRecords, 'command mapping remains stable');
  assert.deepEqual(loaded.primitives[0]!.positions, sourcePositions);
  assert.deepEqual(loaded.primitives[0]!.indices, sourceIndices);

  loaded.animations[0]!.update(1);
  prepared.updateWorldBounds();
  assertInstanceSpheresContainVertices(prepared, loaded.primitives[0]!.positions);
  loaded.animations[0]!.reset();
  prepared.updateWorldBounds();
  assert.deepEqual(Array.from(animatedInstance.center), initialAnimatedCenter);
  assertInstanceSpheresContainVertices(prepared, loaded.primitives[0]!.positions);
});

class CountingNode extends Node {
  worldMatrixReads = 0;

  override get worldMatrix() {
    this.worldMatrixReads += 1;
    return super.worldMatrix;
  }
}

test('reads and prepares the world transform once per instance when updating many cluster spheres', () => {
  const loaded = parseAnimatedSceneGLB(makeAnimatedSharedMeshGlb());
  const source = loaded.primitives[0]!;
  const positions: number[] = [];
  const indices: number[] = [];
  for (let triangle = 0; triangle < 12; triangle += 1) {
    const x = triangle * 2;
    const base = positions.length / 3;
    positions.push(x, 0, 0, x + 1, 0, 0, x, 1, 0);
    indices.push(base, base + 1, base + 2);
  }
  const node = new CountingNode('counted transform');
  const scene = {
    sceneIndex: 0,
    roots: [node],
    nodes: [node],
    meshInstances: [{ meshIndex: 0, nodeIndex: 0, node }],
    getNode: (index: number) => index === 0 ? node : undefined,
  };
  const prepared = prepareGltfClusterScene({
    ...loaded,
    scene,
    primitives: [{ ...source, positions: new Float32Array(positions), indices: new Uint32Array(indices) }],
  }, { maxTrianglesPerCluster: 1 });

  assert.equal(prepared.clusters.length, 12);
  node.worldMatrixReads = 0;
  prepared.updateWorldBounds();
  assert.equal(node.worldMatrixReads, 1, 'matrix and stretch are prepared once, not once per cluster');
});

test('world-bound updates publish atomically after source instance reorder if a later transform is invalid', () => {
  const loaded = parseAnimatedSceneGLB(makeAnimatedSharedMeshGlb());
  const prepared = prepareGltfClusterScene(loaded, { maxTrianglesPerCluster: 1 });
  const mutableInstances = loaded.scene.meshInstances as unknown as Array<typeof loaded.scene.meshInstances[number]>;
  mutableInstances.reverse();
  const before = prepared.clusters.map((cluster) => ({ center: [...cluster.center], radius: cluster.radius }));
  const laterInstance = loaded.scene.getNode(2)!;
  const projective = laterInstance.localMatrix;
  projective[3] = 0.25;
  laterInstance.setLocalMatrix(projective);

  assert.throws(() => prepared.updateWorldBounds(), /worldMatrix must be affine/);
  assert.deepEqual(
    prepared.clusters.map((cluster) => ({ center: [...cluster.center], radius: cluster.radius })),
    before,
    'a failed refresh must leave all previously published spheres intact',
  );
});

test('validates material links, primitive triangle data, and scene instance links', () => {
  const loaded = parseAnimatedSceneGLB(makeAnimatedSharedMeshGlb());
  const primitive = loaded.primitives[0]!;
  assert.throws(
    () => prepareGltfClusterScene({ ...loaded, materials: [{}] as unknown as typeof loaded.materials }),
    /StaticMaterial contract/,
  );
  assert.throws(
    () => prepareGltfClusterScene({
      ...loaded,
      primitives: [{ ...primitive, materialIndex: 2 }],
    }),
    (error: unknown) => error instanceof GltfClusterSceneError && /materialIndex/.test(error.message),
  );
  assert.throws(
    () => prepareGltfClusterScene({
      ...loaded,
      primitives: [{ ...primitive, indices: new Uint32Array([0, 1, 9]) }],
    }),
    (error: unknown) => error instanceof GltfClusterSceneError && /clustering failed/.test(error.message),
  );
  const malformed = {
    ...loaded,
    scene: {
      ...loaded.scene,
      meshInstances: [{ ...loaded.scene.meshInstances[0]!, nodeIndex: 99 }],
    },
  };
  assert.throws(() => prepareGltfClusterScene(malformed), /invalid mesh\/node reference|disagrees with getNode/);
  assert.throws(() => prepareGltfClusterScene(loaded, { maxTrianglesPerCluster: 0 }), /positive safe integer/);
});
