import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4 } from '../src/math.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';

function closeMatrix(actual: ArrayLike<number>, expected: ArrayLike<number>): void {
  assert.equal(actual.length, 16);
  for (let i = 0; i < 16; i += 1) {
    assert.ok(Math.abs(actual[i]! - expected[i]!) < 1e-5, `matrix value ${i}: ${actual[i]} !== ${expected[i]}`);
  }
}

test('composes glTF TRS and parent transforms in column-major T * R * S order', () => {
  const scene = importGltfScene({
    nodes: [
      { name: 'root', translation: [5, 0, 0], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2], scale: [2, 3, 1], children: [1] },
      { name: 'mesh node', translation: [1, 0, 0], mesh: 0 },
    ],
    meshes: [{}],
    scenes: [{ nodes: [0] }],
  });

  const root = scene.getNode(0)!;
  const child = scene.getNode(1)!;
  const expected = mat4.create();
  expected.set([
    0, 2, 0, 0,
    -3, 0, 0, 0,
    0, 0, 1, 0,
    5, 2, 0, 1,
  ]);
  closeMatrix(child.worldMatrix, expected);
  assert.equal(scene.roots[0], root);
  assert.equal(scene.meshInstances.length, 1);
  assert.equal(scene.meshInstances[0]!.node, child);
});

test('one mesh referenced by multiple nodes creates separate node instances', () => {
  const scene = importGltfScene({
    nodes: [
      { name: 'left', mesh: 0, translation: [-2, 0, 0] },
      { name: 'right', mesh: 0, translation: [2, 0, 0] },
    ],
    meshes: [{}],
    scenes: [{ nodes: [0, 1] }],
  });

  assert.equal(scene.meshInstances.length, 2);
  assert.deepEqual(scene.meshInstances.map(({ meshIndex, nodeIndex }) => [meshIndex, nodeIndex]), [[0, 0], [0, 1]]);
  assert.notEqual(scene.meshInstances[0]!.node, scene.meshInstances[1]!.node);
  assert.equal(scene.meshInstances[0]!.node, scene.getNode(0));
  assert.equal(scene.meshInstances[1]!.node, scene.getNode(1));
  assert.equal(scene.meshInstances[0]!.node.worldMatrix[12], -2);
  assert.equal(scene.meshInstances[1]!.node.worldMatrix[12], 2);
});

test('selects the default scene, supports multiple roots, and can import a different scene', () => {
  const document = {
    nodes: [
      { name: 'first root', translation: [1, 0, 0] },
      { name: 'second root', translation: [2, 0, 0] },
      { name: 'other scene', translation: [9, 0, 0] },
    ],
    scenes: [
      { name: 'two roots', nodes: [0, 1] },
      { name: 'one root', nodes: [2] },
    ],
    scene: 0,
  };

  const defaultScene = importGltfScene(document);
  assert.equal(defaultScene.sceneIndex, 0);
  assert.equal(defaultScene.roots.length, 2);
  assert.equal(defaultScene.nodes.length, 2);
  assert.equal(defaultScene.getNode(2), undefined);

  const otherScene = importGltfScene(document, 1);
  assert.equal(otherScene.sceneIndex, 1);
  assert.equal(otherScene.roots.length, 1);
  assert.equal(otherScene.getNode(2)!.worldMatrix[12], 9);
});

test('infers graph roots when scenes are omitted and selects the only scene by default', () => {
  const inferred = importGltfScene({ nodes: [{ children: [1] }, {}, {}] });
  assert.equal(inferred.sceneIndex, null);
  assert.deepEqual(inferred.roots.map((node) => node.name), ['', '']);
  assert.equal(inferred.nodes.length, 3);

  const soleScene = importGltfScene({ nodes: [{}], scenes: [{ nodes: [0] }] });
  assert.equal(soleScene.sceneIndex, 0);
});

test('rejects ambiguous or invalid scene selections and malformed hierarchy indices', () => {
  const multipleScenes = { nodes: [{}], scenes: [{ nodes: [0] }, { nodes: [0] }] };
  assert.throws(() => importGltfScene(multipleScenes), /select a scene index/);
  assert.throws(() => importGltfScene(multipleScenes, 2), /scene: index/);
  assert.throws(() => importGltfScene({ nodes: [{}], scenes: [{ nodes: [3] }] }), /scenes\[0\]\.nodes\[0\]/);
  assert.throws(() => importGltfScene({ nodes: [{ children: [1] }, {}], scenes: [{ nodes: [1] }] }), /scene roots must not have a parent/);
  assert.throws(() => importGltfScene({ nodes: [{ children: [4] }] }), /children\[0\].*index/);
  assert.throws(() => importGltfScene({ nodes: [{ mesh: 1 }], meshes: [{}] }), /nodes\[0\]\.mesh/);
});

test('rejects cycles, multiple parents, invalid transforms, skinning, and morph targets', () => {
  assert.throws(
    () => importGltfScene({ nodes: [{ children: [1] }, { children: [0] }], scenes: [{ nodes: [0] }] }),
    /cycle/,
  );
  assert.throws(
    () => importGltfScene({ nodes: [{ children: [2] }, { children: [2] }, {}], scenes: [{ nodes: [0, 1] }] }),
    /only one parent/,
  );
  assert.throws(
    () => importGltfScene({ nodes: [{ matrix: [...mat4.create()], translation: [0, 0, 0] }] }),
    /mutually exclusive/,
  );
  assert.throws(() => importGltfScene({ nodes: [{ rotation: [0, 0, 0, 2] }] }), /unit quaternion/);
  assert.throws(() => importGltfScene({ nodes: [{ scale: [1, Number.NaN, 1] }] }), /finite Float32/);
  assert.throws(() => importGltfScene({ nodes: [{ skin: 0 }], skins: [{}] }), /skinning is not supported/);
  assert.throws(() => importGltfScene({ nodes: [{ weights: [0.5] }] }), /morph weights are not supported/);
  assert.throws(() => importGltfScene({ nodes: [], meshes: [{ primitives: [{ targets: [{}] }] }] }), /morph targets/);
});

test('rejects required extensions it cannot apply while preserving ordinary core scene import', () => {
  const core = importGltfScene({ nodes: [{ mesh: 0 }], meshes: [{}], scenes: [{ nodes: [0] }] });
  assert.equal(core.meshInstances.length, 1);

  assert.throws(() => importGltfScene({
    extensionsUsed: ['EXT_mesh_gpu_instancing'],
    extensionsRequired: ['EXT_mesh_gpu_instancing'],
    nodes: [{
      mesh: 0,
      extensions: { EXT_mesh_gpu_instancing: { attributes: { TRANSLATION: 0 } } },
    }],
    meshes: [{ primitives: [{}] }],
    scenes: [{ nodes: [0] }],
  }), /required extensions are unsupported: EXT_mesh_gpu_instancing/);
  assert.throws(() => importGltfScene({ extensionsRequired: [] }), /must contain at least one extension/);

  assert.throws(() => importGltfScene({
    extensionsUsed: ['EXT_mesh_gpu_instancing'],
    nodes: [{
      mesh: 0,
      extensions: { EXT_mesh_gpu_instancing: { attributes: { TRANSLATION: 0 } } },
    }],
    meshes: [{ primitives: [{}] }],
    scenes: [{ nodes: [0] }],
  }), /mesh instancing is unsupported by importGltfScene/);
});

test('nodes is a compact list ordered by glTF index and getNode handles sparse selections', () => {
  const scene = importGltfScene({
    nodes: [{ name: 'not selected' }, {}, { name: 'selected root' }],
    scenes: [{ nodes: [2] }],
  });

  assert.equal(scene.nodes.length, 1);
  assert.equal(scene.nodes[0]!.name, 'selected root');
  assert.equal(scene.getNode(2), scene.nodes[0]);
  assert.equal(scene.getNode(0), undefined);
});
