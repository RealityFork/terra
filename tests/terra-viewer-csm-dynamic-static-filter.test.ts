import assert from 'node:assert/strict';
import test from 'node:test';
import { Node } from '../src/terra/scene/scene-graph.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import type { StaticMaterial, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { prepareViewerCsmCasters } from '../src/terra/viewer/lighting/viewer-csm-casters.ts';
import { filterViewerCsmStaticCastersForDynamicScene } from '../src/terra/viewer/lighting/viewer-csm-dynamic-static-filter.ts';

const identity = new Float32Array([
  1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1,
]);

function primitive(meshIndex: number): StaticPrimitive {
  return {
    meshIndex,
    primitiveIndex: 0,
    mode: 4,
    positions: new Float32Array([
      meshIndex * 10, 0, 0,
      meshIndex * 10 + 1, 0, 0,
      meshIndex * 10, 1, 0,
    ]),
    normals: null,
    indices: new Uint32Array([0, 1, 2]),
    attributes: {},
  };
}

function sourceScene(): StaticSceneGLB {
  const meshIndices = [0, 1, 2, 3, 4];
  return {
    scene: {
      sceneIndex: 0,
      roots: [],
      nodes: [],
      meshInstances: [
        { meshIndex: 0, nodeIndex: 0, node: new Node('dynamic skin', identity) },
        { meshIndex: 0, nodeIndex: 6, node: new Node('shared static mesh', identity) },
        { meshIndex: 1, nodeIndex: 1, node: new Node('static', identity) },
        { meshIndex: 2, nodeIndex: 2, node: new Node('animated root', identity) },
        { meshIndex: 3, nodeIndex: 3, node: new Node('animated child', identity) },
        { meshIndex: 4, nodeIndex: 4, node: new Node('joint mesh', identity) },
      ],
      getNode: () => undefined,
    },
    primitives: meshIndices.map(primitive),
    materials: [] as StaticMaterial[],
  };
}

test('dynamic caster filtering excludes current PNT mesh, all animated descendants and skinned/joint nodes', () => {
  const result = filterViewerCsmStaticCastersForDynamicScene(sourceScene(), {
    nodes: [
      { mesh: 0, skin: 0 },
      { mesh: 1 },
      { mesh: 2, children: [3] },
      { mesh: 3 },
      { mesh: 4 },
      {},
      { mesh: 0 },
    ],
    skins: [{ joints: [4] }],
    animations: [{ channels: [{ target: { node: 2, path: 'translation' } }] }],
  }, [0]);

  assert.deepEqual(result.omittedMeshIndices, [0, 2, 3, 4]);
  assert.deepEqual(result.scene.primitives.map(item => item.meshIndex), [1]);
  const prepared = prepareViewerCsmCasters(result.scene);
  assert.equal(prepared.casterCount, 1);
  assert.deepEqual([...prepared.positions], [10, 0, 0, 11, 0, 0, 10, 1, 0]);
});

test('invalid animation node references fail closed instead of reusing stale static geometry', () => {
  assert.throws(() => filterViewerCsmStaticCastersForDynamicScene(sourceScene(), {
    nodes: [{ mesh: 0 }],
    skins: [],
    animations: [{ channels: [{ target: { node: 5, path: 'translation' } }] }],
  }, [0]), /outside nodes\[\]/);
});

test('malformed animation channel metadata rejects the static caster candidate', () => {
  assert.throws(() => filterViewerCsmStaticCastersForDynamicScene(sourceScene(), {
    nodes: [{ mesh: 0 }],
    skins: [],
    animations: [{ channels: [{}] }],
  }, [0]), /target must be an object/);
});
