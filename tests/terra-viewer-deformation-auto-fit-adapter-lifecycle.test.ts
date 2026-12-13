import assert from 'node:assert/strict';
import test from 'node:test';
import { Node } from '../src/terra/scene/scene-graph.ts';
import {
  createViewerSkinningAutoFitSceneAdapter,
  type ViewerSkinningAutoFitSceneEntry,
} from '../src/terra/viewer/animation/viewer-deformation-auto-fit-adapter.ts';
import type { GltfSkinnedMeshInstance, GltfSkinnedPrimitive } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import type { ViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';

function translation(x: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, 0, 0, 1,
  ]);
}

function sceneEntry(id: string, x: number): ViewerSkinningAutoFitSceneEntry {
  const node = new Node(id + ' mesh', translation(x));
  const joint = new Node(id + ' joint');
  const primitive = {
    meshIndex: 0,
    primitiveIndex: 0,
    vertexCount: 3,
    triangleCount: 1,
    positions: new Float32Array([-1, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2]),
    jointIndices0: new Uint32Array(12),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
  } as unknown as GltfSkinnedPrimitive;
  const skin = { skinIndex: 0, joints: [joint], jointNodeIndices: [0] };
  const instance = {
    skinIndex: 0,
    skin,
    meshIndex: 0,
    nodeIndex: 0,
    node,
    primitives: [primitive],
  } as unknown as GltfSkinnedMeshInstance;
  const pose = {
    skinIndex: 0,
    jointCount: 1,
    update() { return new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]); },
  } as unknown as ViewerSkinPose;
  return { id, instance, primitive, pose };
}

function initialBounds() {
  return { min: new Float64Array([-200, -20, -20]), max: new Float64Array([200, 20, 20]) };
}

test('skinning adapter snapshots its entry mapping instead of pairing old bounds with replaced entries', () => {
  const entries: ViewerSkinningAutoFitSceneEntry[] = [sceneEntry('original', 10)];
  const adapter = createViewerSkinningAutoFitSceneAdapter(entries, initialBounds());
  const before = adapter.updateCurrentFrame();
  assert.equal(before.failOpen, false);
  const beforeMinX = before.bounds.min[0];

  entries[0] = sceneEntry('replacement', 100);
  const after = adapter.updateCurrentFrame();
  assert.equal(after.failOpen, false);
  assert.equal(after.bounds.min[0], beforeMinX);
});

test('appending to the caller entry array cannot cause an out-of-range frame input crash', () => {
  const entries: ViewerSkinningAutoFitSceneEntry[] = [sceneEntry('original', 10)];
  const adapter = createViewerSkinningAutoFitSceneAdapter(entries, initialBounds());
  entries.push(sceneEntry('appended', 100));
  assert.doesNotThrow(() => adapter.updateCurrentFrame());
  assert.equal(adapter.frame.failOpen, false);
});
