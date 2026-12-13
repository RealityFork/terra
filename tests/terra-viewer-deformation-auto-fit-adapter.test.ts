import assert from 'node:assert/strict';
import test from 'node:test';
import { Node } from '../src/terra/scene/scene-graph.ts';
import { createViewerMorphAutoFitSceneAdapter } from '../src/terra/viewer/animation/viewer-deformation-auto-fit-adapter.ts';
import type { PreparedGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';
import type { GltfSkinnedMeshInstance, GltfSkinnedPrimitive } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import type { ViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createViewerSkinningAutoFitSceneAdapter } from '../src/terra/viewer/animation/viewer-deformation-auto-fit-adapter.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';

function translation(x: number, y = 0, z = 0): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function initialBounds() {
  return { min: new Float64Array([-2, -2, -2]), max: new Float64Array([2, 2, 2]) };
}

function preparedMorph(): PreparedGltfGpuMorphPrimitive {
  return {
    vertexCount: 2,
    targetCount: 1,
    source: {
      positions: new Float32Array([-1, 0, 0, 1, 0, 0]),
      targets: [{ positionDeltas: new Float32Array([2, 0, 0, 2, 0, 0]) }],
    },
  } as unknown as PreparedGltfGpuMorphPrimitive;
}

test('morph scene adapter reads fresh node transforms and weights; fit changes only on request', () => {
  const node = new Node('morph mesh', translation(10));
  const channel = {
    animationIndex: 0,
    channelIndex: 0,
    samplerIndex: 0,
    nodeIndex: 0,
    meshIndex: 0,
    targetCount: 1,
    startTime: 1,
    duration: 3,
    sample(time: number) { return new Float32Array([time]); },
  };
  const adapter = createViewerMorphAutoFitSceneAdapter([{
    id: 'morph-a',
    node,
    prepared: preparedMorph(),
    initialWeights: new Float32Array([0]),
    weightsChannel: channel,
  }], initialBounds());

  const firstFrame = adapter.updateCurrentFrame(0);
  assert.equal(firstFrame.failOpen, false);
  assert.ok(firstFrame.bounds.min[0]! > 9);
  const initialFit = adapter.fit;
  assert.equal(initialFit.revision, 0);

  node.setLocalMatrix(translation(50));
  const requested = adapter.requestFit(1);
  assert.equal(requested.applied, true);
  assert.equal(requested.fit.revision, 1);
  assert.ok(requested.fit.center[0]! > 50,
    'requestFit refreshes the world matrix and sampled weight before fitting');

  const savedFit = adapter.fit;
  const savedCenter = [...savedFit.center];
  const invalid = adapter.updateCurrentFrame(Number.POSITIVE_INFINITY);
  assert.equal(invalid.failOpen, true);
  const rejected = adapter.requestFit(Number.POSITIVE_INFINITY);
  assert.equal(rejected.applied, false);
  assert.equal(rejected.fit, savedFit);
  assert.deepEqual([...adapter.fit.center], savedCenter);

  const recovered = adapter.resetFit(0.5);
  assert.equal(recovered.applied, true);
  assert.equal(recovered.fit.revision, 2);
});

function skinnedTestScene() {
  const meshNode = new Node('skinned mesh', translation(10));
  const jointNode = new Node('joint');
  const primitive = {
    meshIndex: 4,
    primitiveIndex: 0,
    vertexCount: 2,
    triangleCount: 1,
    positions: new Float32Array([-1, 0, 0, 1, 0, 0]),
    normals: new Float32Array([0, 1, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]),
  } as unknown as GltfSkinnedPrimitive;
  const skin = {
    skinIndex: 2,
    joints: [jointNode],
    jointNodeIndices: [9],
  };
  const instance = {
    skinIndex: 2,
    skin,
    meshIndex: 4,
    nodeIndex: 5,
    node: meshNode,
    primitives: [primitive],
  } as unknown as GltfSkinnedMeshInstance;
  let jointX = 2;
  let failPose = false;
  const pose = {
    skinIndex: 2,
    jointCount: 1,
    update() {
      if (failPose) throw new Error('pose unavailable this frame');
      return translation(jointX);
    },
  } as unknown as ViewerSkinPose;
  return {
    meshNode,
    instance,
    primitive,
    pose,
    setPose(x: number) { jointX = x; },
    failPose(value: boolean) { failPose = value; },
  };
}

test('skinning scene adapter refreshes palette/world matrix and fails open instead of reusing stale pose', () => {
  const scene = skinnedTestScene();
  const adapter = createViewerSkinningAutoFitSceneAdapter([{
    id: 'skin-instance',
    instance: scene.instance,
    primitive: scene.primitive,
    pose: scene.pose,
  }], initialBounds());

  const frame = adapter.updateCurrentFrame();
  assert.equal(frame.failOpen, false);
  assert.ok(frame.bounds.min[0]! > 8);

  scene.meshNode.setLocalMatrix(translation(100));
  scene.setPose(-5);
  const fitted = adapter.resetFit();
  assert.equal(fitted.applied, true);
  assert.equal(fitted.fit.revision, 1);
  assert.ok(fitted.fit.center[0]! > 90,
    'resetFit recomputes both the palette and world transform before fitting');

  const stableFit = adapter.fit;
  const stableCenter = [...stableFit.center];
  scene.failPose(true);
  const badFrame = adapter.updateCurrentFrame();
  assert.equal(badFrame.failOpen, true);
  const badFit = adapter.requestFit();
  assert.equal(badFit.applied, false);
  assert.equal(badFit.fit, stableFit);
  assert.deepEqual([...adapter.fit.center], stableCenter);

  scene.failPose(false);
  scene.setPose(4);
  const recovered = adapter.requestFit();
  assert.equal(recovered.applied, true);
  assert.equal(recovered.fit.revision, 2);
});

test('scene adapters fail open when construction-time prepared inputs do not match the scene', () => {
  const scene = skinnedTestScene();
  const wrongPose = { ...scene.pose, skinIndex: 99 } as unknown as ViewerSkinPose;
  assert.throws(() => createViewerSkinningAutoFitSceneAdapter([{
    id: 'wrong',
    instance: scene.instance,
    primitive: scene.primitive,
    pose: wrongPose,
  }], initialBounds()), /pose does not match/);
});

test('skinning scene adapter rejects a registered pose from another mesh node with matching skin metadata', () => {
  const joint = new Node('shared joint');
  const meshA = new Node('mesh A');
  const meshB = new Node('mesh B');
  const skin = {
    skinIndex: 2,
    joints: [joint],
    jointNodeIndices: [9],
    inverseBindMatrices: [new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    ])],
  };
  const pose = createViewerSkinPose(skin as never, meshA);
  const scene = skinnedTestScene();
  const mismatchedInstance = {
    ...scene.instance,
    node: meshB,
    skin,
  } as unknown as GltfSkinnedMeshInstance;
  assert.throws(() => createViewerSkinningAutoFitSceneAdapter([{
    id: 'same-skin-index-wrong-node',
    instance: mismatchedInstance,
    primitive: scene.primitive,
    pose,
  }], initialBounds()), /another skin or mesh node/);
});

test('skinning scene adapter snapshots entry order and length at construction', () => {
  const scene = skinnedTestScene();
  const entry = {
    id: 'stable-entry',
    instance: scene.instance,
    primitive: scene.primitive,
    pose: scene.pose,
  };
  const entries = [entry];
  const adapter = createViewerSkinningAutoFitSceneAdapter(entries, initialBounds());

  entries[0] = { ...entry, pose: { ...scene.pose, skinIndex: 99 } as unknown as ViewerSkinPose };
  entries.push({ ...entry, id: 'unexpected-appended-entry' });
  const frame = adapter.updateCurrentFrame();
  assert.equal(frame.failOpen, false);
  assert.ok(frame.bounds.min[0]! > 8,
    'the captured updater, pose, and node mapping remains stable after caller array mutation');
});
