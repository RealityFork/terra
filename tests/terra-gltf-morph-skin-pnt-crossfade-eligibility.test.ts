import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfMorphSkinPntCrossfadeController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-crossfade.ts';
import { findGltfMorphSkinPntCrossfadeCompatibleClips } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-crossfade-eligibility.ts';

test('actual animated GLB offers only compatible, endpoint-valid clips for opt-in cross-fade', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  });
  const controllers = [0, 1].map(() => createGltfMorphSkinPntCrossfadeController(glb, prepared));
  try {
    const result = findGltfMorphSkinPntCrossfadeCompatibleClips(glb, [prepared, prepared], controllers);
    assert.deepEqual(result.compatibleClipIndices, [0, 1]);
    assert.equal(result.rejected.length, 1);
    assert.equal(result.rejected[0]!.animationIndex, 2);
    assert.match(result.rejected[0]!.reason, /joint|parity|pose|finite/i);
    const midpointPoses = [];
    for (const controller of controllers) {
      assert.equal(controller.activeAnimationIndex, 0);
      controller.transitionTo(1, 0, 0.5);
      const midpoint = controller.sample(0.25);
      midpointPoses.push(midpoint);
      assert.equal(midpoint.frameTimeSeconds, 0.25);
      assert.equal(midpoint.toAnimationIndex, 1);
      assert.equal(midpoint.blendWeight, 0.5);
      const reset = controller.reset(0);
      assert.equal(reset.toAnimationIndex, 1);
      assert.equal(reset.blendWeight, 1);
    }
    assert.deepEqual(Array.from(midpointPoses[0]!.weights), Array.from(midpointPoses[1]!.weights));
    assert.deepEqual(Array.from(midpointPoses[0]!.jointMatrices), Array.from(midpointPoses[1]!.jointMatrices));
  } finally {
    for (const controller of controllers) controller.dispose();
  }
});

test('eligibility fails closed when per-instance controllers do not match prepared draws', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  assert.throws(
    () => findGltfMorphSkinPntCrossfadeCompatibleClips(glb, [prepared], []),
    /matching prepared primitives and controllers/,
  );
});

test('eligibility samples the real terminal key on a nonzero, long clip interval', () => {
  const glb = buildMorphSkinPntAnimatedGlb({
    normalMap: true,
    startTime: 2,
    durationSeconds: 4,
    singularEndpointOnly: true,
  });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntCrossfadeController(glb, prepared);
  try {
    const result = findGltfMorphSkinPntCrossfadeCompatibleClips(glb, [prepared], [controller]);
    assert.deepEqual(result.compatibleClipIndices, [0, 1]);
    assert.equal(result.rejected[0]!.animationIndex, 2);
    assert.match(result.rejected[0]!.reason, /singular|parity|scale/i);
  } finally {
    controller.dispose();
  }
});
