import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';

/** Viewer advances absolute elapsed time and uses loop:true for the matching ordinary animation clip. */
test('combined morph and skin pose wraps weights and joint palette together after clip duration', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  try {
    controller.selectClip(0);
    const withinFirstLoop = controller.sampleLooped(0.25);
    const samePoseNextLoop = controller.sampleLooped(1.25);
    assert.equal(samePoseNextLoop.animationIndex, withinFirstLoop.animationIndex);
    assert.deepEqual([...samePoseNextLoop.weights], [...withinFirstLoop.weights]);
    assert.deepEqual([...samePoseNextLoop.jointMatrices], [...withinFirstLoop.jointMatrices]);
  } finally {
    controller.dispose();
  }
});
