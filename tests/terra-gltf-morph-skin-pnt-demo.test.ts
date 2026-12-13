import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { skinMorphPntAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';

function makeController() {
  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  return { prepared, controller };
}

test('demo GLB drives paired morph and skin poses for both supported clips', () => {
  const { prepared, controller } = makeController();
  assert.equal(controller.clipCount, 3);
  let changedAcrossTime = false;
  for (const clip of [0, 1]) {
    controller.selectClip(clip);
    let previous: Float32Array | undefined;
    for (const time of [0, 0.25, 0.5, 0.75, 1]) {
      const pose = controller.sample(time);
      assert.equal(pose.animationIndex, clip);
      const cpu = skinMorphPntAttributesCpu(prepared, pose.weights, pose.jointMatrices);
      assert.ok(Array.from(cpu.positions).every(Number.isFinite));
      if (previous && !previous.every((value, index) => value === cpu.positions[index])) {
        changedAcrossTime = true;
      }
      previous = cpu.positions;
    }
    const reset = controller.reset();
    assert.equal(reset.timeSeconds, 0);
    assert.equal(reset.animationIndex, clip);
  }
  assert.ok(changedAcrossTime, 'the generated clips must visibly deform the mesh over time');
  controller.dispose();
});

test('demo singular clip reports unsupported pose and leaves controller recoverable', () => {
  const { controller } = makeController();
  controller.selectClip(2);
  assert.throws(() => controller.sample(0.5), /singular|ill-conditioned|negative/i);
  const recovered = controller.reset();
  assert.equal(recovered.timeSeconds, 0);
  assert.equal(recovered.animationIndex, 2);
  controller.selectClip(0);
  assert.doesNotThrow(() => controller.sample(0.5));
  controller.dispose();
});
