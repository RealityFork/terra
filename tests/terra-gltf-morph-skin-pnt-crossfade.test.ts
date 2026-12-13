import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  createGltfMorphSkinPntCrossfadeController,
  GltfMorphSkinPntCrossfadeError,
  slerpGltfQuaternion,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-crossfade.ts';

function setup(options: Parameters<typeof buildMorphSkinPntAnimatedGlb>[0] = {}) {
  const glb = buildMorphSkinPntAnimatedGlb(options);
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  return { glb, prepared, controller: createGltfMorphSkinPntCrossfadeController(glb, prepared) };
}

function close(actual: number, expected: number, tolerance = 2e-5): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${actual} ≈ ${expected}`);
}

test('quaternion slerp follows shortest arc, normalizes, and handles equivalent signs', () => {
  const midpoint = slerpGltfQuaternion([0, 0, 0, 1], [0, 0, 1, 0], 0.5);
  close(midpoint[2]!, Math.SQRT1_2); // halfway from identity to a 180° Z rotation is 90°.
  const norm = Math.hypot(...midpoint);
  close(norm, 1);
  const same = slerpGltfQuaternion([0, 0, 0, 1], [0, 0, 0, -1], 0.5);
  close(same[3]!, 1);
  close(same[2]!, 0);
  assert.throws(() => slerpGltfQuaternion([0, 0, 0, 0], [0, 0, 0, 1], 0.5), /zero or non-finite/);
  assert.throws(() => slerpGltfQuaternion([0, 0, 0, 1], [0, 0, 0, 1], 2), /in \[0, 1\]/);
});

test('cross-fade blends actual GLB weights and local TRS before recomputing the skin palette', () => {
  const { controller } = setup();
  const initial = controller.selectClip(0, 0);
  assert.deepEqual(Array.from(initial.weights), [0, 0]);
  controller.transitionTo(1, 0, 1);
  const middle = controller.sample(0.5);
  assert.equal(middle.frameTimeSeconds, 0.5);
  assert.equal(middle.fromAnimationIndex, 0);
  assert.equal(middle.toAnimationIndex, 1);
  close(middle.blendWeight, 0.5);
  close(middle.weights[0]!, 0.3125);
  close(middle.weights[1]!, 0.3125);
  // This fixture's two clips place joint 1 at +0.2 and -0.1 at their midpoints.
  close(middle.jointMatrices[12]!, 0.05);
  // The second clip stays unrotated, so the cross-fade angle is 22.5°; scale is (1.025, .975, 1).
  close(middle.jointMatrices[0]!, Math.cos(22.5 * Math.PI / 180) * 1.025);
  close(middle.jointMatrices[1]!, Math.sin(22.5 * Math.PI / 180) * 1.025);
  close(middle.jointMatrices[4]!, -Math.sin(22.5 * Math.PI / 180) * 0.975);
  close(middle.jointMatrices[5]!, Math.cos(22.5 * Math.PI / 180) * 0.975);
  const end = controller.sample(1);
  assert.equal(end.blendWeight, 1);
  assert.equal(controller.activeAnimationIndex, 1);
  assert.deepEqual(Array.from(end.weights), [0.25, 0.75]);
  controller.dispose();
});

test('interrupted transition starts from the last visible blended pose without a jump', () => {
  const { controller } = setup();
  controller.selectClip(0, 0);
  controller.transitionTo(1, 0, 1);
  const visible = controller.sample(0.4);
  const frozenWeights = Array.from(visible.weights);
  const frozenMatrices = Array.from(visible.jointMatrices);
  controller.transitionTo(0, 0.4, 0.8);
  const atInterrupt = controller.sample(0.4);
  assert.equal(atInterrupt.blendWeight, 0);
  for (let i = 0; i < frozenWeights.length; i += 1) close(atInterrupt.weights[i]!, frozenWeights[i]!, 1e-6);
  for (let i = 0; i < frozenMatrices.length; i += 1) close(atInterrupt.jointMatrices[i]!, frozenMatrices[i]!, 1e-6);
  const halfway = controller.sample(0.8);
  assert.equal(halfway.fromAnimationIndex, 1);
  assert.equal(halfway.toAnimationIndex, 0);
  close(halfway.blendWeight, 0.5);
  const completed = controller.sample(1.2);
  close(completed.blendWeight, 1);
  assert.equal(controller.activeAnimationIndex, 0);
  controller.dispose();
});

test('late interrupt freezes the last displayed pose instead of evaluating missed transition time', () => {
  const { controller } = setup();
  controller.selectClip(0, 0);
  controller.transitionTo(1, 0, 1);
  const displayed = controller.sample(0.4);
  const displayedWeights = Array.from(displayed.weights);
  const displayedMatrices = Array.from(displayed.jointMatrices);

  const reference = setup().controller;
  reference.selectClip(0, 0);
  reference.transitionTo(1, 0, 1);
  const missedTimePose = reference.sample(0.8);
  assert.notDeepEqual(Array.from(missedTimePose.weights), displayedWeights);

  // Input/event arrives at .8 although the last rendered sample was .4.
  controller.transitionTo(0, 0.8, 1);
  const interruptionFrame = controller.sample(0.8);
  for (let i = 0; i < displayedWeights.length; i += 1) {
    close(interruptionFrame.weights[i]!, displayedWeights[i]!, 1e-6);
  }
  for (let i = 0; i < displayedMatrices.length; i += 1) {
    close(interruptionFrame.jointMatrices[i]!, displayedMatrices[i]!, 1e-6);
  }
  controller.dispose();
  reference.dispose();
});

test('immediate clip selection and reset cancel transitions and establish a new frame-time origin', () => {
  const { controller } = setup();
  controller.selectClip(0, 10);
  controller.transitionTo(1, 10, 2);
  controller.sample(10.5);
  const reset = controller.reset(0);
  assert.equal(reset.frameTimeSeconds, 0);
  assert.equal(reset.toAnimationIndex, 1);
  assert.equal(reset.blendWeight, 1);
  assert.deepEqual(Array.from(reset.weights), [0, 0]);
  const switched = controller.selectClip(0, 0);
  assert.equal(switched.fromAnimationIndex, 0);
  assert.equal(switched.toAnimationIndex, 0);
  assert.throws(() => controller.sample(-0.01), /monotonic/);
  controller.dispose();
});

test('snapshot and duration limits reject work before transition mutation; unsupported singular pose fails closed', () => {
  const { glb, prepared } = setup();
  assert.throws(() => createGltfMorphSkinPntCrossfadeController(glb, prepared, { maxSnapshotBytes: 1 }), /exceeds maxSnapshotBytes/);
  const { controller } = setup();
  controller.selectClip(0);
  assert.throws(() => controller.transitionTo(1, 0, 31), /maxTransitionSeconds/);
  assert.equal(controller.activeAnimationIndex, 0);
  controller.transitionTo(2, 0, 1);
  assert.throws(() => controller.sample(0.5), GltfMorphSkinPntCrossfadeError);
  // Failure leaves transition state and last published pose recoverable.
  const reset = controller.reset(0);
  assert.equal(reset.toAnimationIndex, 2);
  controller.dispose();
});

test('controller rejects SharedArrayBuffer-backed GLB and use after dispose', () => {
  const { glb, prepared } = setup();
  if (typeof SharedArrayBuffer !== 'undefined') {
    const shared = new SharedArrayBuffer(glb.byteLength);
    new Uint8Array(shared).set(glb);
    assert.throws(
      () => createGltfMorphSkinPntCrossfadeController(new Uint8Array(shared), prepared),
      /SharedArrayBuffer-backed GLB input is unsupported/,
    );
  }
  const { controller } = setup();
  controller.selectClip(0);
  controller.dispose();
  assert.throws(() => controller.sample(0), /disposed/);
});
