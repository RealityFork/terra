import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import {
  createGltfMorphSkinPntSceneController,
  GltfMorphSkinPntAnimationError,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { mapLoopedGltfAnimationTime } from '../src/terra/gltf/animation/gltf-animation.ts';
import {
  createGltfGpuMorphSkinPntPoseValidator,
  estimateGltfGpuMorphSkinPntPoseValidatorWorkingBytes,
  validateGltfGpuMorphSkinPntPose,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';

function setup() {
  const glb = buildMorphSkinPntAnimatedGlb();
  const parsed = parseGLB(glb);
  assert.ok(parsed.bin);
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  return { glb, prepared, controller: createGltfMorphSkinPntSceneController(glb, prepared) };
}
function close(actual: number, expected: number, tolerance = 1e-5): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${actual} ≈ ${expected}`);
}

test('loop mapper wraps elapsed playback across the clip key interval, including nonzero starts', () => {
  assert.equal(mapLoopedGltfAnimationTime(1.25, 0, 1), 0.25);
  assert.equal(mapLoopedGltfAnimationTime(1.25, 0.25, 1.25), 0.5);
  assert.equal(mapLoopedGltfAnimationTime(0, 0.25, 1.25), 0.25);
});

test('generated morph+skin GLB wraps weights and joint pose together for looping elapsed time', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  try {
    controller.selectClip(0);
    const withinFirstLoop = controller.sampleLooped(0.25);
    const samePoseNextLoop = controller.sampleLooped(1.25);
    assert.equal(samePoseNextLoop.timeSeconds, withinFirstLoop.timeSeconds);
    assert.deepEqual([...samePoseNextLoop.weights], [...withinFirstLoop.weights]);
    assert.deepEqual([...samePoseNextLoop.jointMatrices], [...withinFirstLoop.jointMatrices]);
  } finally {
    controller.dispose();
  }
});

test('generated GLB uses the union of weights and TRS key ranges for looping', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true, transformStartTime: 0, weightStartTime: 2 });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  try {
    controller.selectClip(0);
    assert.equal(controller.loopSourceTime(2.5), 2.5);
    const weightRangePose = controller.sampleLooped(2.5);
    assert.deepEqual([...weightRangePose.weights], [0.5, 0.25]);
    close(weightRangePose.jointMatrices[12]!, 0.4);

    assert.equal(controller.loopSourceTime(3.5), 0.5);
    const wrappedPose = controller.sampleLooped(3.5);
    assert.deepEqual([...wrappedPose.weights], [0, 0]);
    close(wrappedPose.jointMatrices[12]!, 0.2);
  } finally {
    controller.dispose();
  }
});

test('generated GLB with a nonzero first key uses the same elapsed loop mapping', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true, startTime: 0.25 });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  try {
    const start = controller.selectClip(0);
    assert.equal(start.timeSeconds, 0.25);
    const expected = controller.sample(0.5);
    const firstLoop = controller.sampleLooped(0.25);
    const wrapped = controller.sampleLooped(1.25);
    assert.equal(firstLoop.timeSeconds, 0.5);
    assert.equal(wrapped.timeSeconds, 0.5);
    assert.deepEqual([...firstLoop.weights], [...expected.weights]);
    assert.deepEqual([...wrapped.weights], [...expected.weights]);
    assert.deepEqual([...firstLoop.jointMatrices], [...expected.jointMatrices]);
    assert.deepEqual([...wrapped.jointMatrices], [...expected.jointMatrices]);
  } finally {
    controller.dispose();
  }
});

test('same timestamp samples morph weights and joint TRS into one validated pose', () => {
  const { controller } = setup();
  assert.equal(controller.clipCount, 3);
  assert.equal(controller.activeAnimationIndex, undefined);
  assert.throws(() => controller.sample(0), /select a clip first/);
  const start = controller.selectClip(0);
  assert.equal(start.targetCount, 2);
  assert.deepEqual(Array.from(start.weights), [0, 0]);
  close(start.jointMatrices[12]!, 0);
  const middle = controller.sample(0.5);
  assert.equal(middle.animationIndex, 0);
  assert.equal(middle.timeSeconds, 0.5);
  close(middle.weights[0]!, 0.5);
  close(middle.weights[1]!, 0.25);
  close(middle.jointMatrices[12]!, 0.2);
  close(middle.jointMatrices[0]!, Math.SQRT1_2 * 1.1);
  close(middle.jointMatrices[1]!, Math.SQRT1_2 * 1.1);
  close(middle.jointMatrices[4]!, -Math.SQRT1_2 * 0.9);
  close(middle.jointMatrices[5]!, Math.SQRT1_2 * 0.9);
  controller.dispose();
});

test('weighted clips blend their independently timed morph weights and skin joints', () => {
  const { controller } = setup();
  try {
    controller.selectClip(0);
    const from = controller.sample(0.5);
    controller.selectClip(1);
    const to = controller.sample(0.25);

    const weighted = controller.sampleLayers([
      { clipIndex: 0, elapsedSeconds: 1.5, weight: 0.25, loop: true },
      { clipIndex: 1, elapsedSeconds: 0.25, weight: 0.75 },
    ]);
    close(weighted.jointMatrices[12]!, from.jointMatrices[12]! * 0.25 + to.jointMatrices[12]! * 0.75);
    for (const [i, weight] of weighted.weights.entries()) {
      close(weight, from.weights[i]! * 0.25 + to.weights[i]! * 0.75);
    }
    assert.equal(controller.activeAnimationIndex, 1);
    const prior = controller.getNode(1)!.localMatrix;
    assert.throws(() => controller.sampleLayers([{ clipIndex: 33, elapsedSeconds: 0, weight: 1 }]), /unknown clip index/);
    assert.deepEqual(controller.getNode(1)!.localMatrix, prior);
    assert.deepEqual(controller.sample(0.25), to);
  } finally {
    controller.dispose();
  }
});

test('clip switch and reset apply the selected clip from base TRS without pose carry-over', () => {
  const { controller } = setup();
  controller.selectClip(0);
  const firstEnd = controller.sample(1);
  close(firstEnd.weights[0]!, 1);
  close(firstEnd.jointMatrices[12]!, 0.4);
  const secondStart = controller.selectClip(1);
  assert.equal(secondStart.animationIndex, 1);
  assert.deepEqual(Array.from(secondStart.weights), [0, 0]);
  close(secondStart.jointMatrices[12]!, 0);
  close(secondStart.jointMatrices[0]!, 1);
  close(secondStart.jointMatrices[5]!, 1);
  const secondEnd = controller.sample(1);
  close(secondEnd.weights[0]!, 0.25);
  close(secondEnd.weights[1]!, 0.75);
  close(secondEnd.jointMatrices[12]!, -0.2);
  const reset = controller.reset();
  assert.equal(reset.timeSeconds, 0);
  assert.deepEqual(Array.from(reset.weights), [0, 0]);
  close(reset.jointMatrices[12]!, 0);
  controller.dispose();
});

test('invalid joint pose rolls back atomically and disposal restores base transforms', () => {
  const { controller } = setup();
  controller.selectClip(1);
  const node = controller.getNode(1)!;
  const base = Array.from(node.localMatrix);
  controller.selectClip(2);
  const atStart = Array.from(node.localMatrix);
  assert.deepEqual(atStart, base);
  assert.throws(() => controller.sample(0.5), GltfMorphSkinPntAnimationError);
  assert.deepEqual(Array.from(node.localMatrix), atStart);
  const reset = controller.reset();
  assert.equal(reset.timeSeconds, 0);
  controller.dispose();
  assert.deepEqual(Array.from(node.localMatrix), base);
  controller.dispose();
  assert.throws(() => controller.sample(0), /disposed/);
  assert.throws(() => controller.getNode(1), /disposed/);
});

test('controller owns one compact influence snapshot and ignores later source mutation', () => {
  const { controller, prepared } = setup();
  controller.selectClip(0);
  prepared.source.positions.fill(Number.NaN);
  prepared.source.normals.fill(Number.NaN);
  prepared.source.tangents.fill(Number.NaN);
  prepared.source.weights0.fill(Number.NaN);
  prepared.source.jointIndices0.fill(999);
  const pose = controller.sample(0.5);
  assert.deepEqual(Array.from(pose.weights), [0.5, 0.25]);
  close(pose.jointMatrices[12]!, 0.2);
  controller.dispose();
});

test('deduplicated signature validation matches per-vertex validation on randomized poses', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const vertexCount = 512;
  const jointCount = 2;
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const tangents = new Float32Array(vertexCount * 4);
  const jointIndices0 = new Uint32Array(vertexCount * 4);
  const weights0 = new Float32Array(vertexCount * 4);
  const signatures = [
    { joints: [0, 0, 0, 0], weights: [1, 0, 0, 0] },
    { joints: [1, 0, 0, 0], weights: [1, 0, 0, 0] },
    { joints: [0, 1, 0, 0], weights: [0.25, 0.75, 0, 0] },
    { joints: [1, 0, 0, 0], weights: [0.5, 0.5, 0, 0] },
  ];
  let seed = 0x4f1bbcdc;
  const random = () => {
    seed = Math.imul(seed ^ (seed >>> 15), seed | 1);
    seed ^= seed + Math.imul(seed ^ (seed >>> 7), seed | 61);
    return ((seed ^ (seed >>> 14)) >>> 0) / 0x100000000;
  };
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const signature = signatures[Math.floor(random() * signatures.length)]!;
    for (let i = 0; i < 4; i += 1) {
      jointIndices0[vertex * 4 + i] = signature.joints[i]!;
      weights0[vertex * 4 + i] = signature.weights[i]!;
    }
    normals[vertex * 3 + 2] = 1;
    tangents[vertex * 4] = 1;
    tangents[vertex * 4 + 3] = 1;
  }
  const randomized = {
    ...prepared,
    source: {
      ...prepared.source,
      positions,
      normals,
      tangents,
      jointIndices0,
      weights0,
      jointCount,
    },
  };
  const validator = createGltfGpuMorphSkinPntPoseValidator(randomized);
  assert.equal(validator.influenceSignatureCount, signatures.length);
  const weights = new Float32Array([0, 0]);
  const matrices = new Float32Array(jointCount * 16);
  const setJoint = (joint: number, sx: number, sy: number, sz: number, tx: number, ty: number) => {
    const offset = joint * 16;
    matrices.fill(0, offset, offset + 16);
    matrices[offset] = sx;
    matrices[offset + 5] = sy;
    matrices[offset + 10] = sz;
    matrices[offset + 12] = tx;
    matrices[offset + 13] = ty;
    matrices[offset + 15] = 1;
  };
  for (let frame = 0; frame < 40; frame += 1) {
    setJoint(0, 0.6 + random(), 0.7 + random(), 0.8 + random(), random() * 4 - 2, random() * 4 - 2);
    setJoint(1, 0.6 + random(), 0.7 + random(), 0.8 + random(), random() * 4 - 2, random() * 4 - 2);
    const oldPath = validateGltfGpuMorphSkinPntPose(randomized, weights, matrices);
    const dedupedPath = validator.validate(weights, matrices);
    assert.deepEqual(Array.from(dedupedPath.weights), Array.from(oldPath.weights));
    assert.deepEqual(Array.from(dedupedPath.jointMatrices), Array.from(oldPath.jointMatrices));
  }

  // Individual matrices have positive determinant, but this exact weighted blend collapses.
  setJoint(0, 1, 1, 1, 0, 0);
  const halfTurn = 16;
  matrices[halfTurn] = -1;
  matrices[halfTurn + 5] = -1;
  matrices[halfTurn + 10] = 1;
  matrices[halfTurn + 15] = 1;
  assert.throws(() => validateGltfGpuMorphSkinPntPose(randomized, weights, matrices));
  assert.throws(() => validator.validate(weights, matrices));

  // The persistent copy remains authoritative after caller arrays are mutated.
  randomized.source.weights0.fill(Number.NaN);
  randomized.source.jointIndices0.fill(999);
  setJoint(0, 1, 1, 1, 0, 0);
  setJoint(1, 1, 1, 1, 0, 0);
  assert.doesNotThrow(() => validator.validate(weights, matrices));
  validator.dispose();

  const uniqueWeights = new Float32Array(vertexCount * 4);
  const uniqueJoints = new Uint32Array(vertexCount * 4);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const first = Math.fround((vertex + 1) / (vertexCount + 2));
    uniqueWeights[vertex * 4] = first;
    uniqueWeights[vertex * 4 + 1] = 1 - first;
    uniqueJoints[vertex * 4 + 1] = 1;
  }
  const allUnique = {
    ...randomized,
    source: { ...randomized.source, weights0: uniqueWeights, jointIndices0: uniqueJoints },
  };
  const worstCaseValidator = createGltfGpuMorphSkinPntPoseValidator(allUnique);
  assert.equal(worstCaseValidator.influenceSignatureCount, vertexCount);
  const identity = new Float32Array(jointCount * 16);
  for (let joint = 0; joint < jointCount; joint += 1) {
    identity[joint * 16] = 1;
    identity[joint * 16 + 5] = 1;
    identity[joint * 16 + 10] = 1;
    identity[joint * 16 + 15] = 1;
  }
  const allUniqueReference = validateGltfGpuMorphSkinPntPose(allUnique, weights, identity);
  const allUniqueResult = worstCaseValidator.validate(weights, identity);
  assert.deepEqual(Array.from(allUniqueResult.jointMatrices), Array.from(allUniqueReference.jointMatrices));
  worstCaseValidator.dispose();
});

test('pose validator bounds worst-case deduplication workspace before allocation', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const vertexCount = prepared.source.positions.length / 3;
  const worstCaseBytes = estimateGltfGpuMorphSkinPntPoseValidatorWorkingBytes(vertexCount);
  assert.ok(worstCaseBytes >= vertexCount * 64);
  assert.throws(
    () => createGltfGpuMorphSkinPntPoseValidator(prepared, { maxWorkingBytes: worstCaseBytes - 1 }),
    /exceeds maxWorkingBytes/,
  );
  assert.throws(
    () => createGltfGpuMorphSkinPntPoseValidator(prepared, { maxWorkingBytes: 128 * 1024 * 1024 + 1 }),
    /no greater than 128 MiB/,
  );
});

test('overflow probe GLB keeps animated normal poses in-range and isolates the failing target weight', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true, overflowMorph: true });
  const parsed = parseGLB(glb);
  assert.ok(parsed.bin);
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  assert.equal(prepared.morph.source.targets[0]!.positionDeltas![0], Math.fround(2e38));
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  const start = controller.selectClip(0);
  const half = controller.sample(0.5);
  assert.equal(start.weights[0], 0);
  assert.equal(half.weights[0], 0);
  assert.equal(half.weights[1], 0.25);
  assert.notDeepEqual(Array.from(half.jointMatrices), Array.from(start.jointMatrices));
  assert.equal(controller.clipCount, 3);
  controller.dispose();
});

test('controller rejects shared backing stores', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  if (typeof SharedArrayBuffer === 'undefined') return;
  const shared = new SharedArrayBuffer(glb.byteLength);
  const sharedBytes = new Uint8Array(shared);
  sharedBytes.set(glb);
  assert.throws(
    () => createGltfMorphSkinPntSceneController(sharedBytes, prepared),
    /SharedArrayBuffer-backed GLB input is unsupported/,
  );
});

test('controller bounds reject over-limit GLBs and invalid clip selection', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  assert.throws(
    () => createGltfMorphSkinPntSceneController(glb, prepared, { maxGlbBytes: glb.byteLength - 1 }),
    /exceeds maxGlbBytes/,
  );
  assert.throws(
    () => createGltfMorphSkinPntSceneController(glb, prepared, { maxAnimationDecodedBytes: 1 }),
    /exceeds maxAnimationDecodedBytes/,
  );
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  assert.throws(() => controller.selectClip(99), /out of range/);
  controller.dispose();
});
