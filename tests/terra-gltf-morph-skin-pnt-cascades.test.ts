import assert from 'node:assert/strict';
import test from 'node:test';
import {
  beginGltfMorphSkinPntDirectionalCascadeSceneFrame,
  planGltfMorphSkinDirectionalShadow,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import type {
  GltfGpuMorphSkinPntCascadedFrame,
  GltfGpuMorphSkinPntCascadePassRole,
  GltfGpuMorphSkinPntInstance,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import type {
  GltfMorphSkinPntScenePose,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function mockFrame(events: string[], key: string, declared: number): GltfGpuMorphSkinPntCascadedFrame {
  const drawn = new Set<string>();
  return {
    encode(encoder) { events.push(key + ':encode:' + String(encoder)); },
    drawPass(role: GltfGpuMorphSkinPntCascadePassRole, _renderPass, setup) {
      assert.ok(role === 'color' || /^shadow-cascade-[0-3]$/.test(role));
      assert.ok(!drawn.has(role), 'instance role may draw once');
      drawn.add(role);
      events.push(key + ':role:' + role);
      setup({} as never, {} as never);
    },
    commit() {
      assert.equal(drawn.size, declared);
      events.push(key + ':commit');
    },
    cancel() { events.push(key + ':cancel'); },
  };
}

function makeCascadeItem(
  key: string,
  controller: { sample(timeSeconds: number): GltfMorphSkinPntScenePose },
  modelMatrix: Float32Array,
  events: string[],
  shadowMatrices: Float32Array[],
) {
  let sampledPose: GltfMorphSkinPntScenePose | undefined;
  let cascadeCount = 0;
  const instance = {
    targetCount: 2,
    beginCascadedFrame(weights: ArrayLike<number>, matrices: ArrayLike<number>, count: number) {
      cascadeCount = count;
      events.push(key + ':begin:' + count + ':' + Array.from(weights).join(',') + ':' + matrices.length);
      return mockFrame(events, key, count + 1);
    },
  } as unknown as GltfGpuMorphSkinPntInstance;
  return {
    item: {
      key,
      instance,
      controller: {
        sample(timeSeconds: number) {
          sampledPose = controller.sample(timeSeconds);
          events.push(key + ':sample:' + timeSeconds);
          return sampledPose;
        },
      },
      modelMatrix,
      setupShadowDrawState(_pass: unknown, _buffers: unknown, pose: GltfMorphSkinPntScenePose, matrix: Float32Array, cascadeIndex?: number) {
        assert.equal(pose, sampledPose, key + ' cascade must reuse sampled pose');
        assert.equal(pose.timeSeconds, 0.5);
        assert.ok(cascadeIndex !== undefined && cascadeIndex < cascadeCount);
        shadowMatrices[cascadeIndex] = new Float32Array(matrix);
      },
      setupColorDrawState(_pass: unknown, _buffers: unknown, pose: GltfMorphSkinPntScenePose, matrix: Float32Array) {
        assert.equal(pose, sampledPose, key + ' color must reuse cascade pose');
        assert.equal(pose.timeSeconds, 0.5);
        assert.deepEqual(Array.from(matrix), Array.from(modelMatrix));
      },
    },
    get cascadeCount() { return cascadeCount; },
  };
}

function preparedScene() {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  controller.selectClip(0);
  return { glb, prepared, controller };
}

test('two casters use one current pose across two cascade roles and color with per-cascade matrices', () => {
  const { controller } = preparedScene();
  const events: string[] = [];
  const leftModel = new Float32Array(identity);
  leftModel[12] = -0.5;
  const rightModel = new Float32Array(identity);
  rightModel[12] = 0.5;
  rightModel[13] = 0.25;
  const leftMatrices: Float32Array[] = [];
  const rightMatrices: Float32Array[] = [];
  const left = makeCascadeItem('left', controller, leftModel, events, leftMatrices);
  const right = makeCascadeItem('right', controller, rightModel, events, rightMatrices);
  const plan = planGltfMorphSkinDirectionalShadow(true, [
    { key: 'left', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
    { key: 'right', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
  const vp0 = new Float32Array(identity);
  const vp1 = new Float32Array(identity);
  vp1[0] = 2;
  vp1[5] = 3;
  const frame = beginGltfMorphSkinPntDirectionalCascadeSceneFrame(plan, [left.item, right.item], 0.5, [vp0, vp1]);
  assert.equal(frame.cascadeCount, 2);
  assert.equal(left.cascadeCount, 2);
  assert.equal(right.cascadeCount, 2);
  const encoder = { shared: true } as unknown as GPUCommandEncoder;
  const pass = {} as GPURenderPassEncoder;
  frame.encode(encoder);
  frame.drawPass('shadow-cascade-1', encoder, pass);
  frame.drawPass('color', encoder, pass);
  frame.drawPass('shadow-cascade-0', encoder, pass);
  frame.commit();

  assert.equal(events.filter(e => e === 'left:sample:0.5').length, 1);
  assert.equal(events.filter(e => e === 'right:sample:0.5').length, 1);
  assert.deepEqual(Array.from(leftMatrices[0]!), Array.from(leftModel));
  assert.deepEqual(Array.from(rightMatrices[0]!), Array.from(rightModel));
  assert.equal(leftMatrices[1]![0], 2);
  assert.equal(leftMatrices[1]![5], 3);
  assert.equal(leftMatrices[1]![12], -1);
  assert.equal(rightMatrices[1]![12], 1);
  assert.equal(rightMatrices[1]![13], 0.75);
  for (const key of ['left', 'right']) {
    for (const role of ['shadow-cascade-0', 'shadow-cascade-1', 'color']) {
      assert.equal(events.filter(e => e === key + ':role:' + role).length, 1);
    }
    assert.equal(events.filter(e => e === key + ':commit').length, 1);
  }
  controller.dispose();
});

test('cascade frame rejects missing/duplicate/undeclared roles and cancels incomplete tokens', () => {
  const { controller } = preparedScene();
  const events: string[] = [];
  const item = makeCascadeItem('one', controller, new Float32Array(identity), events, []);
  const plan = planGltfMorphSkinDirectionalShadow(true, [
    { key: 'one', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
  const frame = beginGltfMorphSkinPntDirectionalCascadeSceneFrame(plan, [item.item], 0.5, [identity, identity]);
  const encoder = {} as GPUCommandEncoder;
  const pass = {} as GPURenderPassEncoder;
  frame.encode(encoder);
  frame.drawPass('shadow-cascade-0', encoder, pass);
  assert.throws(() => frame.commit(), /every cascade and the color/);
  assert.throws(() => frame.drawPass('shadow-cascade-0', encoder, pass), /already drawn/);
  assert.throws(() => frame.drawPass('shadow-cascade-2' as GltfGpuMorphSkinPntCascadePassRole, encoder, pass), /undeclared/);
  assert.throws(() => frame.drawPass('color', {} as GPUCommandEncoder, pass), /pose encoder/);
  frame.cancel();
  frame.cancel();
  assert.equal(events.filter(e => e === 'one:cancel').length, 1);
  controller.dispose();
});

test('cascade count is bounded to 1–4 and all matrices preflight before reserving instances', () => {
  const { controller } = preparedScene();
  const events: string[] = [];
  const item = makeCascadeItem('one', controller, new Float32Array(identity), events, []);
  const plan = planGltfMorphSkinDirectionalShadow(true, [
    { key: 'one', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
  for (const count of [0, 5]) {
    assert.throws(() => beginGltfMorphSkinPntDirectionalCascadeSceneFrame(plan, [item.item], 0.5, Array.from({ length: count }, () => identity)), /1 to 4/);
  }
  const invalid = new Float32Array(identity);
  invalid[0] = Number.NaN;
  assert.throws(() => beginGltfMorphSkinPntDirectionalCascadeSceneFrame(plan, [item.item], 0.5, [identity, invalid]), /non-Float32/);
  assert.equal(events.some(e => e.startsWith('one:begin:')), false);
  controller.dispose();
});

test('four cascades are accepted and every declared cascade role is required exactly once', () => {
  const { controller } = preparedScene();
  const events: string[] = [];
  const item = makeCascadeItem('max', controller, new Float32Array(identity), events, []);
  const plan = planGltfMorphSkinDirectionalShadow(true, [
    { key: 'max', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
  const matrices = Array.from({ length: 4 }, (_, index) => {
    const matrix = new Float32Array(identity);
    matrix[12] = index * 0.25;
    return matrix;
  });
  const frame = beginGltfMorphSkinPntDirectionalCascadeSceneFrame(plan, [item.item], 0.5, matrices);
  const encoder = {} as GPUCommandEncoder;
  const pass = {} as GPURenderPassEncoder;
  frame.encode(encoder);
  frame.drawPass('shadow-cascade-0', encoder, pass);
  frame.drawPass('shadow-cascade-1', encoder, pass);
  frame.drawPass('shadow-cascade-2', encoder, pass);
  assert.throws(() => frame.commit(), /every cascade and the color/);
  frame.drawPass('shadow-cascade-3', encoder, pass);
  frame.drawPass('color', encoder, pass);
  frame.commit();
  assert.equal(events.filter(e => e.startsWith('max:role:')).length, 5);
  assert.equal(events.filter(e => e === 'max:commit').length, 1);
  controller.dispose();
});
