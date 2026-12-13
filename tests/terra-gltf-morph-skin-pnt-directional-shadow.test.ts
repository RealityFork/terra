import assert from 'node:assert/strict';
import test from 'node:test';
import {
  beginGltfMorphSkinPntDirectionalShadowSceneFrame,
  multiplyColumnMajorMat4,
  planGltfMorphSkinDirectionalShadow,
  type GltfMorphSkinDirectionalShadowPlan,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import type {
  GltfGpuMorphSkinPntInstance,
  GltfGpuMorphSkinPntMultiPassFrame,
  GltfGpuMorphSkinPntPassRole,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);
function makeCandidatePlan(): GltfMorphSkinDirectionalShadowPlan {
  return planGltfMorphSkinDirectionalShadow(true, [
    { key: 'static-0', kind: 'static-opaque', alphaMode: 'OPAQUE' },
    { key: 'animated-0', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
}
function mockFrame(events: string[], index: string): GltfGpuMorphSkinPntMultiPassFrame {
  return {
    encode(encoder) { events.push(index + ':encode:' + String(encoder)); },
    drawPass(role: GltfGpuMorphSkinPntPassRole, _renderPass, setup) {
      events.push(index + ':role:' + role);
      setup({} as never, {} as never);
    },
    commit() { events.push(index + ':commit'); },
    cancel() { events.push(index + ':cancel'); },
  };
}
function makeItem(
  key: string,
  pose: ReturnType<ReturnType<typeof createGltfMorphSkinPntSceneController>['sample']>,
  events: string[],
  model: Float32Array,
) {
  const instance = {
    targetCount: 2,
    beginMultiPassFrame(weights: ArrayLike<number>, matrices: ArrayLike<number>) {
      events.push(key + ':begin:' + Array.from(weights).join(',') + ':' + matrices.length);
      return mockFrame(events, key);
    },
  } as unknown as GltfGpuMorphSkinPntInstance;
  let sampleCount = 0;
  return {
    item: {
      key,
      instance,
      controller: { sample(timeSeconds: number) { sampleCount += 1; events.push(key + ':sample:' + timeSeconds); return pose; } },
      modelMatrix: model,
      setupShadowDrawState(_pass: unknown, _buffers: unknown, receivedPose: unknown, mvp: Float32Array) {
        events.push(key + ':shadow:' + Array.from(mvp).join(',') + ':' + String(receivedPose === pose));
      },
      setupColorDrawState(_pass: unknown, _buffers: unknown, receivedPose: unknown, receivedModel: Float32Array) {
        events.push(key + ':color:' + Array.from(receivedModel).join(',') + ':' + String(receivedPose === pose));
      },
    },
    get sampleCount() { return sampleCount; },
  };
}

test('directional caster opt-in disables unsupported dynamic and non-OPAQUE paths without fallback', () => {
  const optedOut = planGltfMorphSkinDirectionalShadow(false, [
    { key: 'static', kind: 'static-opaque', alphaMode: 'OPAQUE' },
  ]);
  assert.equal(optedOut.enabled, false);
  assert.match(optedOut.reason ?? '', /opted out/);

  const unsupported = planGltfMorphSkinDirectionalShadow(true, [
    { key: 'animated-skin', kind: 'unsupported-dynamic', alphaMode: 'OPAQUE', unsupportedReason: 'no PNT token' },
    { key: 'static', kind: 'static-opaque', alphaMode: 'OPAQUE' },
  ]);
  assert.equal(unsupported.enabled, false);
  assert.deepEqual(unsupported.staticKeys, []);
  assert.match(unsupported.reason ?? '', /no PNT token/);

  const masked = planGltfMorphSkinDirectionalShadow(true, [
    { key: 'mask', kind: 'morph-skin-pnt-opaque', alphaMode: 'MASK' },
  ]);
  assert.equal(masked.enabled, false);
  assert.match(masked.reason ?? '', /not OPAQUE/);
  assert.throws(() => beginGltfMorphSkinPntDirectionalShadowSceneFrame(masked, [], 0, identity), /disabled/);
});

test('generated GLB pose is snapshotted once for both roles and uses the same model transform', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  controller.selectClip(0);
  const pose = controller.sample(0.5);
  const events: string[] = [];
  const model = new Float32Array([
    2, 0, 0, 0,
    0, 3, 0, 0,
    0, 0, 1, 0,
    4, 5, 6, 1,
  ]);
  const testItem = makeItem('animated-0', pose, events, model);
  const plan = makeCandidatePlan();
  const frame = beginGltfMorphSkinPntDirectionalShadowSceneFrame(plan, [testItem.item], 0.5, identity);
  assert.equal(testItem.sampleCount, 1);
  const modelSnapshot = new Float32Array(model);
  model.fill(99);
  const encoder = { id: 'shared' } as unknown as GPUCommandEncoder;
  const renderPass = {} as GPURenderPassEncoder;
  frame.encode(encoder);
  frame.drawPass('shadow', encoder, renderPass);
  frame.drawPass('color', encoder, renderPass);
  frame.commit();

  assert.deepEqual(events.filter(event => event.includes(':sample:')), ['animated-0:sample:0.5']);
  assert.equal(events.filter(event => event === 'animated-0:encode:[object Object]').length, 1);
  assert.ok(events.includes('animated-0:shadow:' + Array.from(modelSnapshot).join(',') + ':true'));
  assert.ok(events.includes('animated-0:color:' + Array.from(modelSnapshot).join(',') + ':true'));
  assert.equal(events.filter(event => event === 'animated-0:role:shadow').length, 1);
  assert.equal(events.filter(event => event === 'animated-0:role:color').length, 1);
  assert.equal(events.at(-1), 'animated-0:commit');
  controller.dispose();
});

test('two animated instances share one timeline and each role consumes each token once', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  controller.selectClip(0);
  const pose = controller.sample(0.25);
  const events: string[] = [];
  const a = makeItem('a', pose, events, identity);
  const b = makeItem('b', pose, events, identity);
  const frame = beginGltfMorphSkinPntDirectionalShadowSceneFrame(
    planGltfMorphSkinDirectionalShadow(true, [
      { key: 'a', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
      { key: 'b', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
    ]),
    [a.item, b.item],
    0.25,
    identity,
  );
  assert.throws(() => frame.commit(), /shadow and color/);
  const encoder = { id: 1 } as unknown as GPUCommandEncoder;
  frame.encode(encoder);
  assert.throws(() => frame.drawPass('color', { id: 2 } as unknown as GPUCommandEncoder, {} as GPURenderPassEncoder), /encoder that encoded/);
  frame.drawPass('color', encoder, {} as GPURenderPassEncoder);
  assert.throws(() => frame.drawPass('color', encoder, {} as GPURenderPassEncoder), /already drawn/);
  frame.drawPass('shadow', encoder, {} as GPURenderPassEncoder);
  frame.commit();
  for (const name of ['a', 'b']) {
    assert.equal(events.filter(event => event === name + ':role:color').length, 1);
    assert.equal(events.filter(event => event === name + ':role:shadow').length, 1);
    assert.equal(events.filter(event => event === name + ':commit').length, 1);
  }
  controller.dispose();
});

test('cancel rolls back all reserved tokens; nonfinite transforms fail before GPU reservation', () => {
  const glb = buildMorphSkinPntAnimatedGlb();
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  controller.selectClip(0);
  const pose = controller.sample(0);
  const events: string[] = [];
  const a = makeItem('a', pose, events, identity);
  const plan = planGltfMorphSkinDirectionalShadow(true, [
    { key: 'a', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
  const invalid = new Float32Array(identity);
  invalid[4] = Number.NaN;
  assert.throws(() => beginGltfMorphSkinPntDirectionalShadowSceneFrame(plan, [{ ...a.item, modelMatrix: invalid }], 0, identity), /non-Float32/);
  assert.equal(events.some(event => event.startsWith('a:begin:')), false);
  if (typeof SharedArrayBuffer !== 'undefined') {
    const shared = new SharedArrayBuffer(16 * 4);
    const sharedModel = new Float32Array(shared);
    sharedModel.set(identity);
    assert.throws(
      () => beginGltfMorphSkinPntDirectionalShadowSceneFrame(plan, [{ ...a.item, modelMatrix: sharedModel }], 0, identity),
      /shared or detached storage/,
    );
    assert.equal(events.some(event => event.startsWith('a:begin:')), false);
  }

  const frame = beginGltfMorphSkinPntDirectionalShadowSceneFrame(plan, [a.item], 0, identity);
  frame.cancel();
  frame.cancel();
  assert.equal(events.filter(event => event === 'a:cancel').length, 1);
  controller.dispose();
});

test('matrix composition is column-major lightVP times model and rejects overflow', () => {
  const model = new Float32Array(identity);
  model[12] = 3;
  model[13] = -2;
  const product = multiplyColumnMajorMat4(identity, model);
  assert.deepEqual(Array.from(product), Array.from(model));
  const scale = new Float32Array(identity);
  scale[0] = 2;
  const scaled = multiplyColumnMajorMat4(scale, model);
  assert.equal(scaled[0], 2);
  assert.throws(() => multiplyColumnMajorMat4(new Float32Array(16).fill(3.4e38), new Float32Array(16).fill(3.4e38)), /finite Float32/);
});
