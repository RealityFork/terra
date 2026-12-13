import assert from 'node:assert/strict';
import test from 'node:test';
import {
  beginGltfMorphSkinPntShadowCasterFrame,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-shadow-caster.ts';
import type {
  GltfGpuMorphSkinPntMultiPassFrame,
  GltfGpuMorphSkinPntInstance,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';

function makeMock(options: { failEncode?: boolean; failRole?: 'shadow' | 'color' } = {}) {
  const events: string[] = [];
  const frame: GltfGpuMorphSkinPntMultiPassFrame = {
    encode() {
      events.push('compute-status-gate');
      if (options.failEncode) throw new Error('injected compute encode failure');
    },
    drawPass(role, _pass, setup) {
      events.push(role + '-draw-state');
      setup({} as never, {} as never);
      events.push(role + '-drawIndexedIndirect');
      if (options.failRole === role) throw new Error('injected ' + role + ' draw failure');
    },
    commit() { events.push('commit'); },
    cancel() { events.push('cancel'); },
  };
  const instance = {
    beginMultiPassFrame() { events.push('begin-multipass-frame'); return frame; },
  } as unknown as GltfGpuMorphSkinPntInstance;
  const encoder = (name: string) => ({
    name,
    beginRenderPass() {
      events.push(name + ':begin-pass');
      return { end() { events.push(name + ':end-pass'); } };
    },
  } as unknown as GPUCommandEncoder);
  return { events, frame, instance, encoder };
}

const shadowDescriptor = { colorAttachments: [], depthStencilAttachment: {} } as unknown as GPURenderPassDescriptor;
const colorDescriptor = { colorAttachments: [{}] } as unknown as GPURenderPassDescriptor;

test('records one shared producer/gate and exactly shadow+color indirect draws in one encoder', () => {
  const mock = makeMock();
  const encoder = mock.encoder('shared');
  const token = beginGltfMorphSkinPntShadowCasterFrame(mock.instance, [0.5], new Float32Array(16));
  token.encodeShadow(encoder, shadowDescriptor, () => mock.events.push('bind-shadow-pipeline-and-index'));
  token.encodeColor(encoder, colorDescriptor, () => mock.events.push('bind-color-pipeline-and-index'));
  assert.deepEqual(mock.events, [
    'begin-multipass-frame',
    'compute-status-gate',
    'shared:begin-pass',
    'shadow-draw-state',
    'bind-shadow-pipeline-and-index',
    'shadow-drawIndexedIndirect',
    'shared:end-pass',
    'shared:begin-pass',
    'color-draw-state',
    'bind-color-pipeline-and-index',
    'color-drawIndexedIndirect',
    'shared:end-pass',
  ]);
  token.commit();
  assert.equal(mock.events.at(-1), 'commit');
});

test('allows declared roles in either order but rejects duplicates and cross-encoder submission', () => {
  const mock = makeMock();
  const token = beginGltfMorphSkinPntShadowCasterFrame(mock.instance, [], new Float32Array(16));
  const encoder = mock.encoder('shared');
  token.encodeColor(encoder, colorDescriptor, () => {});
  assert.throws(() => token.encodeColor(encoder, colorDescriptor, () => {}), /only once/);
  assert.throws(() => token.encodeShadow(mock.encoder('other'), shadowDescriptor, () => {}), /same command encoder/);
  token.encodeShadow(encoder, shadowDescriptor, () => {});
  token.commit();
  assert.equal(mock.events.at(-1), 'commit');
});

test('requires both roles for commit; partial frame cancels as one transaction', () => {
  const mock = makeMock();
  const token = beginGltfMorphSkinPntShadowCasterFrame(mock.instance, [], new Float32Array(16));
  token.encodeShadow(mock.encoder('shared'), shadowDescriptor, () => {});
  assert.throws(() => token.commit(), /one successful shadow and one color/);
  token.cancel();
  assert.equal(mock.events.at(-1), 'cancel');
  token.cancel();
  assert.equal(mock.events.filter(event => event === 'cancel').length, 1);
});

test('validates role-specific descriptors before encoding compute', () => {
  const mock = makeMock();
  const token = beginGltfMorphSkinPntShadowCasterFrame(mock.instance, [], new Float32Array(16));
  assert.throws(() => token.encodeShadow(mock.encoder('shared'), colorDescriptor, () => {}), /depth attachment/);
  assert.throws(() => token.encodeColor(mock.encoder('shared'), shadowDescriptor, () => {}), /color attachment/);
  assert.deepEqual(mock.events, ['begin-multipass-frame']);
  token.cancel();
});

test('failed compute or either pass poisons the whole token and requires cancel', () => {
  const failedCompute = makeMock({ failEncode: true });
  const tokenA = beginGltfMorphSkinPntShadowCasterFrame(failedCompute.instance, [], new Float32Array(16));
  assert.throws(() => tokenA.encodeShadow(failedCompute.encoder('shared'), shadowDescriptor, () => {}), /injected compute/);
  assert.throws(() => tokenA.commit(), /successful shadow and one color/);
  assert.throws(() => tokenA.encodeColor(failedCompute.encoder('shared'), colorDescriptor, () => {}), /poisoned/);
  tokenA.cancel();

  const failedColor = makeMock({ failRole: 'color' });
  const tokenB = beginGltfMorphSkinPntShadowCasterFrame(failedColor.instance, [], new Float32Array(16));
  const encoder = failedColor.encoder('shared');
  tokenB.encodeShadow(encoder, shadowDescriptor, () => {});
  assert.throws(() => tokenB.encodeColor(encoder, colorDescriptor, () => {}), /injected color/);
  assert.throws(() => tokenB.commit(), /successful shadow and one color/);
  tokenB.cancel();
});
