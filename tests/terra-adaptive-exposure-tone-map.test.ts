import assert from 'node:assert/strict';
import test from 'node:test';
import {
  recordTerraAdaptiveToneMappedFrame,
  terraAdaptiveExposureToneMapShader,
} from '../src/terra/postprocess/adaptive-exposure-tone-map.ts';

test('records exposure compute before tone mapping and closes frame after queue submit', () => {
  const order: string[] = [];
  const encoder = {} as GPUCommandEncoder;
  const output = {} as GPUTexture;
  const stateBuffer = {} as GPUBuffer;
  const frame = { deltaSeconds: 0.25, cameraCut: true };
  const exposure = {
    beginFrame(actualEncoder: GPUCommandEncoder, actualFrame: typeof frame) {
      assert.equal(actualEncoder, encoder);
      assert.equal(actualFrame, frame);
      order.push('compute exposure');
      return {
        stateBuffer,
        markSubmitted() { order.push('mark submitted'); },
        cancel() { order.push('cancel'); },
      };
    },
  };
  const toneMap = {
    encode(actualEncoder: GPUCommandEncoder, actualOutput: GPUTexture) {
      assert.equal(actualEncoder, encoder);
      assert.equal(actualOutput, output);
      order.push('tone map');
    },
  };

  const token = recordTerraAdaptiveToneMappedFrame(encoder, exposure, toneMap, output, frame);
  assert.deepEqual(order, ['compute exposure', 'tone map']);
  assert.equal(token.stateBuffer, stateBuffer);
  order.push('queue submit');
  token.markSubmitted();
  assert.deepEqual(order, ['compute exposure', 'tone map', 'queue submit', 'mark submitted']);
});

test('same-encoder ordering supports bloom-selected tone source and edge-AA target view', () => {
  const order: string[] = [];
  const encoder = {} as GPUCommandEncoder;
  const targetView = {} as GPUTextureView;
  const frame = { deltaSeconds: 0.016, cameraCut: false };
  const exposure = {
    beginFrame() {
      order.push('measure HDR exposure');
      return {
        stateBuffer: {} as GPUBuffer,
        markSubmitted() { order.push('mark submitted'); },
        cancel() { order.push('cancel'); },
      };
    },
  };
  const toneMap = {
    encode(actualEncoder: GPUCommandEncoder, actualTarget: GPUTextureView) {
      assert.equal(actualEncoder, encoder);
      assert.equal(actualTarget, targetView);
      order.push('tone map selected bloom output');
    },
  };
  const token = recordTerraAdaptiveToneMappedFrame(encoder, exposure, toneMap, targetView, frame);
  order.push('edge AA postpass');
  order.push('queue submit');
  token.markSubmitted();
  assert.deepEqual(order, [
    'measure HDR exposure', 'tone map selected bloom output', 'edge AA postpass', 'queue submit', 'mark submitted',
  ]);
});

test('tone-map recording failure cancels frame token so caller can discard encoder', () => {
  const order: string[] = [];
  const exposure = {
    beginFrame() {
      order.push('compute exposure');
      return {
        stateBuffer: {} as GPUBuffer,
        markSubmitted() { order.push('mark submitted'); },
        cancel() { order.push('cancel'); },
      };
    },
  };
  assert.throws(() => recordTerraAdaptiveToneMappedFrame(
    {} as GPUCommandEncoder,
    exposure,
    { encode() { order.push('tone map'); throw new Error('injected render setup failure'); } },
    {} as GPUTexture,
    { deltaSeconds: 0, cameraCut: false },
  ), /injected render setup failure/);
  assert.deepEqual(order, ['compute exposure', 'tone map', 'cancel']);
});

test('composed shader consumes GPU exposure before Reinhard and applies sRGB OETF once', () => {
  const source = terraAdaptiveExposureToneMapShader;
  assert.match(source, /@group\(0\) @binding\(1\) var<storage,read> exposureState/);
  assert.match(source, /\*exposureState\.exposure/);
  assert.ok(source.indexOf('*exposureState.exposure') < source.indexOf('let mapped=hdr/(hdr+vec3<f32>(1.0))'));
  assert.match(source, /1\.0\/2\.4/);
});
