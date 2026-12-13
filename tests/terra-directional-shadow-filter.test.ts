import assert from 'node:assert/strict';
import test from 'node:test';
import {
  evaluateTerraDirectionalShadowPcf,
  terraDirectionalShadowSoftPcfWgsl,
  TERRA_DIRECTIONAL_SHADOW_PCF_MAX_TEXELS,
} from '../src/terra/lighting/shadows/directional-shadow-filter.ts';

const size = 8;
const depths = new Float32Array(size * size).fill(0.75);
depths[4 * size + 4] = 0.25;

function query(pattern: 'cross5' | 'box9', overrides: Partial<{
  u: number; v: number; receiverDepth: number; receiverBias: number;
}> = {}): number {
  return evaluateTerraDirectionalShadowPcf({
    width: size,
    height: size,
    depth: depths,
    u: 0.5,
    v: 0.5,
    receiverDepth: 0.5,
    receiverBias: 0,
    pattern,
    ...overrides,
  });
}

test('fixed cross5 and box9 patterns produce their documented bounded averages', () => {
  assert.equal(query('cross5'), Math.fround(4 / 5));
  assert.equal(query('box9'), Math.fround(8 / 9));
});

test('normalized receiver bias is subtracted before less-equal depth comparison', () => {
  assert.equal(query('cross5', { receiverBias: 0.25 }), 1);
  assert.equal(query('cross5', { receiverBias: 0.2501 }), 1);
  assert.equal(query('cross5', { receiverBias: 0.249 }), Math.fround(4 / 5));
});

test('out-of-map receivers are lit and edge taps clamp to the edge', () => {
  assert.equal(query('box9', { u: -0.001 }), 1);
  assert.equal(query('box9', { u: 1.001 }), 1);
  assert.equal(query('box9', { v: 0.5, u: 0 }), 1);
  assert.equal(query('cross5', { receiverDepth: 1.01 }), 1);
});

test('rejects malformed dimensions, excessive maps, and invalid depth data', () => {
  assert.throws(() => evaluateTerraDirectionalShadowPcf({
    width: 0, height: 1, depth: new Float32Array(0), u: 0, v: 0,
    receiverDepth: 0.5, receiverBias: 0, pattern: 'cross5',
  }), /dimensions/);
  assert.throws(() => evaluateTerraDirectionalShadowPcf({
    width: TERRA_DIRECTIONAL_SHADOW_PCF_MAX_TEXELS + 1, height: 1,
    depth: new Float32Array(0), u: 0, v: 0, receiverDepth: 0.5,
    receiverBias: 0, pattern: 'cross5',
  }), /texel limit/);
  assert.throws(() => evaluateTerraDirectionalShadowPcf({
    width: 2, height: 2, depth: new Float32Array([0, 0, 0]),
    u: 0, v: 0, receiverDepth: 0.5, receiverBias: 0, pattern: 'cross5',
  }), /array length/);
  assert.throws(() => evaluateTerraDirectionalShadowPcf({
    width: 1, height: 1, depth: new Float32Array([Number.NaN]),
    u: 0, v: 0, receiverDepth: 0.5, receiverBias: 0, pattern: 'cross5',
  }), /depth map values/);
  assert.throws(() => evaluateTerraDirectionalShadowPcf({
    width: 1, height: 1, depth: new Float32Array([1.1]),
    u: 0, v: 0, receiverDepth: 0.5, receiverBias: 0, pattern: 'cross5',
  }), /depth map values/);
  assert.throws(() => evaluateTerraDirectionalShadowPcf({
    width: 1, height: 1, depth: new Float32Array([0.5]),
    u: 0, v: 0, receiverDepth: 0.5, receiverBias: -0.1, pattern: 'cross5',
  }), /receiverBias/);
});

test('exports a fixed-tap WGSL comparison contract with explicit bias and edge behavior', () => {
  assert.match(terraDirectionalShadowSoftPcfWgsl, /terraDirectionalShadowPcfCross5/);
  assert.match(terraDirectionalShadowSoftPcfWgsl, /terraDirectionalShadowPcfBox9/);
  assert.match(terraDirectionalShadowSoftPcfWgsl, /receiverDepth - receiverBias/);
  assert.match(terraDirectionalShadowSoftPcfWgsl, /terraSoftShadowReceiverInside/);
  assert.match(terraDirectionalShadowSoftPcfWgsl, /visibility \/ 5\.0/);
  assert.match(terraDirectionalShadowSoftPcfWgsl, /visibility \/ 9\.0/);
});
