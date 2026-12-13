import assert from 'node:assert/strict';
import test from 'node:test';
import { sortTransparentBackToFront, type TransparentSortEntry } from '../src/terra/materials/transparency-sort.ts';

function transform(z: number, x = 0): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, 0, z, 1,
  ]);
}

function entry(stableKey: string, z: number, x = 0): TransparentSortEntry {
  return { stableKey, localCenter: [0, 0, 0], modelMatrix: transform(z, x) };
}

test('transparent primitive centers sort far-to-near along camera forward', () => {
  const input = [entry('middle', -4), entry('near', -1), entry('far', -8)];
  const sorted = sortTransparentBackToFront(input, [0, 0, 0], [0, 0, -2]);
  assert.deepEqual(sorted.map((item) => item.stableKey), ['far', 'middle', 'near']);
});

test('sorting recomputes transformed centers after an animated model matrix update', () => {
  const moving = entry('moving', -2);
  const fixed = entry('fixed', -5);
  assert.deepEqual(sortTransparentBackToFront([moving, fixed], [0, 0, 0], [0, 0, -1]).map((item) => item.stableKey), ['fixed', 'moving']);
  const moved = { ...moving, modelMatrix: transform(-9) };
  assert.deepEqual(sortTransparentBackToFront([moved, fixed], [0, 0, 0], [0, 0, -1]).map((item) => item.stableKey), ['moving', 'fixed']);
});

test('equal-depth entries use stable keys rather than input jitter', () => {
  const input = [entry('zeta', -3), entry('alpha', -3), entry('beta', -3)];
  assert.deepEqual(sortTransparentBackToFront(input, [0, 0, 0], [0, 0, -1]).map((item) => item.stableKey), ['alpha', 'beta', 'zeta']);
});

test('sorting rejects degenerate camera axes and non-finite centers', () => {
  assert.throws(() => sortTransparentBackToFront([entry('one', -1)], [0, 0, 0], [0, 0, 0]), /non-zero camera forward/);
  assert.throws(() => sortTransparentBackToFront([entry('bad', NaN)], [0, 0, 0], [0, 0, -1]), /finite world range/);
});
