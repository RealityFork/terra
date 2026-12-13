import test from 'node:test';
import assert from 'node:assert/strict';
import { clampedTapCenter, receiverPlaneGradient, receiverPlaneReference, shadowCoordinates } from './terra-receiver-plane-pcf-oracle.ts';

const close = (a: number | undefined, b: number) => { assert.notEqual(a, undefined); assert.ok(Math.abs(a! - b) < 1e-12, String(a)); };

test('screen derivatives recover plane gradient under general and mirrored Jacobians', () => {
  const gradient = receiverPlaneGradient([.01, -.003, .029], [.002, .02, -.056], 1e-10)!;
  close(gradient[0], 2); close(gradient[1], -3);
  const mirrored = receiverPlaneGradient([-.01, -.003, -.011], [-.002, .02, -.064], 1e-10)!;
  close(mirrored[0], 2); close(mirrored[1], -3);
  assert.deepEqual(receiverPlaneGradient([1, 0, 0], [0, 1, 0], 0), [0, 0]);
});

test('WebGPU clip to UV flips v, performs perspective division and rejects invalid w', () => {
  assert.deepEqual(shadowCoordinates([.5, -.5, .25, 2]), [.625, .625, .125]);
  assert.equal(shadowCoordinates([1, 1, 1, 0]), undefined);
  assert.equal(shadowCoordinates([Infinity, 1, 1, 1]), undefined);
});

test('clamped integer taps use actual texel centers including subtexel and borders', () => {
  const uv = [.21, .82] as const, size = [10, 4] as const;
  assert.deepEqual(clampedTapCenter(uv, size, [0, 0]), [.25, .875]);
  assert.deepEqual(clampedTapCenter(uv, size, [-1, 1]), [.15, .875]);
  assert.deepEqual(clampedTapCenter([1, 0], size, [1, -1]), [.95, .125]);
  const center = clampedTapCenter(uv, size, [0, 0])!;
  close(receiverPlaneReference(uv, .4, [2, -3], center, .001), .314);
  assert.equal(clampedTapCenter(uv, [0, 4], [0, 0]), undefined);
});

test('singular, near-singular, nonfinite and overflow conditions return fallback', () => {
  assert.equal(receiverPlaneGradient([1, 1, 1], [2, 2, 3], 1e-8), undefined);
  assert.equal(receiverPlaneGradient([1, 1, 1], [1, 1 + 1e-12, 1], 1e-8), undefined);
  assert.equal(receiverPlaneGradient([Infinity, 0, 1], [0, 1, 1], 1e-8), undefined);
  assert.equal(receiverPlaneGradient([1e308, 0, 1], [0, 1e308, 1], 1e-8), undefined);
  assert.equal(receiverPlaneReference([0, 0], .5, [NaN, 0], [0, 0], 0), undefined);
});

test('explicit production conditioning policy rejects tiny scale and excessive gradient', () => {
  const threshold = 1e-5, minimumScale = 1e-20, maxGradient = 1e4;
  assert.equal(receiverPlaneGradient([1e-14, 0, 0], [0, 1e-14, 0], threshold, minimumScale, maxGradient), undefined);
  assert.equal(receiverPlaneGradient([1, 0, 10001], [0, 1, 0], threshold, minimumScale, maxGradient), undefined);
  assert.deepEqual(receiverPlaneGradient([1, 0, 10000], [0, 1, 0], threshold, minimumScale, maxGradient), [10000, 0]);
});

test('separate blocker remains a shadow and larger bias can cause peter-panning', () => {
  const uv = [.21, .82] as const, center = clampedTapCenter(uv, [10, 4], [0, 0])!;
  const surface = receiverPlaneReference(uv, .4, [2, -3], center, 0)!;
  const selfDepth = surface, blockerDepth = surface - .01;
  const biased = receiverPlaneReference(uv, .4, [2, -3], center, .001)!;
  assert.ok(biased <= selfDepth, 'plane self-comparison passes');
  assert.ok(biased > blockerDepth, 'separate closer blocker still shadows');
  const excessiveBias = receiverPlaneReference(uv, .4, [2, -3], center, .02)!;
  assert.ok(excessiveBias <= blockerDepth, 'excessive bias incorrectly lights blocked point');
});
