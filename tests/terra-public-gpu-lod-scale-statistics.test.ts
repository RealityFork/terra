import test from 'node:test';
import assert from 'node:assert/strict';
import { summarizeScaleWallSamples } from './terra-public-gpu-lod-scale-statistics.ts';

test('short smoke reports ordered raw wall samples and median, min and max', () => {
  const samples = [5, 1, 4, 2, 3];
  assert.deepEqual(summarizeScaleWallSamples(samples), {
    n: 5, rawMs: [5, 1, 4, 2, 3], medianMs: 3, minMs: 1, maxMs: 5,
  });
  assert.deepEqual(samples, [5, 1, 4, 2, 3]);
  assert.equal(summarizeScaleWallSamples([10, 2, 8, 4]).medianMs, 6);
  assert.throws(() => summarizeScaleWallSamples([]), /non-empty/);
  assert.throws(() => summarizeScaleWallSamples([NaN]), /finite/);
});
