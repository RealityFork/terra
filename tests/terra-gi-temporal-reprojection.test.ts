import assert from 'node:assert/strict';
import test from 'node:test';
import {
  accumulateTerraTemporalRadiance,
  type TerraTemporalRadianceFrame,
} from '../src/terra/gi/temporal/gi-temporal-accumulation.ts';
import {
  createTerraTemporalHistoryUvFromMotion,
  TERRA_TEMPORAL_REPROJECTION_MAX_PIXELS,
} from '../src/terra/gi/temporal/gi-temporal-reprojection.ts';

function frame(width: number, height: number, rgb: readonly number[]): TerraTemporalRadianceFrame {
  const pixels = width * height;
  const radiance = new Float32Array(pixels * 4);
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    radiance.set([rgb[pixel * 3]!, rgb[pixel * 3 + 1]!, rgb[pixel * 3 + 2]!, 1], pixel * 4);
  }
  const normals = new Float32Array(pixels * 3);
  for (let pixel = 0; pixel < pixels; pixel += 1) normals[pixel * 3 + 2] = 1;
  return {
    width,
    height,
    radiance,
    depth: new Float32Array(pixels).fill(0.5),
    normals,
  };
}

test('pixel motion converts to normalized previous-frame UVs and reprojects to the expected history texels', () => {
  const motion = new Float32Array([1, 0, -1, 0]);
  const historyUv = createTerraTemporalHistoryUvFromMotion(2, 1, motion);
  assert.deepEqual([...historyUv], [0.75, 0.5, 0.25, 0.5]);

  const current = frame(2, 1, [10, 10, 10, 20, 20, 20]);
  const history = frame(2, 1, [2, 2, 2, 8, 8, 8]);
  const result = accumulateTerraTemporalRadiance(
    { current, history, historyUv },
    { historyWeight: 0.5, neighborhoodClampExpansion: 20 },
  );
  assert.deepEqual([...result.acceptedHistory], [1, 1]);
  assert.deepEqual([...result.radiance.filter((_, index) => index % 4 !== 3)], [9, 9, 9, 11, 11, 11]);
});

test('out-of-bounds motion remains out of bounds and the temporal filter rejects it', () => {
  const historyUv = createTerraTemporalHistoryUvFromMotion(2, 1, new Float32Array([-1, 0, 0, 0]));
  assert.deepEqual([...historyUv], [-0.25, 0.5, 0.75, 0.5]);

  const current = frame(2, 1, [1, 1, 1, 2, 2, 2]);
  const history = frame(2, 1, [50, 50, 50, 60, 60, 60]);
  const result = accumulateTerraTemporalRadiance({ current, history, historyUv });
  assert.deepEqual([...result.acceptedHistory], [0, 1]);
  assert.deepEqual([...result.radiance.slice(0, 4)], [...current.radiance.slice(0, 4)]);
});

test('history reset/camera cut ignores old UVs and retains only the current frame', () => {
  const current = frame(2, 1, [3, 4, 5, 6, 7, 8]);
  // A caller reset is represented by not supplying prior history. In that case
  // stale motion coordinates must not be passed to the accumulation operation.
  const result = accumulateTerraTemporalRadiance({ current });
  assert.deepEqual([...result.acceptedHistory], [0, 0]);
  assert.deepEqual([...result.radiance], [...current.radiance]);
});

test('validates dimensions, motion storage, finite vectors, and the pixel cap', () => {
  assert.throws(() => createTerraTemporalHistoryUvFromMotion(0, 1, new Float32Array()), /positive safe integers/);
  assert.throws(() => createTerraTemporalHistoryUvFromMotion(2, 1, new Float32Array(2)), /two Float32/);
  assert.throws(() => createTerraTemporalHistoryUvFromMotion(1, 1, new Float32Array([Number.NaN, 0])), /finite/);
  assert.throws(
    () => createTerraTemporalHistoryUvFromMotion(TERRA_TEMPORAL_REPROJECTION_MAX_PIXELS + 1, 1, new Float32Array()),
    /pixel count exceeds/,
  );
});
