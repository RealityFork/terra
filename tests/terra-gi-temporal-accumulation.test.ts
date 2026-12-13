import assert from 'node:assert/strict';
import test from 'node:test';
import {
  accumulateTerraTemporalRadiance,
  type TerraTemporalRadianceFrame,
} from '../src/terra/gi/temporal/gi-temporal-accumulation.ts';

function frame(
  width: number,
  height: number,
  rgb: readonly number[],
  depth: readonly number[] = Array<number>(width * height).fill(0.5),
  normals: readonly number[] = Array<number>(width * height * 3).fill(0).map((_, index) => index % 3 === 2 ? 1 : 0),
  alpha: readonly number[] = Array<number>(width * height).fill(1),
): TerraTemporalRadianceFrame {
  const radiance = new Float32Array(width * height * 4);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    radiance.set([rgb[pixel * 3]!, rgb[pixel * 3 + 1]!, rgb[pixel * 3 + 2]!, alpha[pixel]!], pixel * 4);
  }
  return { width, height, radiance, depth: new Float32Array(depth), normals: new Float32Array(normals) };
}

test('steady current radiance converges as compatible history is accumulated', () => {
  const current = frame(1, 1, [1, 0.5, 0.25]);
  let history = frame(1, 1, [0, 0, 0]);
  const options = { historyWeight: 0.75, neighborhoodClampExpansion: 2 };
  const first = accumulateTerraTemporalRadiance({ current, history }, options);
  const second = accumulateTerraTemporalRadiance({
    current,
    history: { ...history, radiance: first.radiance },
  }, options);
  assert.deepEqual([...first.radiance.slice(0, 3)], [0.25, 0.125, 0.0625]);
  assert.deepEqual([...second.radiance.slice(0, 3)], [0.4375, 0.21875, 0.109375]);
  assert.equal(first.acceptedHistory[0], 1);
  assert.ok(second.radiance[0]! > first.radiance[0]! && second.radiance[0]! < current.radiance[0]!);
  history = { ...history, radiance: second.radiance };
  assert.equal(history.radiance[3], 1);
});

test('depth and normal disocclusion reject history and keep current RGB', () => {
  const current = frame(2, 1, [1, 2, 3, 4, 5, 6], [0.2, 0.8], [0, 0, 1, 0, 0, 1]);
  const history = frame(2, 1, [9, 9, 9, 8, 8, 8], [0.8, 0.2], [0, 0, -1, 0, 0, -1]);
  const result = accumulateTerraTemporalRadiance(
    { current, history },
    { historyWeight: 0.9, depthThreshold: 0.05, normalDotThreshold: 0.8 },
  );
  assert.deepEqual([...result.acceptedHistory], [0, 0]);
  assert.deepEqual([...result.radiance], [...current.radiance]);
});

test('caller reprojection coordinates follow camera motion to different history texels', () => {
  const current = frame(2, 1, [10, 10, 10, 20, 20, 20], [0.8, 0.2], [0, 0, 1, 0, 0, 1]);
  const history = frame(2, 1, [2, 2, 2, 8, 8, 8], [0.2, 0.8], [0, 0, 1, 0, 0, 1]);
  const result = accumulateTerraTemporalRadiance(
    { current, history, historyUv: new Float32Array([0.75, 0.5, 0.25, 0.5]) },
    { historyWeight: 0.5, depthThreshold: 0.01, neighborhoodClampExpansion: 20 },
  );
  assert.deepEqual([...result.acceptedHistory], [1, 1]);
  assert.deepEqual([...result.radiance.filter((_, index) => index % 4 !== 3)], [9, 9, 9, 11, 11, 11]);
});

test('out-of-bounds reprojected UVs reject history without sampling or changing current', () => {
  const current = frame(2, 1, [1, 1, 1, 2, 2, 2]);
  const history = frame(2, 1, [50, 50, 50, 60, 60, 60]);
  const result = accumulateTerraTemporalRadiance(
    { current, history, historyUv: new Float32Array([-0.01, 0.5, 1, 0.5]) },
  );
  assert.deepEqual([...result.acceptedHistory], [0, 0]);
  assert.deepEqual([...result.radiance], [...current.radiance]);
});

test('3x3 neighborhood clamp bounds old radiance and current alpha remains unchanged', () => {
  const current = frame(3, 3, Array<number>(27).fill(1), undefined, undefined, Array.from({ length: 9 }, (_, i) => i / 10));
  const history = frame(3, 3, Array<number>(27).fill(100), undefined, undefined, Array<number>(9).fill(0.2));
  const result = accumulateTerraTemporalRadiance(
    { current, history },
    { historyWeight: 0.9, neighborhoodClampExpansion: 0 },
  );
  for (let pixel = 0; pixel < 9; pixel += 1) {
    assert.equal(result.acceptedHistory[pixel], 1);
    assert.deepEqual([...result.radiance.slice(pixel * 4, pixel * 4 + 3)], [1, 1, 1]);
    assert.equal(result.radiance[pixel * 4 + 3], current.radiance[pixel * 4 + 3]);
  }
  assert.ok(result.radiance.every(Number.isFinite));
});

test('depth-threshold comparison follows Float32 uniform and subtraction precision', () => {
  const current = frame(1, 1, [1, 1, 1], [0.1]);
  const history = frame(1, 1, [2, 2, 2], [0]);
  const result = accumulateTerraTemporalRadiance(
    { current, history },
    { historyWeight: 0.5, depthThreshold: 0.1, neighborhoodClampExpansion: 2 },
  );
  assert.equal(result.acceptedHistory[0], 1);
  assert.ok(result.radiance[0]! > current.radiance[0]!);
  assert.throws(() => accumulateTerraTemporalRadiance(
    { current, history },
    { neighborhoodClampExpansion: Number.MAX_VALUE },
  ), /Float32/);
});

test('history weight is bounded and invalid non-finite input is rejected', () => {
  const current = frame(1, 1, [1, 1, 1]);
  const history = frame(1, 1, [2, 2, 2]);
  assert.throws(() => accumulateTerraTemporalRadiance({ current, history }, { historyWeight: 1 }), /historyWeight/);
  const invalidRadiance = current.radiance.slice();
  invalidRadiance[0] = Number.POSITIVE_INFINITY;
  assert.throws(() => accumulateTerraTemporalRadiance({ current: { ...current, radiance: invalidRadiance } }), /finite/);
  const invalidAlpha = history.radiance.slice();
  invalidAlpha[3] = 1.1;
  assert.throws(() => accumulateTerraTemporalRadiance({ current, history: { ...history, radiance: invalidAlpha } }), /alpha/);
});
