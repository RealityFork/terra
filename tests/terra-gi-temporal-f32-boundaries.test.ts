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
  depths: readonly number[] = Array<number>(width * height).fill(0.5),
  normalValues: readonly number[] = Array.from({ length: width * height * 3 }, (_, index) =>
    index % 3 === 2 ? 1 : 0),
): TerraTemporalRadianceFrame {
  const radiance = new Float32Array(width * height * 4);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    radiance.set([rgb[pixel * 3]!, rgb[pixel * 3 + 1]!, rgb[pixel * 3 + 2]!, 1], pixel * 4);
  }
  return {
    width,
    height,
    radiance,
    depth: new Float32Array(depths),
    normals: new Float32Array(normalValues),
  };
}

test('normal threshold equality follows f32 WGSL semantics', () => {
  const current = frame(1, 1, [1, 1, 1], [0.5], [0, 0, 1]);
  const history = frame(1, 1, [0, 0, 0], [0.5], [0.6, 0, 0.8]);
  const result = accumulateTerraTemporalRadiance({ current, history }, {
    normalDotThreshold: 0.8,
    historyWeight: 0.5,
    neighborhoodClampExpansion: 1,
  });

  // The normalized f32 normals have dot exactly f32(0.8) on the GPU; equality accepts history.
  assert.equal(result.acceptedHistory[0], 1);
  assert.equal(result.radiance[0], 0.5);
});

test('reprojection multiplies f32 UV by history width with f32 rounding', () => {
  const current = frame(1, 1, [1, 1, 1]);
  const historyRgb = Array<number>(18).fill(0);
  historyRgb[15] = 10;
  historyRgb[16] = 10;
  historyRgb[17] = 10;
  const history = frame(6, 1, historyRgb);
  const u = Math.fround(5 / 6);
  assert.equal(u * 6, 4.9999998807907104);
  assert.equal(Math.fround(u * 6), 5);

  const result = accumulateTerraTemporalRadiance({
    current,
    history,
    historyUv: new Float32Array([u, 0.5]),
  }, { historyWeight: 0.5, neighborhoodClampExpansion: 100 });

  // f32(u * 6) selects the sixth texel (index 5), whose red radiance is 10.
  assert.equal(result.acceptedHistory[0], 1);
  assert.equal(result.radiance[0], 5.5);
});

test('neighborhood upper clamp and blend use f32 arithmetic', () => {
  const currentValue = 95.51859283447266;
  const historyValue = 96.03899383544922;
  const expansion = 0.5203987956047058;
  const historyWeight = 0.894919216632843;
  assert.equal(Math.fround(currentValue + Math.fround(expansion)), historyValue);

  const current = frame(1, 1, [currentValue, currentValue, currentValue]);
  const history = frame(1, 1, [historyValue, historyValue, historyValue]);
  const result = accumulateTerraTemporalRadiance({ current, history }, {
    historyWeight,
    neighborhoodClampExpansion: expansion,
  });

  // f32 upper expansion rounds to the history sample, so it remains unclamped.
  assert.equal(result.acceptedHistory[0], 1);
  assert.equal(result.radiance[0], 95.98431396484375);
});
