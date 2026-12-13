import assert from 'node:assert/strict';
import test from 'node:test';
import { accumulateTerraTemporalRadiance } from '../src/terra/gi/temporal/gi-temporal-accumulation.ts';
import {
  makeTemporalQualityInitialHistory,
  makeTemporalQualityMovingEdge,
  makeTemporalQualityNoisyFrame,
  TEMPORAL_QUALITY_FRAMES,
  TEMPORAL_QUALITY_HEIGHT,
  TEMPORAL_QUALITY_OPTIONS,
  TEMPORAL_QUALITY_WIDTH,
} from './terra-gi-temporal-quality-fixtures.ts';

function populationVariance(values: readonly number[]): number {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
}

test('deterministic constant signal noise has lower temporal output variance than raw observations', () => {
  let history = makeTemporalQualityInitialHistory();
  const rawRed: number[] = [];
  const accumulatedRed: number[] = [];
  for (let frameIndex = 0; frameIndex < TEMPORAL_QUALITY_FRAMES; frameIndex += 1) {
    const current = makeTemporalQualityNoisyFrame(frameIndex);
    const output = accumulateTerraTemporalRadiance({ current, history }, TEMPORAL_QUALITY_OPTIONS);
    for (let pixel = 0; pixel < TEMPORAL_QUALITY_WIDTH * TEMPORAL_QUALITY_HEIGHT; pixel += 1) {
      rawRed.push(current.radiance[pixel * 4]!);
      accumulatedRed.push(output.radiance[pixel * 4]!);
      assert.equal(output.acceptedHistory[pixel], 1);
    }
    history = { ...current, radiance: output.radiance };
  }
  const rawVariance = populationVariance(rawRed);
  const accumulatedVariance = populationVariance(accumulatedRed);
  assert.ok(rawVariance > 0.05, 'fixture needs measurable deterministic input noise');
  assert.ok(accumulatedVariance < rawVariance * 0.2,
    'temporal output variance should be materially lower than unaccumulated observations');
  assert.ok(history.radiance.every(Number.isFinite));
});

test('a moving depth edge rejects history in disoccluded pixels without smearing foreground radiance', () => {
  const { current, history } = makeTemporalQualityMovingEdge();
  const result = accumulateTerraTemporalRadiance({ current, history }, TEMPORAL_QUALITY_OPTIONS);

  for (let y = 0; y < TEMPORAL_QUALITY_HEIGHT; y += 1) {
    for (let x = 0; x < TEMPORAL_QUALITY_WIDTH; x += 1) {
      const pixel = y * TEMPORAL_QUALITY_WIDTH + x;
      if (x === 2 || x === 3) {
        assert.equal(result.acceptedHistory[pixel], 0, 'new foreground depth must reject old background history');
        assert.equal(result.radiance[pixel * 4], current.radiance[pixel * 4],
          'rejected disocclusion pixel must retain current foreground radiance');
      } else {
        assert.equal(result.acceptedHistory[pixel], 1, 'unchanged depth region should retain compatible history');
      }
    }
  }
});
