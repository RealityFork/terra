import assert from 'node:assert/strict';
import test from 'node:test';
import {
  planTerraTextureBloomQuality,
  terraTextureBloomQualityCpu,
} from '../src/terra/postprocess/bloom-texture-quality.ts';

test('quality presets select bounded levels and radii with exact rgba16float byte accounting', () => {
  const low = planTerraTextureBloomQuality(9, 5, 'low');
  const medium = planTerraTextureBloomQuality(9, 5, 'medium');
  const high = planTerraTextureBloomQuality(9, 5, 'high');
  assert.deepEqual(low.levels, [{ width: 5, height: 3 }]);
  assert.equal(low.radius, 2);
  assert.equal(medium.levels.length, 2);
  assert.equal(medium.radius, 3);
  assert.equal(high.levels.length, 3);
  assert.equal(high.radius, 4);
  assert.ok(low.intermediateTextureBytes < medium.intermediateTextureBytes);
  assert.ok(medium.intermediateTextureBytes < high.intermediateTextureBytes);
  assert.equal(low.initialPeakBytes, low.intermediateTextureBytes + 16);
  assert.equal(low.resizePeakBytes, low.intermediateTextureBytes * 2 + 32);
});

test('quality plan rejects cap before GPU work and validates every bound', () => {
  assert.throws(() => planTerraTextureBloomQuality(32, 32, {
    preset: 'high', maxTransientBytes: 1,
  }), /transient bytes/);
  assert.throws(() => planTerraTextureBloomQuality(8192, 8192, 'low'), /4194304 pixels/);
  assert.throws(() => planTerraTextureBloomQuality(4, 4, {
    preset: 'low', levels: 4,
  }), /levels must be in/);
  assert.throws(() => planTerraTextureBloomQuality(4, 4, {
    preset: 'low', radius: 9,
  }), /radius in/);
});

test('custom preset levels preserve odd edges and aggregate each scale once', () => {
  const plan = planTerraTextureBloomQuality(7, 3, {
    preset: 'medium', levels: 3, radius: 0,
  });
  assert.deepEqual(plan.levels, [
    { width: 4, height: 2 }, { width: 2, height: 1 }, { width: 1, height: 1 },
  ]);
  const source = new Float32Array(7 * 3 * 4);
  source[(1 * 7 + 3) * 4] = 8;
  for (let p = 0; p < 21; p++) source[p * 4 + 3] = 0.4;
  const out = terraTextureBloomQualityCpu(source, 7, 3, {
    threshold: 1, knee: 0, intensity: 0.9,
  }, { preset: 'medium', levels: 3, radius: 0 });
  assert.equal(out.glowLevels.length, 3);
  assert.ok(out.glowLevels.every((level) => level.every(Number.isFinite)));
  assert.ok(out.composite[(1 * 7 + 3) * 4]! > source[(1 * 7 + 3) * 4]!);
  for (let p = 0; p < 21; p++) assert.ok(Math.abs(out.composite[p * 4 + 3]! - 0.4) < 1e-7);
});

test('more levels broaden the impulse response while preserving finite HDR bounds', () => {
  const width = 32, height = 16;
  const source = new Float32Array(width * height * 4);
  for (let p = 0; p < width * height; p++) source[p * 4 + 3] = 1;
  source[(8 * width + 16) * 4] = 32;
  const options = { threshold: 1, knee: 0.5, intensity: 1 };
  const low = terraTextureBloomQualityCpu(source, width, height, options, 'low').composite;
  const high = terraTextureBloomQualityCpu(source, width, height, options, 'high').composite;
  const x = 2;
  const lowValue = low[(8 * width + x) * 4]!;
  const highValue = high[(8 * width + x) * 4]!;
  assert.ok(highValue > lowValue, `expected high-quality coarse level to spread more energy, got ${highValue} <= ${lowValue}`);
  assert.ok(high.every(Number.isFinite));
  assert.ok(high.every((value, index) => index % 4 === 3 || (value >= 0 && value <= 65504)));
});

test('total intensity clamps before division across levels, and option boundaries fail closed', () => {
  const width = 8, height = 8;
  const source = new Float32Array(width * height * 4);
  for (let p = 0; p < width * height; p++) source[p * 4 + 3] = 1;
  source[(4 * width + 4) * 4] = 24;
  const limited = terraTextureBloomQualityCpu(source, width, height, {
    threshold: 1, knee: 0.5, intensity: 65504,
  }, 'high').composite;
  const oversized = terraTextureBloomQualityCpu(source, width, height, {
    threshold: 1, knee: 0.5, intensity: 1_000_000,
  }, 'high').composite;
  assert.deepEqual([...oversized], [...limited], 'GPU and CPU both clamp total intensity before splitting across levels');
  assert.throws(() => terraTextureBloomQualityCpu(source, width, height, {
    threshold: 1, knee: 0.5, intensity: -0.01,
  }, 'medium'), /finite non-negative options/);
  assert.throws(() => terraTextureBloomQualityCpu(source, width, height, {
    threshold: 1, knee: 65504.5, intensity: 1,
  }, 'medium'), /knee <= 65504/);
  assert.throws(() => terraTextureBloomQualityCpu(source, width, height, {
    threshold: Number.MAX_VALUE, knee: 0.5, intensity: 1,
  }, 'medium'), /Float32 input/);
  source[0] = Number.NaN;
  assert.throws(() => terraTextureBloomQualityCpu(source, width, height, {
    threshold: 1, knee: 0.5, intensity: 1,
  }, 'medium'), /non-finite value/);
});
