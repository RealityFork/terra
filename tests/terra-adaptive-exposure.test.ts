import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import {
  planTerraAdaptiveExposure,
  terraAdaptiveExposureCpu,
  TerraAdaptiveExposureError,
} from '../src/terra/postprocess/adaptive-exposure.ts';

test('adaptive exposure WGSL avoids the reserved target identifier', async () => {
  const source = await readFile(new URL('../src/terra/postprocess/adaptive-exposure.ts', import.meta.url), 'utf8');
  assert.match(source, /let targetExposure=clamp/);
  assert.doesNotMatch(source, /\\b(?:let|var|const)\\s+target\\b/);
});

function flat(width: number, height: number, value: number): Float32Array {
  const rgba = new Float32Array(width * height * 4);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    rgba[pixel * 4] = value;
    rgba[pixel * 4 + 1] = value;
    rgba[pixel * 4 + 2] = value;
    rgba[pixel * 4 + 3] = 1;
  }
  return rgba;
}

test('bounded reduction plan has logarithmic-size scratch storage', () => {
  const tiny = planTerraAdaptiveExposure(8, 8);
  assert.deepEqual(tiny.reductionGroupCounts, [1]);
  assert.equal(tiny.reductionBufferBytes[0], 8);
  assert.equal(tiny.totalTransientBytes, tiny.reductionBufferBytes[0]! + 8 + tiny.parameterBufferBytes);

  const large = planTerraAdaptiveExposure(2048, 1024);
  assert.deepEqual(large.reductionGroupCounts, [8192, 32, 1]);
  assert.equal(large.reductionBufferBytes.reduce((sum, size) => sum + size, 0), 8192 * 8 + 32 * 8 + 8);
  assert.ok(large.totalTransientBytes < 128 * 1024, 'scratch cap stays independent of pixel count except group summaries');
  assert.throws(() => planTerraAdaptiveExposure(8192, 8192), /4194304 pixels/);
  assert.throws(() => planTerraAdaptiveExposure(1024, 1024, 100), /transient bytes/);
});

test('CPU oracle targets key exposure from mean log Rec.709 luminance', () => {
  const result = terraAdaptiveExposureCpu(flat(3, 2, 0.18), 3, 2);
  assert.ok(Math.abs(result.averageLogLuminance - Math.log(0.18)) < 2e-6);
  assert.ok(Math.abs(result.targetExposure - 1) < 2e-5);
  assert.equal(result.exposure, result.targetExposure);
});

test('temporal adaptation is exponential and camera cuts snap to target', () => {
  const config = { keyValue: 0.18, minExposure: 0.1, maxExposure: 8, brightenSpeed: 2, darkenSpeed: 1 };
  const darker = flat(4, 4, 0.09);
  const adapted = terraAdaptiveExposureCpu(darker, 4, 4, config, { deltaSeconds: 0.25 }, 1);
  assert.ok(Math.abs(adapted.targetExposure - 2) < 3e-7);
  assert.ok(Math.abs(adapted.exposure - (1 + (2 - 1) * (1 - Math.exp(-0.5)))) < 2e-6);

  const cut = terraAdaptiveExposureCpu(darker, 4, 4, config, { deltaSeconds: 0, cameraCut: true }, 0.3);
  assert.equal(cut.exposure, cut.targetExposure);
  assert.ok(Math.abs(cut.exposure - 2) < 3e-7);
});

test('exposure clamps dark and bright targets and uses directional speeds', () => {
  const config = { keyValue: 0.18, minExposure: 0.25, maxExposure: 4, brightenSpeed: 3, darkenSpeed: 1 };
  const nearBlack = terraAdaptiveExposureCpu(flat(1, 1, 0), 1, 1, config);
  assert.equal(nearBlack.targetExposure, 4);
  const bright = terraAdaptiveExposureCpu(flat(1, 1, 16), 1, 1, config);
  assert.equal(bright.targetExposure, 0.25);

  const rising = terraAdaptiveExposureCpu(flat(1, 1, 0.09), 1, 1, config, { deltaSeconds: 0.2 }, 1);
  const falling = terraAdaptiveExposureCpu(flat(1, 1, 0.36), 1, 1, config, { deltaSeconds: 0.2 }, 1);
  assert.ok(rising.exposure > 1, 'exposure rises using brightenSpeed');
  assert.ok(falling.exposure < 1, 'exposure falls using darkenSpeed');
});

test('CPU oracle rejects malformed, non-finite and out-of-range inputs', () => {
  assert.throws(() => terraAdaptiveExposureCpu(new Float32Array(3), 1, 1), TerraAdaptiveExposureError);
  const invalid = flat(1, 1, 1);
  invalid[1] = Number.NaN;
  assert.throws(() => terraAdaptiveExposureCpu(invalid, 1, 1), /non-finite/);
  assert.throws(() => terraAdaptiveExposureCpu(flat(1, 1, 1), 1, 1, {}, { deltaSeconds: 2 }), /deltaSeconds/);
  assert.throws(() => terraAdaptiveExposureCpu(flat(1, 1, 1), 1, 1, { brightenSpeed: 100 }), /speeds in/);
  assert.throws(() => terraAdaptiveExposureCpu(flat(1, 1, 1), 1, 1, { minExposure: 10, maxExposure: 2 }), /positive finite f32/);
  assert.throws(() => terraAdaptiveExposureCpu(flat(1, 1, 1), 1, 1, { keyValue: Number.MIN_VALUE }), /positive finite f32/);
});
