import assert from 'node:assert/strict';
import test from 'node:test';
import { terraBloomCpu, validateTerraBloom, TerraBloomError, type TerraBloomOptions } from '../src/terra/postprocess/bloom.ts';
const options: TerraBloomOptions = { threshold: 1, knee: 0.5, radius: 2, intensity: 1 };
const image = (w: number, h: number, value: number) => new Float32Array(w * h * 4).fill(value);
test('uniform above-threshold field stays uniform through normalized blur', () => {
  const src = image(8, 8, 2);
  const result = terraBloomCpu(src, 8, 8, options);
  for (let i = 0; i < result.glow.length; i += 4) {
    assert.ok(Math.abs(result.glow[i]! - 1) < 1e-6);
    assert.ok(Math.abs(result.glow[i + 1]! - 1) < 1e-6);
    assert.equal(result.composite[i], 3);
  }
});
test('interior impulse preserves low-resolution blur energy and boundary field remains finite', () => {
  const src = image(16, 16, 0);
  const at = (8 * 16 + 8) * 4; src[at] = 5; src[at + 1] = 5; src[at + 2] = 5;
  const result = terraBloomCpu(src, 16, 16, { ...options, threshold: 0, knee: 0, radius: 2 });
  const sum = (arr: Float32Array) => { let n = 0; for (let i = 0; i < arr.length; i += 4) n += arr[i]!; return n; };
  assert.ok(sum(result.glow) > 0);
  assert.ok(Math.abs(sum(result.glow) - 1.25) < 1e-5); // 5/4 after 2x2 average.
  const edge = terraBloomCpu(image(8, 8, 2), 8, 8, options);
  assert.ok([...edge.glow].every(Number.isFinite));
});
test('preserves HDR values and zero intensity leaves composite unchanged', () => {
  const src = image(4, 4, 8);
  const result = terraBloomCpu(src, 4, 4, { ...options, intensity: 0 });
  assert.equal(result.glow[0], 7);
  assert.deepEqual(result.composite, src);
});
test('rejects odd/oversized dimensions, bad data, options and device limits', () => {
  assert.throws(() => terraBloomCpu(image(3, 4, 0), 3, 4, options), TerraBloomError);
  assert.throws(() => terraBloomCpu(new Float32Array([NaN]), 2, 2, options), /length/);
  const bad = image(2, 2, 0); bad[2] = NaN;
  assert.throws(() => terraBloomCpu(bad, 2, 2, options), /finite Float32/);
  assert.throws(() => terraBloomCpu(image(2, 2, 0), 2, 2, { ...options, radius: 9 }), /radius/);
  assert.throws(() => validateTerraBloom(image(4, 4, 0), 4, 4, options, {
    maxBufferSize: 16, maxStorageBufferBindingSize: 16, maxComputeWorkgroupsPerDimension: 1,
  }), /limits/);
});
test('rejects missing and malformed runtime arguments with TerraBloomError', () => {
  const src = image(2, 2, 0);
  assert.throws(
    () => validateTerraBloom(null as unknown as ArrayLike<number>, 2, 2, options),
    TerraBloomError,
  );
  assert.throws(
    () => validateTerraBloom(undefined as unknown as ArrayLike<number>, 2, 2, options),
    TerraBloomError,
  );
  assert.throws(
    () => validateTerraBloom(src, 2, 2, null as unknown as TerraBloomOptions),
    TerraBloomError,
  );
  assert.throws(
    () => validateTerraBloom(src, 2, 2, undefined as unknown as TerraBloomOptions),
    TerraBloomError,
  );
  assert.throws(
    () => validateTerraBloom({ length: NaN } as ArrayLike<number>, 2, 2, options),
    /array-like object/,
  );
});

test('GPU limits must each be positive safe integers', () => {
  const src = image(2, 2, 0);
  const valid = {
    maxBufferSize: 1024,
    maxStorageBufferBindingSize: 1024,
    maxComputeWorkgroupsPerDimension: 8,
  };
  for (const invalid of [NaN, Infinity, 0, -1, 1.5, Number.MAX_SAFE_INTEGER + 1]) {
    for (const key of Object.keys(valid) as (keyof typeof valid)[]) {
      const limits = { ...valid, [key]: invalid } as unknown as Parameters<typeof validateTerraBloom>[4];
      assert.throws(() => validateTerraBloom(src, 2, 2, options, limits), /positive safe integers/);
    }
  }
  assert.throws(
    () => validateTerraBloom(src, 2, 2, options, null as unknown as Parameters<typeof validateTerraBloom>[4]),
    /limits must be a non-null object/,
  );
});

test('bloom preserves straight alpha while RGB glow can spread under zero alpha', () => {
  const src = new Float32Array(4 * 4 * 4);
  for (let pixel = 0; pixel < 16; pixel++) src[pixel * 4 + 3] = pixel % 2 === 1 ? 0 : 0.25;
  src[0] = 4;
  const result = terraBloomCpu(src, 4, 4, { threshold: 0, knee: 0, radius: 1, intensity: 1 });
  for (let i = 3; i < src.length; i += 4) assert.equal(result.composite[i], src[i]);
  const transparentPixel = (1 * 4 + 1) * 4;
  assert.equal(result.composite[transparentPixel + 3], 0);
  assert.ok(result.composite[transparentPixel]! > 0);
});

test('threshold suppresses dim light and soft knee admits a smooth sub-threshold contribution', () => {
  const src = image(2, 2, 0.9);
  const hard = terraBloomCpu(src, 2, 2, { threshold: 1, knee: 0, radius: 0, intensity: 1 });
  const soft = terraBloomCpu(src, 2, 2, { threshold: 1, knee: 0.5, radius: 0, intensity: 1 });
  assert.equal(hard.glow[0], 0);
  assert.ok(soft.glow[0]! > 0);
});
