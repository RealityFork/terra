import assert from 'node:assert/strict';
import test from 'node:test';
import { terraTextureBloomCpu, type TerraTextureBloomOptions } from '../src/terra/postprocess/bloom-texture.ts';

const options: TerraTextureBloomOptions = { threshold: 1, knee: 0.5, radius: 2, intensity: 0.8 };

test('zero intensity keeps linear RGB and alpha unchanged', () => {
  const source = new Float32Array([
    0.25, 0.4, 1.5, 0.2,
    2.5, 0.1, 0.3, 0.8,
    0, 0, 0, 0,
    1, 1, 1, 1,
  ]);
  const result = terraTextureBloomCpu(source, 2, 2, { ...options, intensity: 0 });
  assert.deepEqual(result.composite, source);
  assert.equal(result.halfWidth, 1);
  assert.equal(result.halfHeight, 1);
});

test('bright impulse spreads with finite non-negative energy and preserves source alpha', () => {
  const source = new Float32Array(8 * 8 * 4);
  for (let i = 0; i < 64; i++) source[i * 4 + 3] = (i % 5) / 4;
  source[(3 * 8 + 3) * 4] = 8;
  source[(3 * 8 + 3) * 4 + 3] = 0.37;
  const result = terraTextureBloomCpu(source, 8, 8, options);
  const center = (3 * 8 + 3) * 4;
  const neighbor = (3 * 8 + 5) * 4;
  assert.ok(result.composite[center]! > source[center]!);
  assert.ok(result.composite[neighbor]! > source[neighbor]!);
  for (let i = 0; i < result.composite.length; i++) assert.ok(Number.isFinite(result.composite[i]!));
  for (let i = 0; i < source.length; i += 4) assert.equal(result.composite[i + 3], source[i + 3]);
});

test('odd dimensions downsample partial edge blocks without dropping finite pixels', () => {
  const source = new Float32Array(5 * 3 * 4);
  for (let pixel = 0; pixel < 15; pixel++) {
    source[pixel * 4] = pixel === 14 ? 12 : 0;
    source[pixel * 4 + 3] = 1;
  }
  const result = terraTextureBloomCpu(source, 5, 3, options);
  assert.equal(result.halfWidth, 3);
  assert.equal(result.halfHeight, 2);
  assert.ok(result.glow.some((value) => value > 0));
  assert.ok(result.composite.every(Number.isFinite));
});

test('clamped separable blur retains energy at the boundary', () => {
  const source = new Float32Array(4 * 4 * 4);
  source[0] = 7;
  const result = terraTextureBloomCpu(source, 4, 4, { ...options, radius: 1, intensity: 1 });
  const edge = result.glow[0]!;
  const far = result.glow[(1 * result.halfWidth + 1) * 4]!;
  assert.ok(edge > 0);
  assert.ok(edge >= far);
});

test('knee stays within rgba16float range so threshold extraction cannot overflow its intermediate', () => {
  const source = new Float32Array([1, 0, 0, 1]);
  const result = terraTextureBloomCpu(source, 1, 1, { threshold: 0, knee: 65504, radius: 0, intensity: 1 });
  assert.ok(result.glow.every(Number.isFinite));
  assert.ok(result.composite.every(Number.isFinite));
  assert.throws(
    () => terraTextureBloomCpu(source, 1, 1, { threshold: 0, knee: 65505, radius: 0, intensity: 1 }),
    /knee must be in \[0, 65504\]/,
  );
});

test('additive composite saturates at finite rgba16float RGB while preserving alpha', () => {
  const source = new Float32Array([65504, 65504, 65504, 0.37]);
  const result = terraTextureBloomCpu(source, 1, 1, { threshold: 1, knee: 0.5, radius: 0, intensity: 4 });
  assert.deepEqual([...result.composite.slice(0, 3)], [65504, 65504, 65504]);
  assert.ok(Math.abs(result.composite[3]! - 0.37) < 1e-6);
  assert.ok(result.composite.every(Number.isFinite));
});
