import assert from 'node:assert/strict';
import test from 'node:test';
import { packSceneUniform } from './terra-punctual-lighting-demo-uniform.ts';

test('packs mode and outerAmbient to separate WGSL Scene slots', () => {
  const buffer = packSceneUniform({
    viewProjection: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    lightPositionRange: [1, 2, 3, 8],
    emissionInner: [0, 0, -1, 0.2],
    colorIntensity: [1, 0.8, 0.6, 12],
    mode: 2,
    outerAngle: 0.6,
    ambient: 0.075,
  });
  assert.equal(buffer.byteLength, 144);
  const f = new Float32Array(buffer);
  const u = new Uint32Array(buffer);
  assert.equal(u[28], 2);
  assert.deepEqual(Array.from(u.slice(29, 32)), [0, 0, 0]);
  assert.ok(Math.abs(f[32]! - 0.6) < 1e-7);
  assert.ok(Math.abs(f[33]! - 0.075) < 1e-7);
  assert.deepEqual(Array.from(f.slice(34, 36)), [0, 0]);
});

test('rejects malformed uniform inputs before GPU upload', () => {
  const valid = {
    viewProjection: new Float32Array(16),
    lightPositionRange: [0, 0, 0, 4] as const,
    emissionInner: [0, 0, -1, 0.1] as const,
    colorIntensity: [1, 1, 1, 1] as const,
    mode: 1 as const,
    outerAngle: 0.3,
    ambient: 0.05,
  };
  assert.throws(() => packSceneUniform({ ...valid, mode: 3 as 1 }), /mode/);
  assert.throws(() => packSceneUniform({ ...valid, outerAngle: Number.NaN }), /finite/);
  assert.throws(() => packSceneUniform({ ...valid, viewProjection: new Float32Array(15) }), /16 finite/);
});
