import test from 'node:test';
import assert from 'node:assert/strict';
import { dielectric as faceOn, referenceDirectLight } from './support/terra/lighting/reference.ts';
import { compareSamples, type LightingProbe } from './support/terra/lighting/readback.ts';
import { checkDirectLighting } from './support/terra/lighting/parity.ts';
import { testWithWebGpu } from './support/terra/node-webgpu.ts';

test('independent direct-light reference has the expected face-on dielectric response', () => {
  const result = referenceDirectLight(faceOn);
  const f0 = 0.04;
  const expected = (0.8 * (1 - f0) / Math.PI + f0 * 0.25 / (Math.PI * 0.4096)) * (1 - 1e-4) ** 2;
  assert.ok(Math.abs(result[0] - expected) < 1e-10);
  assert.ok(result[0] > result[1] && result[1] > result[2]);
  assert.ok(result.every(Number.isFinite));
});

test('independent reference respects metallic diffuse suppression and inverse-square falloff', () => {
  const dielectric = referenceDirectLight(faceOn);
  const metal = referenceDirectLight({ ...faceOn, metallic: 1 });
  const farther = referenceDirectLight({ ...faceOn, distanceToLight: 2 });
  assert.ok(dielectric[0] > metal[0], 'dielectric retains a diffuse response');
  assert.ok(metal.every((value) => value > 0), 'the metal retains specular response');
  const nearAttenuation = (1 - (1 / 10) ** 4) ** 2;
  const farAttenuation = (1 - (2 / 10) ** 4) ** 2;
  assert.ok(Math.abs(farther[0] / dielectric[0] - (farAttenuation / nearAttenuation) / 4) < 1e-10);
});

test('independent reference returns black outside range and for degenerate directions', () => {
  assert.deepEqual(referenceDirectLight({ ...faceOn, distanceToLight: 10 }), [0, 0, 0]);
  assert.deepEqual(referenceDirectLight({ ...faceOn, lightRange: 0 }), [0, 0, 0]);
  assert.deepEqual(referenceDirectLight({ ...faceOn, normal: [0, 0, 0] }), [0, 0, 0]);
  assert.deepEqual(referenceDirectLight({ ...faceOn, lightRadiance: [Number.NaN, 1, 1] }), [0, 0, 0]);
});

test('direct light retains a finite GGX peak at the minimum perceptual roughness', () => {
  const peak = referenceDirectLight({ ...faceOn, roughness: 0.05, metallic: 1 });
  for (const i of [0, 1, 2]) {
    const target = faceOn.baseColor[i] * (1 - 1e-4) ** 2 / (4 * Math.PI * 0.05 ** 4);
    assert.ok(Math.abs(peak[i] / target - 1) < 1e-12);
  }
});

test('black lighting samples require a written sentinel and exactly zero RGB', () => {
  const black: LightingProbe = { name: 'edge', expected: [0, 0, 0], absolute: 0, expression: '' };
  compareSamples([black], new Float32Array([0, 0, 0, 1]));
  assert.throws(() => compareSamples([black], new Float32Array(4)), /edge did not write/);
  assert.throws(() => compareSamples([black], new Float32Array([0, 0, 1e-8, 1])), /edge B/);
});

test('lighting readback rejects non-finite values and respects both error bounds', () => {
  const probe: LightingProbe = { name: 'peak', expected: [500, 0, 1], absolute: 1e-5, relative: 1e-4, expression: '' };
  compareSamples([probe], new Float32Array([500.04, 5e-6, 1, 1]));
  for (const value of [500.06, NaN, Infinity]) {
    assert.throws(() => compareSamples([probe], new Float32Array([value, 0, 1, 1])), /peak R/);
  }
  assert.throws(() => compareSamples([probe], new Float32Array([500, 2e-5, 1, 1])), /peak G/);
});

testWithWebGpu('WGSL compiles and runs on an available WebGPU adapter', checkDirectLighting);
