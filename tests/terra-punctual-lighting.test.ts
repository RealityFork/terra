import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluatePunctualLighting, PunctualLightingError } from '../src/terra/lighting/punctual-lighting.ts';

const color: readonly [number, number, number] = [0.5, 1, 0.25];

test('directional light uses transformed emission direction and has no distance attenuation', () => {
  const light = { type: 'directional' as const, color, intensity: 4, emissionDirection: [0, 0, -1] as const };
  const near = evaluatePunctualLighting(light, [0, 0, 1]);
  const far = evaluatePunctualLighting(light, [100, -20, 50]);
  const scaledDirection = evaluatePunctualLighting({ ...light, emissionDirection: [0, 0, -3] }, [0, 0, 0]);
  assert.deepEqual(near.directionToLight, [0, 0, 1]);
  assert.deepEqual(scaledDirection.directionToLight, near.directionToLight);
  assert.equal(near.attenuation, 1);
  assert.deepEqual(near.incidentRgb, [2, 4, 1]);
  assert.deepEqual(far, near);
});

test('point light uses inverse-square attenuation and zeroes at its bounded range', () => {
  const light = { type: 'point' as const, color, intensity: 8, position: [0, 0, 0] as const, range: 4 };
  const atTwo = evaluatePunctualLighting(light, [0, 0, 2]);
  assert.equal(atTwo.attenuation, (1 - 0.5 ** 4) / 4);
  assert.deepEqual(atTwo.directionToLight, [0, 0, -1]);
  assert.deepEqual(atTwo.incidentRgb, [0.9375, 1.875, 0.46875]);
  assert.equal(evaluatePunctualLighting(light, [0, 0, 4]).attenuation, 0);
  assert.equal(evaluatePunctualLighting(light, [0, 0, 5]).attenuation, 0);
});

test('unranged point light keeps inverse-square falloff and clamps source singularity safely', () => {
  const light = { type: 'point' as const, color: [1, 1, 1] as const, intensity: 3, position: [0, 0, 0] as const };
  assert.equal(evaluatePunctualLighting(light, [0, 0, 2]).attenuation, 0.25);
  const coincident = evaluatePunctualLighting(light, [0, 0, 0]);
  assert.deepEqual(coincident.directionToLight, [0, 0, 0]);
  assert.equal(coincident.attenuation, 1e12);
  assert.ok(coincident.incidentRgb.every(Number.isFinite));
});

test('spot cone is full inside, quadratic between cones and zero outside', () => {
  const light = {
    type: 'spot' as const, color: [1, 1, 1] as const, intensity: 10,
    position: [0, 0, 0] as const, emissionDirection: [0, 0, -1] as const,
    innerConeAngle: 0, outerConeAngle: Math.PI / 4,
  };
  const center = evaluatePunctualLighting(light, [0, 0, -2]);
  assert.equal(center.attenuation, 0.25);
  assert.deepEqual(center.directionToLight, [0, 0, 1]);
  const boundary = evaluatePunctualLighting(light, [2 * Math.tan(Math.PI / 8), 0, -2]);
  assert.ok(boundary.attenuation > 0 && boundary.attenuation < 0.25);
  assert.equal(evaluatePunctualLighting(light, [4, 0, -1]).attenuation, 0);
});

test('uses a shared angle-width boundary for cosine and narrow-cone interpolation', () => {
  const base = {
    type: 'spot' as const, color: [1, 1, 1] as const, intensity: 1,
    position: [0, 0, 0] as const, emissionDirection: [0, 0, -2] as const,
  };
  const evaluateAtMiddle = (outer: number) => {
    const inner = 0.1;
    const theta = (inner + outer) / 2;
    return evaluatePunctualLighting({ ...base, innerConeAngle: inner, outerConeAngle: outer },
      [2 * Math.sin(theta), 0, -2 * Math.cos(theta)]).attenuation * 4;
  };
  assert.ok(Math.abs(evaluateAtMiddle(0.109) - 0.25) < 1e-5);
  assert.ok(Math.abs(evaluateAtMiddle(0.111) - 0.26315) < 1e-4);
});

test('keeps a legal sub-milliradian spot cone stable when cosine endpoints round together', () => {
  const light = {
    type: 'spot' as const, color: [1, 1, 1] as const, intensity: 1,
    position: [0, 0, 0] as const, emissionDirection: [0, 0, -1] as const,
    innerConeAngle: 0.0001, outerConeAngle: 0.0002,
  };
  const theta = 0.00015;
  const sample = evaluatePunctualLighting(light, [2 * Math.sin(theta), 0, -2 * Math.cos(theta)]);
  assert.ok(Math.abs(sample.attenuation - 0.0625) < 1e-6);
  assert.throws(() => evaluatePunctualLighting({
    ...light, innerConeAngle: 0.1, outerConeAngle: 0.1 + 1e-9,
  }, [0, 0, -2]), /distinct after Float32/);
});

test('rejects invalid vectors, intensity, color, range, cones and Float32 overflow', () => {
  assert.throws(() => evaluatePunctualLighting({
    type: 'directional', color, intensity: 1, emissionDirection: [0, 0, 0],
  }, [0, 0, 0]), PunctualLightingError);
  assert.throws(() => evaluatePunctualLighting({
    type: 'directional', color, intensity: -1, emissionDirection: [0, 0, -1],
  }, [0, 0, 0]), /intensity/);
  assert.throws(() => evaluatePunctualLighting({
    type: 'point', color: [1.1, 0, 0], intensity: 1, position: [0, 0, 0],
  }, [0, 0, 1]), /color components/);
  assert.throws(() => evaluatePunctualLighting({
    type: 'point', color, intensity: 1, position: [0, 0, 0], range: 0,
  }, [0, 0, 1]), /range/);
  assert.throws(() => evaluatePunctualLighting({
    type: 'spot', color, intensity: 1, position: [0, 0, 0],
    emissionDirection: [0, 0, -1], innerConeAngle: 0.5, outerConeAngle: 0.5,
  }, [0, 0, 1]), /spot cone angles/);
  assert.throws(() => evaluatePunctualLighting({
    type: 'point', color, intensity: 1.1e18, position: [0, 0, 0],
  }, [1e-6, 0, 0]), /intensity/);
  assert.throws(() => evaluatePunctualLighting({
    type: 'point', color, intensity: 1, position: [1e19, 0, 0],
  }, [0, 0, 0]), /Float32-safe/);
  for (const range of [1e-50, 1e-45]) {
    assert.throws(() => evaluatePunctualLighting({
      type: 'point', color, intensity: 1, position: [0, 0, 0], range,
    }, [0, 0, 1]), /positive-normal and finite in Float32/);
  }
  assert.doesNotThrow(() => evaluatePunctualLighting({
    type: 'point', color, intensity: 1, position: [0, 0, 0], range: 1.1754943508222875e-38,
  }, [0, 0, 0]));
});
