import test from 'node:test';
import assert from 'node:assert/strict';
import {
  composeTerraGltfClearcoatShader,
  evaluateTerraGltfClearcoatDirect,
  TERRA_GLTF_CLEARCOAT_WGSL,
} from '../src/terra/gltf/materials/gltf-clearcoat.ts';

import { clearcoat as faceOn } from './support/terra/lighting/reference.ts';
import { checkClearcoat } from './support/terra/lighting/parity.ts';
import { testWithWebGpu } from './support/terra/node-webgpu.ts';

test('clearcoat matches the face-on Khronos GGX BRDF and Fresnel layering formula', () => {
  const result = evaluateTerraGltfClearcoatDirect(faceOn);
  const effectiveCoat = 0.5 * 0.8;
  const fresnel = 0.04;
  const weight = effectiveCoat * fresnel;
  const alpha = 0.5 ** 2;
  const alphaSquared = alpha ** 2;
  const independentCoatBrdf = 1 / (4 * Math.PI * alphaSquared);
  assert.equal(result.effectiveFactor, effectiveCoat);
  assert.equal(result.effectiveRoughness, 0.5);
  assert.equal(result.alpha, alpha);
  assert.ok(Math.abs(result.fresnel - fresnel) < 1e-14);
  assert.ok(Math.abs(result.layerWeight - weight) < 1e-14);
  assert.ok(Math.abs(result.clearcoatBrdf - independentCoatBrdf) < 1e-12);
  for (let channel = 0; channel < 3; channel += 1) {
    const baseAndEmission = faceOn.baseLayerRadiance[channel]! + faceOn.emissiveRadiance[channel]!;
    const expected = baseAndEmission * (1 - weight) + independentCoatBrdf * weight;
    assert.ok(Math.abs(result.radiance[channel]! - expected) < 1e-12);
  }
});

test('defaults and texture channel multiplication follow the extension contract', () => {
  const defaults = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    clearcoatFactor: undefined,
    clearcoatTextureR: undefined,
    clearcoatRoughnessFactor: undefined,
    clearcoatRoughnessTextureG: undefined,
  });
  assert.equal(defaults.effectiveFactor, 0);
  assert.deepEqual(defaults.radiance, [0.35, 0.225, 0.11]);

  const absentClearcoatTexel = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    clearcoatTextureR: 0,
  });
  assert.equal(absentClearcoatTexel.effectiveFactor, 0);
  assert.deepEqual(absentClearcoatTexel.radiance, [0.35, 0.225, 0.11]);

  const roughnessTexel = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    clearcoatRoughnessTextureG: 0.5,
  });
  assert.equal(roughnessTexel.effectiveRoughness, 0.25);
  assert.notEqual(roughnessTexel.clearcoatBrdf, evaluateTerraGltfClearcoatDirect(faceOn).clearcoatBrdf);
});

test('clearcoat layering attenuates the base and emission by a bounded Fresnel weight', () => {
  const noIncident = [0, 0, 0] as const;
  const faceOnResult = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    clearcoatFactor: 1,
    clearcoatTextureR: 1,
    incidentRadiance: noIncident,
  });
  assert.equal(faceOnResult.layerWeight, 0.04);
  assert.deepEqual(
    faceOnResult.radiance,
    faceOn.baseLayerRadiance.map((value, index) =>
      (value + faceOn.emissiveRadiance[index]!) * 0.96),
  );

  const grazing = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    clearcoatFactor: 1,
    clearcoatTextureR: 1,
    incidentRadiance: noIncident,
    viewDirection: [1, 0, 0],
  });
  assert.equal(grazing.fresnel, 1);
  assert.equal(grazing.layerWeight, 1);
  assert.deepEqual(grazing.radiance, [0, 0, 0]);

  for (const result of [faceOnResult, grazing]) {
    assert.ok(result.layerWeight >= 0 && result.layerWeight <= 1);
    assert.ok(result.radiance.every((channel) => Number.isFinite(channel) && channel >= 0));
  }
});

test('roughness zero uses a finite implementation floor and the direct lobe narrows', () => {
  const atZero = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    baseLayerRadiance: [0, 0, 0],
    emissiveRadiance: [0, 0, 0],
    clearcoatFactor: 1,
    clearcoatTextureR: 1,
    clearcoatRoughnessFactor: 0,
    incidentRadiance: [1, 1, 1],
  });
  const atOne = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    baseLayerRadiance: [0, 0, 0],
    emissiveRadiance: [0, 0, 0],
    clearcoatFactor: 1,
    clearcoatTextureR: 1,
    clearcoatRoughnessFactor: 1,
    incidentRadiance: [1, 1, 1],
  });
  assert.equal(atZero.alpha, 0.0025);
  assert.ok(Number.isFinite(atZero.radiance[0]) && atZero.radiance[0] > atOne.radiance[0]);
  assert.ok(atOne.radiance.every(Number.isFinite));
});

test('scaled directions are invariant and degenerate directions fail closed', () => {
  const scaled = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    clearcoatNormal: [0, 0, 10],
    viewDirection: [0, 0, 5],
    lightDirection: [0, 0, 2],
  });
  assert.ok(Math.abs(scaled.radiance[0] - evaluateTerraGltfClearcoatDirect(faceOn).radiance[0]) < 1e-12);

  const degenerate = evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    clearcoatNormal: [0, 0, 0],
  });
  assert.deepEqual(degenerate.radiance, [0, 0, 0]);
  assert.deepEqual(evaluateTerraGltfClearcoatDirect({
    ...faceOn,
    viewDirection: [1e-30, 0, 0],
  }).radiance, [0, 0, 0]);
});

test('invalid factors and radiance are rejected before evaluation', () => {
  assert.throws(
    () => evaluateTerraGltfClearcoatDirect({ ...faceOn, clearcoatFactor: 1.01 }),
    /clearcoatFactor must be in/,
  );
  assert.throws(
    () => evaluateTerraGltfClearcoatDirect({ ...faceOn, clearcoatTextureR: Number.NaN }),
    /clearcoatTextureR must be finite/,
  );
  assert.throws(
    () => evaluateTerraGltfClearcoatDirect({ ...faceOn, emissiveRadiance: [-1, 0, 0] }),
    /channels must be finite/,
  );
  assert.throws(
    () => evaluateTerraGltfClearcoatDirect({ ...faceOn, incidentRadiance: [Number.POSITIVE_INFINITY, 0, 0] }),
    /channels must be finite/,
  );
});

test('WGSL helper is standalone and composable', () => {
  assert.ok(TERRA_GLTF_CLEARCOAT_WGSL.includes('fn terraGltfClearcoatDirect('));
  const composed = composeTerraGltfClearcoatShader('@compute @workgroup_size(1) fn main() {}');
  assert.ok(composed.startsWith(TERRA_GLTF_CLEARCOAT_WGSL));
  assert.ok(composed.endsWith('@compute @workgroup_size(1) fn main() {}'));
  assert.throws(() => composeTerraGltfClearcoatShader('  '), /non-empty/);
});

testWithWebGpu('WGSL clearcoat computes the same face-on and grazing cases on WebGPU', checkClearcoat);
