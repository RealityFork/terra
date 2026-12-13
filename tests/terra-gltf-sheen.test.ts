import test from 'node:test';
import assert from 'node:assert/strict';
import {
  composeTerraGltfSheenShader,
  evaluateTerraGltfSheenDirect,
  estimateTerraGltfSheenDirectionalAlbedo,
  terraGltfSheenCharlieDistribution,
  terraGltfSheenVisibility,
  TERRA_GLTF_SHEEN_WGSL,
} from '../src/terra/gltf/materials/gltf-sheen.ts';

import { sheen as angled } from './support/terra/lighting/reference.ts';
import { checkSheen } from './support/terra/lighting/parity.ts';
import { testWithWebGpu } from './support/terra/node-webgpu.ts';

function independentAlbedoIntegral(noV: number, roughness: number): number {
  const muSteps = 96;
  const phiSteps = 192;
  const alpha = Math.max(roughness * roughness, 0.01);
  const view = [Math.sqrt(1 - noV * noV), 0, noV] as const;
  let sum = 0;
  for (let i = 0; i < muSteps; i += 1) {
    const noL = (i + 0.5) / muSteps;
    const sinL = Math.sqrt(1 - noL * noL);
    for (let j = 0; j < phiSteps; j += 1) {
      const phi = (j + 0.5) * 2 * Math.PI / phiSteps;
      const light = [sinL * Math.cos(phi), sinL * Math.sin(phi), noL] as const;
      const halfRaw = [view[0] + light[0], view[1] + light[1], view[2] + light[2]] as const;
      const halfLength = Math.hypot(halfRaw[0], halfRaw[1], halfRaw[2]);
      const half = halfRaw.map((value) => value / halfLength);
      if (half[0]! * view[0] + half[1]! * view[1] + half[2]! * view[2] <= 0 ||
          half[0]! * light[0] + half[1]! * light[1] + half[2]! * light[2] <= 0) continue;
      const noH = Math.max(0, Math.min(1, half[2]!));
      const d = terraGltfSheenCharlieDistribution(noH, alpha);
      const v = terraGltfSheenVisibility(noV, noL, alpha);
      sum += d * v * noL * (1 / muSteps) * (2 * Math.PI / phiSteps);
    }
  }
  return sum;
}

test('CPU directional albedo agrees with a finer independent hemisphere integration', () => {
  const coarse = estimateTerraGltfSheenDirectionalAlbedo(0.5, 0.5);
  const fine = independentAlbedoIntegral(0.5, 0.5);
  assert.ok(Math.abs(coarse - fine) < 0.02, `coarse=${coarse}, fine=${fine}`);
});

test('Charlie distribution follows the published alpha-g and half-angle formula', () => {
  const alphaG = 1;
  const noH = 0.5;
  const expected = (2 + 1 / alphaG) *
    Math.sqrt(1 - noH * noH) / (2 * Math.PI);
  assert.ok(Math.abs(terraGltfSheenCharlieDistribution(noH, alphaG) - expected) < 1e-14);
  assert.equal(terraGltfSheenCharlieDistribution(1, 0.5), 0);
  assert.ok(Number.isFinite(terraGltfSheenCharlieDistribution(0.5, 0)));
  assert.ok(terraGltfSheenCharlieDistribution(0.5, 0) > 0);
});

test('published Charlie visibility is finite and uses the grazing fit', () => {
  const faceOn = terraGltfSheenVisibility(1, 1, 0.5);
  assert.ok(faceOn > 0 && faceOn <= 0.25);
  const grazing = terraGltfSheenVisibility(0.05, 0.7, 0.5);
  assert.ok(Number.isFinite(grazing) && grazing > 0);
  assert.equal(terraGltfSheenVisibility(0, 0.5, 0.5), 0);
  assert.equal(terraGltfSheenVisibility(0.5, 1, Number.NaN), 0);
});

test('directional albedo quadrature stays bounded for grazing, face-on, and zero roughness inputs', () => {
  for (const noV of [0, 0.01, 0.25, 0.5, 0.9, 1]) {
    for (const roughness of [0, 0.1, 0.5, 1]) {
      const energy = estimateTerraGltfSheenDirectionalAlbedo(noV, roughness);
      assert.ok(Number.isFinite(energy) && energy >= 0 && energy <= 1,
        `E(${noV}, ${roughness})=${energy}`);
    }
  }
  assert.ok(estimateTerraGltfSheenDirectionalAlbedo(0, 0.5) > 0,
    'the grazing endpoint uses the bounded positive NoV integration limit');
  assert.throws(() => estimateTerraGltfSheenDirectionalAlbedo(-0.1, 0.5), /NdotV/);
  assert.throws(() => estimateTerraGltfSheenDirectionalAlbedo(0.5, 1.1), /roughness/);
});

test('albedo scaling bounds the base layer and the sheen contribution follows Charlie BRDF', () => {
  const result = evaluateTerraGltfSheenDirect(angled);
  const noV = 0.5;
  const noL = 0.5;
  const energyV = result.directionalAlbedoView;
  const energyL = result.directionalAlbedoLight;
  const maxColor = 0.8;
  const expectedScale = Math.max(0, Math.min(1 - maxColor * energyV, 1 - maxColor * energyL));
  const expectedDistribution = terraGltfSheenCharlieDistribution(0.5, 0.25);
  const expectedVisibility = terraGltfSheenVisibility(noV, noL, 0.25);
  const expectedBrdf = expectedDistribution * expectedVisibility;
  assert.ok(Math.abs(result.baseAlbedoScale - expectedScale) < 1e-14);
  assert.ok(Math.abs(result.distribution - expectedDistribution) < 1e-14);
  assert.ok(Math.abs(result.visibility - expectedVisibility) < 1e-14);
  assert.ok(Math.abs(result.sheenBrdf - expectedBrdf) < 1e-14);
  for (let channel = 0; channel < 3; channel += 1) {
    const expected = angled.baseLayerRadiance[channel]! * expectedScale +
      angled.sheenColor[channel]! * angled.incidentRadiance[channel]! * expectedBrdf * noL;
    assert.ok(Math.abs(result.radiance[channel]! - expected) < 1e-14);
  }
  assert.ok(result.baseAlbedoScale >= 0 && result.baseAlbedoScale <= 1);
});

test('zero sheen preserves the base; increasing sheen color never increases the scaled base term', () => {
  const noSheen = evaluateTerraGltfSheenDirect({ ...angled, sheenColor: [0, 0, 0] });
  assert.equal(noSheen.baseAlbedoScale, 1);
  assert.deepEqual(noSheen.radiance, angled.baseLayerRadiance);

  const half = evaluateTerraGltfSheenDirect({ ...angled, sheenColor: [0.5, 0.2, 0.1] });
  const full = evaluateTerraGltfSheenDirect({ ...angled, sheenColor: [1, 0.4, 0.2] });
  assert.ok(full.baseAlbedoScale <= half.baseAlbedoScale);
  assert.ok(full.baseAlbedoScale >= 0);
  assert.ok(full.radiance.every((channel) => Number.isFinite(channel) && channel >= 0));
});

test('direction scaling is invariant and degenerate vectors fail closed', () => {
  const scaled = evaluateTerraGltfSheenDirect({
    ...angled,
    normal: [0, 0, 10],
    viewDirection: [10 * Math.sqrt(0.75), 0, 5],
    lightDirection: [10 * Math.sqrt(0.75), 0, 5],
  });
  const reference = evaluateTerraGltfSheenDirect(angled);
  for (let i = 0; i < 3; i += 1) assert.ok(Math.abs(scaled.radiance[i]! - reference.radiance[i]!) < 1e-12);

  const degenerate = evaluateTerraGltfSheenDirect({ ...angled, normal: [0, 0, 0] });
  assert.deepEqual(degenerate.radiance, [0, 0, 0]);
  assert.equal(degenerate.baseAlbedoScale, 0);
  assert.deepEqual(evaluateTerraGltfSheenDirect({
    ...angled,
    viewDirection: [1e-30, 0, 0],
  }).radiance, [0, 0, 0]);
});

test('invalid colors, directions, and roughness are rejected', () => {
  assert.throws(() => evaluateTerraGltfSheenDirect({ ...angled, sheenColor: [1.1, 0, 0] }), /sheenColor/);
  assert.throws(() => evaluateTerraGltfSheenDirect({ ...angled, sheenRoughness: Number.NaN }), /sheenRoughness/);
  assert.throws(() => evaluateTerraGltfSheenDirect({ ...angled, incidentRadiance: [-1, 0, 0] }), /incidentRadiance/);
  assert.throws(() => evaluateTerraGltfSheenDirect({
    ...angled,
    viewDirection: [Number.POSITIVE_INFINITY, 0, 0],
  }), /viewDirection/);
});

test('WGSL sheen library composes with caller-owned code', () => {
  assert.ok(TERRA_GLTF_SHEEN_WGSL.includes('fn terraGltfSheenCharlieDistribution'));
  assert.ok(TERRA_GLTF_SHEEN_WGSL.includes('fn terraGltfSheenBaseAlbedoScale'));
  const composed = composeTerraGltfSheenShader('@compute @workgroup_size(1) fn main() {}');
  assert.ok(composed.startsWith(TERRA_GLTF_SHEEN_WGSL));
  assert.throws(() => composeTerraGltfSheenShader(' '), /non-empty/);
});

testWithWebGpu('WGSL sheen matches the CPU reference with CPU-computed published energy samples on WebGPU', checkSheen);
