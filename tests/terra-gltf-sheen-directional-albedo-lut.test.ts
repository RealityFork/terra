import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraGltfSheenDirectionalAlbedoLut,
  TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY,
} from '../src/terra/gltf/materials/gltf-sheen-directional-albedo-lut.ts';
import { estimateTerraGltfSheenDirectionalAlbedo } from '../src/terra/gltf/materials/gltf-sheen.ts';

// One precomputation is shared by these tests; this is a synthetic LUT fixture, not a rendered result.
const lut = createTerraGltfSheenDirectionalAlbedoLut();

test('default table is bounded R32Float data with documented row-major dimensions', () => {
  assert.equal(lut.noVSampleCount, 65);
  assert.equal(lut.roughnessSampleCount, 33);
  assert.equal(lut.sampleCount, 65 * 33);
  assert.equal(lut.byteLength, 65 * 33 * Float32Array.BYTES_PER_ELEMENT);
  assert.equal(lut.scalarFormat, 'float32');
  assert.equal(lut.gpuTextureFormat, 'r32float');
  assert.equal(lut.dataLayout, TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.dataLayout);
  assert.match(lut.grazingReferenceCaveat, /no global interpolation error bound/);

  const values = lut.copyR32FloatData();
  assert.ok(values instanceof Float32Array);
  assert.equal(values.length, lut.sampleCount);
  assert.ok(values.every(value => Number.isFinite(value) && value >= 0 && value <= 1));

  const noV = lut.copyNoVCoordinates();
  const roughness = lut.copyRoughnessCoordinates();
  assert.equal(noV[0], 0);
  assert.equal(noV[noV.length - 1], 1);
  assert.equal(roughness[0], 0);
  assert.equal(roughness[roughness.length - 1], 1);
  assert.ok(noV.every((value, index) => index === 0 || value > noV[index - 1]!));
  assert.ok(roughness.every((value, index) => index === 0 || value > roughness[index - 1]!));
  assert.ok(noV.some(value => value === Math.fround(2e-6)),
    'grazing anchor is included exactly');
});

test('stored Float32 nodes match the standalone CPU reference and row-major index mapping', () => {
  const noV = lut.copyNoVCoordinates();
  const roughness = lut.copyRoughnessCoordinates();
  const data = lut.copyR32FloatData();
  for (const [noVIndex, roughnessIndex] of [[0, 0], [1, 1], [17, 8], [32, 16], [63, 31], [64, 32]]) {
    const expected = estimateTerraGltfSheenDirectionalAlbedo(
      noV[noVIndex]!,
      roughness[roughnessIndex]!,
    );
    const actual = lut.getNodeValue(noVIndex!, roughnessIndex!);
    const flatIndex = roughnessIndex! * lut.noVSampleCount + noVIndex!;
    assert.equal(data[flatIndex], actual);
    assert.ok(Math.abs(actual - expected) <= 6e-8,
      `node [${noVIndex}, ${roughnessIndex}] actual=${actual}, expected=${expected}`);
    assert.equal(lut.sample(noV[noVIndex]!, roughness[roughnessIndex]!), actual);
  }
});

test('bilinear lookup handles all domain edges and validates caller coordinates', () => {
  assert.equal(lut.sample(0, 0), lut.getNodeValue(0, 0));
  assert.equal(lut.sample(1, 0), lut.getNodeValue(lut.noVSampleCount - 1, 0));
  assert.equal(lut.sample(0, 1), lut.getNodeValue(0, lut.roughnessSampleCount - 1));
  assert.equal(
    lut.sample(1, 1),
    lut.getNodeValue(lut.noVSampleCount - 1, lut.roughnessSampleCount - 1),
  );
  assert.throws(() => lut.sample(Number.NaN, 0.5), /NdotV/);
  assert.throws(() => lut.sample(-0.01, 0.5), /NdotV/);
  assert.throws(() => lut.sample(0.5, 1.01), /roughness/);
  assert.throws(() => lut.sample(0.5, Number.POSITIVE_INFINITY), /roughness/);
  assert.throws(() => lut.getNodeValue(-1, 0), /noVIndex/);
  assert.throws(() => lut.getNodeValue(0, lut.roughnessSampleCount), /roughnessIndex/);
});

test('interpolation stays within a measured 0.02 absolute error on a deterministic validation grid', () => {
  const noVValues = [
    0, 2e-6, 2.5e-6, 3e-6, 3.5e-6, 4e-6, 4.5e-6, 5e-6, 7e-6,
    1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 0.001, 0.003, 0.01,
    0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.33, 0.5, 0.75, 0.9, 0.975, 1,
  ];
  const roughnessValues = [0, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.33, 0.5, 0.67, 0.8, 0.9, 0.975, 1];
  let maximumAbsoluteError = 0;
  let testedPairs = 0;
  for (const noV of noVValues) {
    for (const roughness of roughnessValues) {
      const expected = estimateTerraGltfSheenDirectionalAlbedo(noV, roughness);
      const actual = lut.sample(noV, roughness);
      maximumAbsoluteError = Math.max(maximumAbsoluteError, Math.abs(actual - expected));
      testedPairs += 1;
    }
  }
  assert.equal(testedPairs, noVValues.length * roughnessValues.length);
  assert.ok(maximumAbsoluteError <= 0.02,
    `sampled max absolute error=${maximumAbsoluteError}`);
  assert.ok(maximumAbsoluteError > 0,
    'the measured bound includes Float32 storage/interpolation instead of claiming exact equality');
});

test('copies are independent and custom dimensions are bounded before allocation', () => {
  const original = lut.sample(0.5, 0.5);
  const values = lut.copyR32FloatData();
  const noV = lut.copyNoVCoordinates();
  const roughness = lut.copyRoughnessCoordinates();
  values.fill(0);
  noV.fill(0);
  roughness.fill(0);
  assert.equal(lut.sample(0.5, 0.5), original);

  const small = createTerraGltfSheenDirectionalAlbedoLut({
    noVSampleCount: 7,
    roughnessSampleCount: 5,
  });
  assert.equal(small.sampleCount, 35);
  assert.equal(small.byteLength, 35 * 4);
  assert.throws(() => createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 1 }), /noVSampleCount/);
  assert.throws(() => createTerraGltfSheenDirectionalAlbedoLut({ roughnessSampleCount: 66 }), /roughnessSampleCount/);
  assert.throws(
    () => createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 129, roughnessSampleCount: 65 }),
    /sample count must not exceed/,
  );
  assert.throws(
    () => createTerraGltfSheenDirectionalAlbedoLut(null as unknown as {}),
    /options must be an object/,
  );
});
