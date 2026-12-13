import assert from 'node:assert/strict';
import test from 'node:test';
import {
  evaluateTerraGltfSheenDirect,
  evaluateTerraGltfSheenDirectWithDirectionalAlbedos,
  estimateTerraGltfSheenDirectionalAlbedo,
  type TerraGltfSheenInput,
} from '../src/terra/gltf/materials/gltf-sheen.ts';
import {
  createTerraGltfSheenDirectionalAlbedoLut,
  getTerraGltfSheenDefaultDirectionalAlbedoLut,
} from '../src/terra/gltf/materials/gltf-sheen-directional-albedo-lut.ts';
import {
  packTerraGltfSheenLutDirectInputs,
  TerraGltfSheenLutDirectGpuError,
} from '../src/terra/gltf/materials/gltf-sheen-lut-direct-gpu.ts';

function input(noV: number, noL: number, roughness: number): TerraGltfSheenInput {
  return {
    baseLayerRadiance: [0.24, 0.18, 0.11],
    incidentRadiance: [1.2, 0.8, 0.5],
    sheenColor: [0.72, 0.35, 0.18],
    sheenRoughness: roughness,
    normal: [0, 0, 1],
    viewDirection: [Math.sqrt(1 - noV * noV), 0, noV],
    lightDirection: [Math.sqrt(1 - noL * noL), 0, noL],
  };
}

test('caller-supplied directional albedos preserve the existing CPU direct-sheen equation', () => {
  const samples = [
    [0.03, 0.12, 0.2],
    [0.25, 0.55, 0.35],
    [0.55, 0.8, 0.5],
    [0.9, 0.97, 0.75],
    [1, 0.4, 1],
  ] as const;
  for (const [noV, noL, roughness] of samples) {
    const material = input(noV, noL, roughness);
    const expected = evaluateTerraGltfSheenDirect(material);
    const actual = evaluateTerraGltfSheenDirectWithDirectionalAlbedos(
      material,
      estimateTerraGltfSheenDirectionalAlbedo(noV, roughness),
      estimateTerraGltfSheenDirectionalAlbedo(noL, roughness),
    );
    for (const key of ['alphaG', 'distribution', 'visibility', 'sheenBrdf', 'directionalAlbedoView', 'directionalAlbedoLight', 'baseAlbedoScale'] as const) {
      assert.ok(Math.abs(actual[key] - expected[key]) < 1e-12, key + ': ' + actual[key] + ' vs ' + expected[key]);
    }
    for (let channel = 0; channel < 3; channel += 1) {
      assert.ok(Math.abs(actual.radiance[channel]! - expected.radiance[channel]!) < 1e-12);
    }
  }
});

test('LUT samples feed the same sheen helper at angle/roughness corners without claiming exact quadrature', () => {
  const lut = getTerraGltfSheenDefaultDirectionalAlbedoLut();
  const reference = createTerraGltfSheenDirectionalAlbedoLut();
  assert.deepEqual(lut.copyR32FloatData(), reference.copyR32FloatData());
  assert.deepEqual(lut.copyNoVCoordinates(), reference.copyNoVCoordinates());
  assert.deepEqual(lut.copyRoughnessCoordinates(), reference.copyRoughnessCoordinates());
  const coordinates = [
    [0, 0],
    [2e-6, 0.1],
    [0.05, 0.25],
    [0.5, 0.5],
    [0.9, 0.85],
    [1, 1],
  ] as const;
  for (const [noV, roughness] of coordinates) {
    const eView = lut.sample(noV, roughness);
    const eLight = lut.sample(1 - noV, roughness);
    assert.ok(Number.isFinite(eView) && eView >= 0 && eView <= 1);
    assert.ok(Number.isFinite(eLight) && eLight >= 0 && eLight <= 1);
    const result = evaluateTerraGltfSheenDirectWithDirectionalAlbedos(
      input(noV, 1 - noV, roughness),
      eView,
      eLight,
    );
    assert.ok(result.radiance.every(Number.isFinite));
    assert.equal(result.directionalAlbedoView, eView);
    assert.equal(result.directionalAlbedoLight, eLight);
  }
});

test('packed GPU records use six vec4s per input in documented field order', () => {
  const record = input(0.6, 0.3, 0.4);
  const packed = packTerraGltfSheenLutDirectInputs([record], 2);
  assert.equal(packed.length, 24);
  const expected = new Float32Array([
    ...record.baseLayerRadiance, 0,
    ...record.incidentRadiance, 0,
    ...record.sheenColor, record.sheenRoughness,
    ...record.normal, 0,
    ...record.viewDirection, 0,
    ...record.lightDirection, 0,
  ]);
  assert.deepEqual(Array.from(packed.slice(0, 24)), Array.from(expected));
  assert.equal(packTerraGltfSheenLutDirectInputs([], 2).length, 0);
});

test('GPU input packing is bounded and rejects malformed or non-f32-safe records before queue writes', () => {
  const record = input(0.6, 0.3, 0.4);
  assert.throws(() => packTerraGltfSheenLutDirectInputs([record, record], 1), /exceeds configured capacity/);
  assert.throws(() => packTerraGltfSheenLutDirectInputs([record], 0), /capacity/);
  assert.throws(() => packTerraGltfSheenLutDirectInputs([{
    ...record,
    sheenColor: [0, 0, 1.1],
  }], 1), /sheenColor/);
  assert.throws(() => packTerraGltfSheenLutDirectInputs([{
    ...record,
    viewDirection: [Number.NaN, 0, 1],
  }], 1), /viewDirection/);
  assert.throws(() => packTerraGltfSheenLutDirectInputs([{
    ...record,
    baseLayerRadiance: [1e100, 0, 0],
  }], 1), /baseLayerRadiance/);
  assert.throws(() => evaluateTerraGltfSheenDirectWithDirectionalAlbedos(record, -0.1, 0.4), /directional albedo/);
  assert.throws(
    () => packTerraGltfSheenLutDirectInputs([null as unknown as TerraGltfSheenInput], 1),
    TerraGltfSheenLutDirectGpuError,
  );
});
