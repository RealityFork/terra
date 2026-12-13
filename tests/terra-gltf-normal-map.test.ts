import assert from 'node:assert/strict';
import test from 'node:test';
import {
  evaluateTerraGltfNormalMap,
  type TerraGltfNormalMapInput,
} from '../src/terra/gltf/materials/gltf-normal-map.ts';

function unit(vector: readonly number[]): number {
  return Math.hypot(vector[0]!, vector[1]!, vector[2]!);
}
function close(actual: number, expected: number, tolerance = 2e-6): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, actual + ' != ' + expected);
}

function input(overrides: Partial<TerraGltfNormalMapInput> = {}): TerraGltfNormalMapInput {
  return {
    encodedNormalSample: [0.5, 0.5, 1],
    normalScale: 1,
    worldNormal: [0, 0, 1],
    worldTangent: [1, 0, 0],
    tangentHandedness: 1,
    modelOrientationSign: 1,
    ...overrides,
  };
}

test('flat normal map preserves geometric normal and normalScale zero suppresses XY perturbation', () => {
  const flat = evaluateTerraGltfNormalMap(input({
    encodedNormalSample: [0.5, 0.5, 1],
    worldNormal: [0, 1, 0],
    worldTangent: [1, 0, 0],
  }));
  assert.deepEqual(flat, [0, 1, 0]);
  const scaledOff = evaluateTerraGltfNormalMap(input({
    encodedNormalSample: [0.75, 0.5, 0.5],
    normalScale: 0,
  }));
  close(scaledOff[0], 0);
  close(scaledOff[1], 0);
  close(scaledOff[2], 1);
});

test('glTF normalScale affects decoded XY before normalization, including negative scale', () => {
  const map = [0.75, 0.5, 0.75] as const;
  const full = evaluateTerraGltfNormalMap(input({ encodedNormalSample: map, normalScale: 1 }));
  const half = evaluateTerraGltfNormalMap(input({ encodedNormalSample: map, normalScale: 0.5 }));
  const negative = evaluateTerraGltfNormalMap(input({ encodedNormalSample: map, normalScale: -1 }));
  close(full[0], Math.SQRT1_2, 2e-6);
  close(full[2], Math.SQRT1_2, 2e-6);
  assert.ok(half[0] > 0 && half[0] < full[0]);
  close(negative[0], -full[0]);
  close(negative[1], full[1]);
  close(negative[2], full[2]);
});

test('TBN handedness and mirrored model orientation independently reverse the bitangent', () => {
  const args = { encodedNormalSample: [0.5, 0.75, 0.75] as const };
  const positive = evaluateTerraGltfNormalMap(input(args));
  const negativeTangentW = evaluateTerraGltfNormalMap(input({ ...args, tangentHandedness: -1 }));
  const negativeModel = evaluateTerraGltfNormalMap(input({ ...args, modelOrientationSign: -1 }));
  close(positive[1], Math.SQRT1_2, 2e-6);
  close(negativeTangentW[1], -positive[1]);
  close(negativeModel[1], -positive[1]);
  close(negativeModel[0], positive[0]);
  close(negativeModel[2], positive[2]);
});

test('nonorthogonal transformed tangent is projected into the normal plane', () => {
  const result = evaluateTerraGltfNormalMap(input({
    encodedNormalSample: [0.5, 0.5, 1],
    worldNormal: [0, 0, 3],
    worldTangent: [1, 0, 2],
  }));
  close(result[0], 0);
  close(result[1], 0);
  close(result[2], 1);
  close(unit(result), 1);
});

test('degenerate or non-finite vectors fall back to finite unit directions', () => {
  const cases = [
    input({ worldNormal: [0, 0, 0], worldTangent: [0, 0, 0] }),
    input({ worldNormal: [Number.NaN, 0, 1], worldTangent: [Number.POSITIVE_INFINITY, 0, 0] }),
    input({ worldNormal: [0, 0, 1], worldTangent: [0, 0, 1] }),
    input({ encodedNormalSample: [Number.NaN, 0.5, 0.5] }),
    input({ encodedNormalSample: [0.5, Number.POSITIVE_INFINITY, 0.5] }),
    input({ normalScale: Number.NaN }),
  ];
  for (const value of cases) {
    const result = evaluateTerraGltfNormalMap(value);
    assert.ok(result.every(Number.isFinite));
    close(unit(result), 1);
  }
  assert.deepEqual(evaluateTerraGltfNormalMap(cases[0]!), [0, 0, 1]);
  assert.deepEqual(evaluateTerraGltfNormalMap(cases[3]!), [0, 0, 1]);
  assert.deepEqual(evaluateTerraGltfNormalMap(cases[5]!), [0, 0, 1]);
});

test('f32 contract handles bounded large vectors and defaults zero signs to positive', () => {
  const large = 8.5070586659632215e37;
  const result = evaluateTerraGltfNormalMap(input({
    encodedNormalSample: [0.5, 0.75, 0.75],
    worldNormal: [0, 0, large],
    worldTangent: [large, 0, large],
    tangentHandedness: 0,
    modelOrientationSign: 0,
  }));
  assert.ok(result.every(Number.isFinite));
  close(unit(result), 1);
  close(result[1], Math.SQRT1_2, 2e-5);
  assert.throws(() => evaluateTerraGltfNormalMap(null as unknown as TerraGltfNormalMapInput), /input must be an object/);
});
