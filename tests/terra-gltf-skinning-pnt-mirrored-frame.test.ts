import assert from 'node:assert/strict';
import test from 'node:test';
import {
  TerraMirroredPntFrameError,
  transformTerraMirroredPntFrameCpu,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-mirrored-frame.ts';

function scaleMatrix(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    x, 0, 0, 0,
    0, y, 0, 0,
    0, 0, z, 0,
    0, 0, 0, 1,
  ]);
}

function input(
  joint0: ArrayLike<number>,
  joint1: ArrayLike<number> = joint0,
  weights: readonly [number, number] = [1, 0],
) {
  return {
    jointMatrices: new Float32Array([...joint0, ...joint1]),
    weights: new Float32Array(weights),
    normal: new Float32Array([0, 1, 0]),
    tangent: new Float32Array([1, 0, 0, 1]),
  };
}

function assertClose(actual: number, expected: number, label: string): void {
  assert.ok(Math.abs(actual - expected) < 1e-6, label + ': expected ' + expected + ', got ' + actual);
}

test('a mirrored nonuniform transform uses inverse-transpose normals and flips tangent handedness', () => {
  const result = transformTerraMirroredPntFrameCpu(input(scaleMatrix(-2, 3, 4)));
  assert.equal(result.parity, -1);
  result.normal.forEach((value, index) => assertClose(value, [0, 1, 0][index]!, 'normal[' + index + ']'));
  result.tangent.forEach((value, index) => assertClose(value, [-1, 0, 0, -1][index]!, 'tangent[' + index + ']'));
  assertClose(result.normal[0]! * result.tangent[0]! +
    result.normal[1]! * result.tangent[1]! +
    result.normal[2]! * result.tangent[2]!, 0, 'normal/tangent orthogonality');

  const originalBitangent = [0, 0, -1]; // +1 * cross(+Y,+X)
  const reflectedBitangent = [0, 0, -1]; // reflection of original bitangent
  const reconstructedBitangent = [
    result.tangent[3]! * (result.normal[1]! * result.tangent[2]! - result.normal[2]! * result.tangent[1]!),
    result.tangent[3]! * (result.normal[2]! * result.tangent[0]! - result.normal[0]! * result.tangent[2]!),
    result.tangent[3]! * (result.normal[0]! * result.tangent[1]! - result.normal[1]! * result.tangent[0]!),
  ];
  reconstructedBitangent.forEach((value, index) => assertClose(value, reflectedBitangent[index]!, 'bitangent[' + index + ']'));
});

test('mixed-parity joints are classified from the blended matrix, not individual joint signs', () => {
  const identity = scaleMatrix(1, 1, 1);
  const mirrorX = scaleMatrix(-1, 1, 1);
  const positiveBlend = transformTerraMirroredPntFrameCpu(input(identity, mirrorX, [0.75, 0.25]));
  assert.equal(positiveBlend.parity, 1);
  positiveBlend.tangent.forEach((value, index) => assertClose(value, [1, 0, 0, 1][index]!, 'positive blend tangent[' + index + ']'));

  const mirroredBlend = transformTerraMirroredPntFrameCpu(input(identity, mirrorX, [0.25, 0.75]));
  assert.equal(mirroredBlend.parity, -1);
  mirroredBlend.tangent.forEach((value, index) => assertClose(value, [-1, 0, 0, -1][index]!, 'mirrored blend tangent[' + index + ']'));
});

test('singular mixed-parity blend and invalid frame inputs fail closed', () => {
  const identity = scaleMatrix(1, 1, 1);
  const mirrorX = scaleMatrix(-1, 1, 1);
  assert.throws(
    () => transformTerraMirroredPntFrameCpu(input(identity, mirrorX, [0.5, 0.5])),
    TerraMirroredPntFrameError,
  );
  const badHandedness = input(identity);
  badHandedness.tangent[3] = 0;
  assert.throws(() => transformTerraMirroredPntFrameCpu(badHandedness), /handedness/);
  const nonFinite = input(identity);
  nonFinite.weights[1] = Number.NaN;
  assert.throws(() => transformTerraMirroredPntFrameCpu(nonFinite), /weights/);
});
