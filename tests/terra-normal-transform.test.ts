import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4 } from '../src/math.ts';
import { determinant3x3, inverseTranspose3x3 } from '../src/terra/geometry/normal-transform.ts';

function multiplyDirection(matrix: ArrayLike<number>, vector: readonly number[]): [number, number, number] {
  return [
    matrix[0]! * vector[0]! + matrix[4]! * vector[1]! + matrix[8]! * vector[2]!,
    matrix[1]! * vector[0]! + matrix[5]! * vector[1]! + matrix[9]! * vector[2]!,
    matrix[2]! * vector[0]! + matrix[6]! * vector[1]! + matrix[10]! * vector[2]!,
  ];
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function close(actual: number, expected: number, epsilon = 1e-5): void {
  assert.ok(Math.abs(actual - expected) <= epsilon, `${actual} is not close to ${expected}`);
}

function rotatedNonUniformScale(): Float32Array {
  const z = Math.PI / 5;
  const x = Math.PI / 7;
  const cz = Math.cos(z), sz = Math.sin(z);
  const cx = Math.cos(x), sx = Math.sin(x);
  const result = mat4.create();
  // Rz * Rx * S, represented by its scaled columns.
  result[0] = cz * 2;
  result[1] = sz * 2;
  result[2] = 0;
  result[4] = -sz * cx * 3;
  result[5] = cz * cx * 3;
  result[6] = sx * 3;
  result[8] = sz * sx * 5;
  result[9] = -cz * sx * 5;
  result[10] = cx * 5;
  return result;
}

test('inverse-transpose normals stay perpendicular to rotated non-uniformly scaled tangents', () => {
  const matrix = rotatedNonUniformScale();
  const tangentA = [1, 0, 0];
  const tangentB = [0, 1, 0];
  const normal = [0, 0, 1];

  const worldTangentA = multiplyDirection(matrix, tangentA);
  const worldTangentB = multiplyDirection(matrix, tangentB);
  const worldNormal = multiplyDirection(inverseTranspose3x3(matrix), normal);

  close(dot(worldNormal, worldTangentA), 0);
  close(dot(worldNormal, worldTangentB), 0);
});

test('determinant reports handedness and inverse-transpose handles ordinary scale', () => {
  const mirrored = mat4.create();
  mirrored[0] = -2;
  mirrored[5] = 3;
  mirrored[10] = 4;
  close(determinant3x3(mirrored), -24);

  const scaled = mat4.create();
  scaled[0] = 2;
  scaled[5] = 4;
  scaled[10] = 8;
  close(determinant3x3(scaled), 64);
  const normalMatrix = inverseTranspose3x3(scaled);
  close(normalMatrix[0]!, 0.5);
  close(normalMatrix[5]!, 0.25);
  close(normalMatrix[10]!, 0.125);
  assert.ok([...normalMatrix].every(Number.isFinite));
});

test('singular and relatively tiny determinants fail explicitly without non-finite output', () => {
  const singular = mat4.create();
  singular[10] = 0;
  close(determinant3x3(singular), 0);
  assert.throws(() => inverseTranspose3x3(singular), /singular or near-singular/);

  const nearSingular = mat4.create();
  nearSingular[10] = 1e-10;
  assert.ok(determinant3x3(nearSingular) > 0);
  assert.throws(() => inverseTranspose3x3(nearSingular), /singular or near-singular/);
});

test('rejects malformed or non-finite matrices before computing normals', () => {
  assert.throws(() => determinant3x3([1, 2, 3]), /exactly 16/);
  const nonFinite = mat4.create();
  nonFinite[2] = Number.NaN;
  assert.throws(() => inverseTranspose3x3(nonFinite), /must be finite/);
});
