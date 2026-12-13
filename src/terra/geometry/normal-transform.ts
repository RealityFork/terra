/**
 * Linear transform helpers for column-major 4x4 model matrices.
 *
 * inverseTranspose3x3 returns a 4x4 Float32 matrix whose upper-left 3x3 is
 * the inverse-transpose of the input matrix's linear part. It rejects singular
 * and numerically near-singular matrices instead of producing infinities/NaNs.
 */

import { hasFiniteMat4Values } from '../../math.ts';

function validateMatrix(matrix: ArrayLike<number>): void {
  if (matrix.length !== 16) {
    throw new RangeError('A 4x4 transform matrix must contain exactly 16 values.');
  }
  for (let index = 0; index < 16; index += 1) {
    const value = matrix[index];
    if (value === undefined || !Number.isFinite(value)) {
      throw new TypeError('Transform matrix value ' + index + ' must be finite.');
    }
  }
}

/** Returns the determinant of the upper-left 3x3 linear part of a column-major mat4. */
export function determinant3x3(matrix: ArrayLike<number>): number {
  validateMatrix(matrix);
  const a00 = matrix[0]!, a01 = matrix[4]!, a02 = matrix[8]!;
  const a10 = matrix[1]!, a11 = matrix[5]!, a12 = matrix[9]!;
  const a20 = matrix[2]!, a21 = matrix[6]!, a22 = matrix[10]!;
  return a00 * (a11 * a22 - a12 * a21) -
    a01 * (a10 * a22 - a12 * a20) +
    a02 * (a10 * a21 - a11 * a20);
}

/**
 * Computes the inverse-transpose of the linear 3x3 transform.
 *
 * Throws RangeError for singular or numerically near-singular transforms.
 * Near-singularity is measured relative to the cube of the largest linear
 * column length so the decision scales with the matrix's units.
 */
export function inverseTranspose3x3(matrix: ArrayLike<number>): Float32Array {
  const result = new Float32Array(16);
  writeInverseTranspose3x3(matrix, result, 0);
  return result;
}

/** Write the normal matrix into an existing record and return its winding sign. */
export function writeInverseTranspose3x3(matrix: ArrayLike<number>, result: Float32Array, offset: number): number {
  validateMatrix(matrix);
  return writeFiniteInverseTranspose3x3(matrix, result, offset);
}

/** Internal packing path. The caller has already checked all 16 input values. */
export function writeFiniteInverseTranspose3x3(matrix: ArrayLike<number>, result: Float32Array, offset: number): number {
  const a00 = matrix[0]!, a01 = matrix[4]!, a02 = matrix[8]!;
  const a10 = matrix[1]!, a11 = matrix[5]!, a12 = matrix[9]!;
  const a20 = matrix[2]!, a21 = matrix[6]!, a22 = matrix[10]!;
  const cofactor00 = a11 * a22 - a12 * a21;
  const cofactor01 = a12 * a20 - a10 * a22;
  const cofactor02 = a10 * a21 - a11 * a20;
  const determinant = a00 * cofactor00 + a01 * cofactor01 + a02 * cofactor02;
  const maxColumnLength = Math.sqrt(Math.max(
    a00 * a00 + a10 * a10 + a20 * a20,
    a01 * a01 + a11 * a11 + a21 * a21,
    a02 * a02 + a12 * a12 + a22 * a22,
  ));
  if (!Number.isFinite(determinant) || !Number.isFinite(maxColumnLength) ||
      maxColumnLength === 0 ||
      Math.abs(determinant) <= 1e-8 * maxColumnLength * maxColumnLength * maxColumnLength) {
    throw new RangeError('Cannot compute a normal transform for a singular or near-singular matrix.');
  }

  const inverseDeterminant = 1 / determinant;
  // Cofactors form the inverse-transpose; values are written column-major.
  result[offset + 0] = cofactor00 * inverseDeterminant;
  result[offset + 4] = cofactor01 * inverseDeterminant;
  result[offset + 8] = cofactor02 * inverseDeterminant;
  result[offset + 1] = (a02 * a21 - a01 * a22) * inverseDeterminant;
  result[offset + 5] = (a00 * a22 - a02 * a20) * inverseDeterminant;
  result[offset + 9] = (a01 * a20 - a00 * a21) * inverseDeterminant;
  result[offset + 2] = (a01 * a12 - a02 * a11) * inverseDeterminant;
  result[offset + 6] = (a02 * a10 - a00 * a12) * inverseDeterminant;
  result[offset + 10] = (a00 * a11 - a01 * a10) * inverseDeterminant;
  result[offset + 15] = 1;

  result[offset + 3] = result[offset + 7] = result[offset + 11] = 0;
  result[offset + 12] = result[offset + 13] = result[offset + 14] = 0;
  if (!hasFiniteMat4Values(result, offset)) throw new RangeError('Normal transform is outside Float32 range.');
  return determinant < 0 ? -1 : 1;
}
