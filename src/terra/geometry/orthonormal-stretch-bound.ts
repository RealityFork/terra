/**
 * Proposal helper for a tighter upper bound on the spectral stretch of a
 * nearly-orthonormal 3x3 linear transform. This is not wired into the viewer.
 *
 * For A, let E = A^T A - I. Then
 *   ||A||_2^2 = lambda_max(I + E) <= 1 + ||E||_2 <= 1 + ||E||_F.
 * We compute an outward estimate for ||E||_F, including binary64 arithmetic
 * error, and return sqrt(1 + that estimate). For each Gram dot product, the
 * product/sum error is bounded with gamma(8) * sum(abs(products)) plus an
 * absolute subnormal allowance; the identity subtraction, positive residual
 * accumulation, and both square roots receive additional outward margins.
 * The |entry| <= 2 domain bounds every intermediate away from overflow. A
 * larger matrix or residual declines with null so callers can retain a
 * separately proven conservative fallback. If another valid upper bound is
 * available, callers should use the minimum of the two upper bounds; the Gram
 * candidate is not guaranteed to be tighter for every mild scale.
 *
 * The nine values are column-major: [a00,a10,a20,a01,a11,a21,a02,a12,a22].
 */
const MAX_ENTRY_MAGNITUDE = 2;
const MAX_GRAM_RESIDUAL_FROBENIUS = 0.5;
const U = Number.EPSILON / 2;
const ETA = Number.MIN_VALUE;

function gamma(operations: number): number {
  const product = operations * U;
  return product / (1 - product);
}

/** Conservative positive-value padding for the bounded near-unit arithmetic below. */
function paddedUpper(value: number, operationBudget: number): number {
  return value * (1 + Number.EPSILON * operationBudget) + ETA * operationBudget;
}

/**
 * Return a conservative upper bound for ||A||_2 when A is sufficiently close
 * to an orthonormal matrix; otherwise return null. The bound remains valid for
 * mild scale and shear as well as rotation. It is intentionally a proposal
 * seam and does not replace the viewer's existing stretch bound.
 */
export function tryBoundNearOrthonormalStretch3x3(
  matrixColumnMajor: ArrayLike<number>,
): number | null {
  if (matrixColumnMajor === null || matrixColumnMajor === undefined ||
      matrixColumnMajor.length !== 9) {
    throw new RangeError('linear transform must contain nine column-major values');
  }
  // Snapshot once: callers may supply an accessor-backed ArrayLike or shared
  // storage, and validate-then-reread would otherwise bound a different matrix.
  const matrix = new Array<number>(9);
  for (let index = 0; index < 9; index += 1) {
    const value = matrixColumnMajor[index]!;
    if (!Number.isFinite(value)) {
      throw new RangeError('linear transform entries must be finite');
    }
    if (Math.abs(value) > MAX_ENTRY_MAGNITUDE) return null;
    matrix[index] = value;
  }

  let squaredResidualUpper = 0;
  for (let column = 0; column < 3; column += 1) {
    for (let row = 0; row < 3; row += 1) {
      const left0 = matrix[column * 3]!;
      const left1 = matrix[column * 3 + 1]!;
      const left2 = matrix[column * 3 + 2]!;
      const right0 = matrix[row * 3]!;
      const right1 = matrix[row * 3 + 1]!;
      const right2 = matrix[row * 3 + 2]!;

      // Upper bound the sum of absolute exact products used by the dot product.
      const absoluteProductSum =
        Math.abs(left0 * right0) +
        Math.abs(left1 * right1) +
        Math.abs(left2 * right2);
      const absoluteProductSumUpper = paddedUpper(absoluteProductSum, 16);

      // Three products, two additions, and the identity subtraction fit within
      // this conservative gamma budget. Add an absolute subnormal allowance.
      const dotAndSubtractError =
        gamma(8) * absoluteProductSumUpper + ETA * 16;
      const computedResidual =
        left0 * right0 + left1 * right1 + left2 * right2 - (column === row ? 1 : 0);
      const residualUpper = paddedUpper(
        Math.abs(computedResidual) +
          dotAndSubtractError +
          U * Math.abs(computedResidual) +
          ETA * 4,
        16,
      );
      squaredResidualUpper += residualUpper * residualUpper;
    }
  }

  // Nine squares plus their sum, then sqrt and (1 + delta) each receive an
  // outward binary64 margin. All intermediates stay bounded in this domain.
  const frobeniusResidualUpper = Math.sqrt(paddedUpper(squaredResidualUpper, 32)) *
    (1 + Number.EPSILON * 16) + ETA * 16;
  if (frobeniusResidualUpper > MAX_GRAM_RESIDUAL_FROBENIUS) return null;

  const stretchUpper = Math.sqrt(1 + frobeniusResidualUpper) *
    (1 + Number.EPSILON * 16) + ETA * 16;
  return Number.isFinite(stretchUpper) ? stretchUpper : null;
}
