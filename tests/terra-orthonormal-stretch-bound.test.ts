import assert from 'node:assert/strict';
import test from 'node:test';
import { tryBoundNearOrthonormalStretch3x3 } from '../src/terra/geometry/orthonormal-stretch-bound.ts';

function spectralNorm3x3(columnMajor: readonly number[]): number {
  const a = [
    [columnMajor[0]!, columnMajor[3]!, columnMajor[6]!],
    [columnMajor[1]!, columnMajor[4]!, columnMajor[7]!],
    [columnMajor[2]!, columnMajor[5]!, columnMajor[8]!],
  ];
  const gram = Array.from({ length: 3 }, (_, row) =>
    Array.from({ length: 3 }, (_, column) =>
      a[0]![row]! * a[0]![column]! +
      a[1]![row]! * a[1]![column]! +
      a[2]![row]! * a[2]![column]!,
    ),
  );

  // Jacobi diagonalization is used only as an independent test oracle.
  for (let iteration = 0; iteration < 32; iteration += 1) {
    let p = 0, q = 1;
    if (Math.abs(gram[0]![2]!) > Math.abs(gram[p]![q]!)) { p = 0; q = 2; }
    if (Math.abs(gram[1]![2]!) > Math.abs(gram[p]![q]!)) { p = 1; q = 2; }
    if (Math.abs(gram[p]![q]!) < 1e-15) break;
    const angle = 0.5 * Math.atan2(2 * gram[p]![q]!, gram[q]![q]! - gram[p]![p]!);
    const cosine = Math.cos(angle), sine = Math.sin(angle);
    const app = gram[p]![p]!, aqq = gram[q]![q]!, apq = gram[p]![q]!;
    gram[p]![p] = cosine * cosine * app - 2 * sine * cosine * apq + sine * sine * aqq;
    gram[q]![q] = sine * sine * app + 2 * sine * cosine * apq + cosine * cosine * aqq;
    gram[p]![q] = gram[q]![p] = 0;
    for (let other = 0; other < 3; other += 1) {
      if (other === p || other === q) continue;
      const arp = gram[other]![p]!, arq = gram[other]![q]!;
      gram[other]![p] = gram[p]![other] = cosine * arp - sine * arq;
      gram[other]![q] = gram[q]![other] = sine * arp + cosine * arq;
    }
  }
  return Math.sqrt(Math.max(gram[0]![0]!, gram[1]![1]!, gram[2]![2]!));
}

function assertConservativeAndTight(matrix: Float32Array | readonly number[], maxSlack = 0.04): number {
  const bound = tryBoundNearOrthonormalStretch3x3(matrix);
  assert.notEqual(bound, null);
  const exactEstimate = spectralNorm3x3(Array.from(matrix));
  assert.ok(bound! + 1e-12 >= exactEstimate, `bound ${bound} < test spectral estimate ${exactEstimate}`);
  assert.ok(bound! <= exactEstimate + maxSlack, `bound ${bound} is too loose for ${exactEstimate}`);
  return bound!;
}

test('identity, exact quarter-turn and Float32 rotation receive a tight safe bound', () => {
  assert.ok(assertConservativeAndTight([1, 0, 0, 0, 1, 0, 0, 0, 1]) >= 1);
  assert.ok(assertConservativeAndTight([0, 1, 0, -1, 0, 0, 0, 0, 1]) >= 1);

  const angle = 0.731;
  const cosine = Math.fround(Math.cos(angle));
  const sine = Math.fround(Math.sin(angle));
  const float32Rotation = new Float32Array([
    cosine, sine, 0,
    -sine, cosine, 0,
    0, 0, 1,
  ]);
  const bound = assertConservativeAndTight(float32Rotation, 1e-5);
  assert.ok(bound < 1.00001, `rotation was inflated to ${bound}`);
});

test('mild scale and shear use Gram residual while preserving an upper bound', () => {
  const scaled = assertConservativeAndTight([1.1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-10);
  assert.ok(scaled >= 1.1);

  const shear = [1, 0, 0, 0.2, 1, 0, 0, 0, 1] as const;
  const shearBound = assertConservativeAndTight(shear);
  assert.ok(shearBound < 1.2, 'mild shear should be tighter than the induced row/column norm fallback');
});

test('uniform mild scale can be looser, so intersecting with another valid bound is required', () => {
  const uniformScale = [1.1, 0, 0, 0, 1.1, 0, 0, 0, 1.1] as const;
  const gramBound = tryBoundNearOrthonormalStretch3x3(uniformScale)!;
  const existingBound = 1.1 * (1 + Number.EPSILON * 32);
  assert.ok(gramBound > existingBound);
  assert.ok(Math.min(gramBound, existingBound) >= 1.1);
});

test('larger scale and shear decline to the caller fallback', () => {
  assert.equal(tryBoundNearOrthonormalStretch3x3([2, 0, 0, 0, 1, 0, 0, 0, 1]), null);
  assert.equal(tryBoundNearOrthonormalStretch3x3([1, 0, 0, 2, 1, 0, 0, 0, 1]), null);
  assert.equal(tryBoundNearOrthonormalStretch3x3([3, 0, 0, 0, 3, 0, 0, 0, 3]), null);
});

test('accessor-backed inputs are snapshotted before Gram evaluation', () => {
  const values = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const reads = new Array<number>(9).fill(0);
  const source: { length: number; [index: number]: number } = { length: 9 };
  for (let index = 0; index < 9; index += 1) {
    Object.defineProperty(source, index, {
      get() {
        reads[index] = reads[index]! + 1;
        return reads[index] === 1 ? values[index]! : 2;
      },
    });
  }
  const bound = tryBoundNearOrthonormalStretch3x3(source);
  assert.ok(bound !== null && bound >= 1);
  assert.deepEqual(reads, new Array<number>(9).fill(1));
});

test('subnormal perturbations stay outward bounded and large matrices decline before risky arithmetic', () => {
  const subnormal = tryBoundNearOrthonormalStretch3x3([
    1, 0, 0,
    Number.MIN_VALUE, 1, 0,
    0, 0, 1,
  ]);
  assert.notEqual(subnormal, null);
  assert.ok(subnormal! >= 1);
  assert.equal(tryBoundNearOrthonormalStretch3x3([
    Number.MAX_VALUE, 0, 0,
    0, 1, 0,
    0, 0, 1,
  ]), null);
});

test('validates matrix shape and finite entries', () => {
  assert.throws(() => tryBoundNearOrthonormalStretch3x3([1, 0, 0]), /nine/);
  assert.throws(() => tryBoundNearOrthonormalStretch3x3([1, 0, 0, 0, NaN, 0, 0, 0, 1]), /finite/);
  assert.throws(() => tryBoundNearOrthonormalStretch3x3([Infinity, 0, 0, 0, 1, 0, 0, 0, 1]), /finite/);
});
