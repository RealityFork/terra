import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraMaskAlphaMipChain,
  MAX_TERRA_MASK_ALPHA_MIP_TEXELS,
} from '../src/terra/materials/mask-alpha-mipmap.ts';

function coverage(alpha: Float32Array, cutoff: number): number {
  let count = 0;
  for (const value of alpha) if (value >= cutoff) count += 1;
  return count / alpha.length;
}

test('area-filters NPOT alpha mip levels and keeps discrete MASK coverage nearest to the base ratio', () => {
  const source = new Float32Array([
    1, 0, 0.9, 0.1, 1,
    0, 0.8, 0.2, 0.7, 0,
    1, 0.1, 0.6, 0, 0.9,
  ]);
  const original = source.slice();
  const cutoff = 0.5;
  const chain = createTerraMaskAlphaMipChain(source, 5, 3, cutoff);

  assert.deepEqual(chain.map(({ width, height }) => [width, height]), [
    [5, 3],
    [2, 1],
    [1, 1],
  ]);
  assert.deepEqual(source, original, 'input alpha is not modified');
  const baseCoverage = coverage(chain[0]!.alpha, cutoff);
  assert.equal(chain[0]!.targetCoverage, baseCoverage);
  for (const level of chain) {
    assert.ok(level.alpha.every((alpha) => Number.isFinite(alpha) && alpha >= 0 && alpha <= 1));
    assert.equal(level.coverage, coverage(level.alpha, cutoff));
    const nearestRepresentableCoverage = Math.round(baseCoverage * level.alpha.length) / level.alpha.length;
    assert.equal(level.coverage, nearestRepresentableCoverage);
    assert.equal(level.targetCoverage, baseCoverage);
  }
});

test('handles cutoff boundaries zero and one, including exact inclusive equality', () => {
  const source = new Float32Array([0, 1, 1, 0]);
  const zeroCutoff = createTerraMaskAlphaMipChain(source, 4, 1, 0);
  assert.ok(zeroCutoff.every((level) => level.coverage === 1));
  assert.ok(zeroCutoff.every((level) => level.alpha.every((value) => value >= 0)));

  const oneCutoff = createTerraMaskAlphaMipChain(new Float32Array([1, 1, 1, 0, 0]), 5, 1, 1);
  assert.equal(oneCutoff[0]!.coverage, 0.6);
  assert.equal(oneCutoff[1]!.coverage, 0.5);
  assert.equal(oneCutoff[1]!.alpha[0], 1);
  assert.equal(oneCutoff[2]!.coverage, 1, 'one texel is the nearest representable coverage to 0.6');
  assert.equal(oneCutoff[2]!.alpha[0], 1, 'comparison is inclusive at alpha == cutoff');

  const noCoveredSource = createTerraMaskAlphaMipChain(new Float32Array([0, 0, 0, 0]), 2, 2, 0.5);
  assert.ok(noCoveredSource.every((level) => level.coverage === 0));
  assert.ok(noCoveredSource.every((level) => level.alphaScale === 1 || level.alphaScale === 0));
});

test('measures coverage with the Float32 cutoff uploaded by the viewer', () => {
  const source = new Float32Array([0, 0.5, 1, 1]);
  const tinyCutoff = Number.MIN_VALUE;
  assert.equal(Math.fround(tinyCutoff), 0);
  const tiny = createTerraMaskAlphaMipChain(source, 2, 2, tinyCutoff);
  assert.equal(tiny[0]!.targetCoverage, 1);
  assert.ok(tiny.every((level) => level.coverage === coverage(level.alpha, Math.fround(tinyCutoff))));

  const roundsDown = 0.50000001;
  assert.equal(Math.fround(roundsDown), 0.5);
  const rounded = createTerraMaskAlphaMipChain(source, 2, 2, roundsDown);
  assert.equal(rounded[0]!.targetCoverage, 0.75);
  assert.ok(rounded.every((level) => level.coverage === coverage(level.alpha, Math.fround(roundsDown))));
  assert.throws(() => createTerraMaskAlphaMipChain(source, 2, 2, 1e100), /Float32/);
});

test('chooses zero scale for zero coverage and allows cutoffs above one as empty coverage', () => {
  const zero = createTerraMaskAlphaMipChain(new Float32Array([0.1, 0.2, 0.3, 0.4]), 2, 2, 0.5);
  assert.equal(zero[1]!.coverage, 0);
  assert.equal(zero[1]!.alphaScale, 0);

  const aboveOne = createTerraMaskAlphaMipChain(new Float32Array([1, 1, 1, 1]), 2, 2, 1.01);
  assert.equal(aboveOne[0]!.coverage, 0);
  assert.equal(aboveOne[1]!.coverage, 0);
});

test('rejects invalid dimensions, cutoff, alpha values, and aggregate mip output above cap', () => {
  assert.throws(() => createTerraMaskAlphaMipChain(new Float32Array(3), 2, 2, 0.5), /length/);
  assert.throws(() => createTerraMaskAlphaMipChain([0, 1, 0, 1], 2, 2, Number.NaN), /cutoff/);
  assert.throws(() => createTerraMaskAlphaMipChain([0, 1, 0, 1], 2, 2, -0.1), /cutoff/);
  assert.throws(() => createTerraMaskAlphaMipChain([0, 1, 0, 1], 0, 2, 0.5), /width/);
  assert.throws(() => createTerraMaskAlphaMipChain([0, 1, 0, 1], 2, 2, 0.5, { maxMipTexels: 4 }), /maxMipTexels/);
  assert.throws(() => createTerraMaskAlphaMipChain([0, 1, 0, Number.POSITIVE_INFINITY], 2, 2, 0.5), /finite/);
  assert.throws(() => createTerraMaskAlphaMipChain([0, 1, 0, 1.01], 2, 2, 0.5), /\[0, 1\]/);
  assert.ok(MAX_TERRA_MASK_ALPHA_MIP_TEXELS > 1);
});
