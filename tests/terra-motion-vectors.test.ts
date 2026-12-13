import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeTerraMotionVectorsCpu,
  TerraMotionVectorError,
} from '../src/terra/postprocess/motion-vectors.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

test('CPU motion vectors are previous-UV minus current-UV for supplied deformed positions', () => {
  const current = new Float32Array([
    0.2, 0.2, 0.5, 1,
    0.4, 0.0, 0.5, 1,
  ]);
  const previous = new Float32Array([
    0.0, 0.0, 0.5, 1,
    0.4, 0.0, 0.5, 1,
  ]);
  const result = computeTerraMotionVectorsCpu(current, identity, previous, identity);
  assert.equal(result.validCount, 2);
  assert.ok(Math.abs(result.values[0]! + 0.1) < 1e-7);
  assert.ok(Math.abs(result.values[1]! - 0.1) < 1e-7);
  assert.equal(result.values[2], 1);
  assert.equal(result.values[3], 0);
  assert.equal(result.values[4], 0);
  assert.equal(result.values[5], 0);
  assert.equal(result.values[6], 1);
});

test('missing history fails open to zero motion with invalid history markers', () => {
  const result = computeTerraMotionVectorsCpu(
    new Float32Array([0.1, 0.2, 0.3, 1, -0.2, 0.1, 0.7, 1]),
    identity,
  );
  assert.equal(result.validCount, 0);
  assert.deepEqual(Array.from(result.values), new Array(8).fill(0));
});

test('invalid current/previous clips fail open per vertex without contaminating neighboring data', () => {
  const current = new Float32Array([
    0.2, 0.1, 0.5, 1,
    0.2, 0.1, 0.5, 1,
    0.2, 0.1, 1.2, 1,
  ]);
  const previous = new Float32Array([
    0.1, 0.1, 0.5, 1,
    1.2, 0.1, 0.5, 1,
    0.1, 0.1, 0.5, 1,
  ]);
  const result = computeTerraMotionVectorsCpu(current, identity, previous, identity);
  assert.equal(result.validCount, 1);
  assert.equal(result.values[2], 1);
  assert.equal(result.values[6], 0);
  assert.equal(result.values[10], 0);
  assert.deepEqual(Array.from(result.values.slice(4, 8)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(result.values.slice(8, 12)), [0, 0, 0, 0]);
});

test('clip w at or behind the camera is invalid while input shape and matrix errors reject', () => {
  const behindCamera = new Float32Array([
    0.1, 0.2, 0.5, 1,
  ]);
  const projection = new Float32Array(identity);
  projection[15] = -1;
  const result = computeTerraMotionVectorsCpu(behindCamera, identity, behindCamera, projection);
  assert.equal(result.validCount, 0);
  assert.deepEqual(Array.from(result.values), [0, 0, 0, 0]);
  assert.throws(() => computeTerraMotionVectorsCpu(new Float32Array([1, 2, 3]), identity), /VEC4 positions/);
  assert.throws(() => computeTerraMotionVectorsCpu(behindCamera, new Float32Array(15)), /16 matrix values/);
  assert.throws(
    () => computeTerraMotionVectorsCpu(behindCamera, identity, new Float32Array(8), identity),
    /counts must match/,
  );
  const nonFinite = new Float32Array(identity);
  nonFinite[3] = Number.NaN;
  assert.throws(() => computeTerraMotionVectorsCpu(behindCamera, nonFinite), /finite Float32/);
  assert.throws(
    () => computeTerraMotionVectorsCpu(new Float32Array([Number.POSITIVE_INFINITY, 0, 0, 1]), identity),
    (error: unknown) => error instanceof TerraMotionVectorError,
  );
});
