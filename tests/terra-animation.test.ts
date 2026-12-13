import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AnimationSamplingError,
  prepareAnimationSampler,
  sampleAnimationSampler,
} from '../src/terra/animation/animation.ts';

function close(actual: ArrayLike<number>, expected: readonly number[], epsilon = 1e-5): void {
  assert.equal(actual.length, expected.length);
  for (let index = 0; index < expected.length; index += 1) {
    assert.ok(Math.abs(actual[index]! - expected[index]!) <= epsilon,
      `component ${index}: expected ${expected[index]}, got ${actual[index]}`);
  }
}

test('STEP and LINEAR sample vector channels, including exact key times and clamped ends', () => {
  const step = {
    input: [1, 3],
    output: [2, 4, 6, 8, 10, 12],
    targetPath: 'translation' as const,
    interpolation: 'STEP' as const,
  };
  close(sampleAnimationSampler(step, 2.99), [2, 4, 6]);
  close(sampleAnimationSampler(step, 3), [8, 10, 12]);
  close(sampleAnimationSampler(step, -10), [2, 4, 6]);
  close(sampleAnimationSampler(step, 10), [8, 10, 12]);

  close(sampleAnimationSampler({ ...step, interpolation: 'LINEAR' }, 2), [5, 7, 9]);
});

test('prepared samplers support repeated sampling and isolate source-array mutations', () => {
  const input = [0, 2];
  const output = [1, 3, 5, 7, 9, 11];
  const sampler = { input, output, targetPath: 'translation' as const, interpolation: 'LINEAR' as const };
  const prepared = prepareAnimationSampler(sampler);

  close(prepared.sample(1), [4, 6, 8]);
  input[1] = 4;
  output[3] = 100;
  close(prepared.sample(1), [4, 6, 8]);
  close(prepared.sample(0.5), [2.5, 4.5, 6.5]);
});

test('weights use SCALAR accessor components packed as one morph-weight tuple per key', () => {
  const sampler = {
    input: [0, 2],
    output: [0, 1, 0.5, 0.25],
    targetPath: 'weights' as const,
    weightsCount: 2,
    interpolation: 'LINEAR' as const,
  };
  close(sampleAnimationSampler(sampler, 1), [0.25, 0.625]);
});

test('CUBICSPLINE applies duration-scaled Hermite tangents with glTF triplet strides', () => {
  // Per key: in tangent, value, out tangent. Values are 0 and 2; tangents are zero.
  const sampler = {
    input: [0, 2],
    output: [
      0, 0, 0,  0, 0, 0,  0, 0, 0,
      0, 0, 0,  2, 2, 2,  0, 0, 0,
    ],
    targetPath: 'translation' as const,
    interpolation: 'CUBICSPLINE' as const,
  };
  close(sampleAnimationSampler(sampler, 1), [1, 1, 1]);
  close(sampleAnimationSampler(sampler, -1), [0, 0, 0]);
  close(sampleAnimationSampler(sampler, 3), [2, 2, 2]);
});

test('rejects sampled values that overflow the Float32 result format', () => {
  const duration = Math.fround(1e38);
  const tangent = Math.fround(1e38);
  const cubic = {
    input: [0, duration],
    output: [
      0, 0, 0,  0, 0, 0,  tangent, 0, 0,
      0, 0, 0,  0, 0, 0,  0, 0, 0,
    ],
    targetPath: 'translation' as const,
    interpolation: 'CUBICSPLINE' as const,
  };
  assert.throws(
    () => sampleAnimationSampler(cubic, duration / 2),
    /exceeds the finite FLOAT range/,
  );
  assert.throws(
    () => sampleAnimationSampler({
      input: [0, 1],
      output: [1e39, 0, 0, 1e39, 0, 0],
      targetPath: 'translation',
      interpolation: 'LINEAR',
    }, 0),
    /exceeds the finite FLOAT range/,
  );
});

test('CUBICSPLINE morph weights keep scalar accessor values in triplet order', () => {
  const sampler = {
    input: [0, 1],
    output: [
      0, 0.2, 0,
      0, 0.8, 0,
    ],
    targetPath: 'weights' as const,
    weightsCount: 1,
    interpolation: 'CUBICSPLINE' as const,
  };
  close(sampleAnimationSampler(sampler, 0.5), [0.5]);
});

test('LINEAR rotation uses normalized shortest-path quaternion slerp', () => {
  const halfTurn = [0, 0, 1, 0];
  const sameRotationOppositeSign = [0, 0, -1, 0];
  const result = sampleAnimationSampler({
    input: [0, 1],
    output: [...halfTurn, ...sameRotationOppositeSign],
    targetPath: 'rotation',
    interpolation: 'LINEAR',
  }, 0.5);
  close(result, halfTurn);
  close([Math.hypot(result[0]!, result[1]!, result[2]!, result[3]!)], [1]);
});

test('LINEAR rotation follows the short arc between identity and a 180 degree Z turn', () => {
  const result = sampleAnimationSampler({
    input: [0, 1],
    output: [0, 0, 0, 1, 0, 0, 1, 0],
    targetPath: 'rotation',
    interpolation: 'LINEAR',
  }, 0.5);
  close(result, [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
});

test('CUBICSPLINE rotation is normalized after component-wise Hermite interpolation', () => {
  const sampler = {
    input: [0, 1],
    output: [
      0, 0, 0, 0,  0, 0, 0, 1,  0, 0, 0, 0,
      0, 0, 0, 0,  0, 0, 1, 0,  0, 0, 0, 0,
    ],
    targetPath: 'rotation' as const,
    interpolation: 'CUBICSPLINE' as const,
  };
  const result = sampleAnimationSampler(sampler, 0.5);
  close(result, [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
});

test('single-key samplers return that key value for any finite time', () => {
  close(sampleAnimationSampler({
    input: [5],
    output: [3, 2, 1],
    targetPath: 'scale',
  }, -100), [3, 2, 1]);
  assert.throws(() => sampleAnimationSampler({
    input: [5], output: [0, 0, 0, 0], targetPath: 'rotation',
  }, 100), AnimationSamplingError);
});

test('rejects malformed times, outputs, interpolation, dimensions, and non-finite samples', () => {
  const base = { input: [0, 1], output: [0, 0, 0, 1, 1, 1], targetPath: 'translation' as const };
  assert.throws(() => sampleAnimationSampler({ ...base, input: [] }, 0), AnimationSamplingError);
  assert.throws(() => sampleAnimationSampler({ ...base, input: [0, 0] }, 0), /strictly increasing/);
  assert.throws(() => sampleAnimationSampler({ ...base, input: [0, Number.NaN] }, 0), /finite/);
  assert.throws(() => sampleAnimationSampler({ ...base, input: [-1, 0] }, 0), /non-negative/);
  assert.throws(() => sampleAnimationSampler({
    input: [0], output: [0, 0, 0, 0, 0, 0, 0, 0, 0],
    targetPath: 'translation', interpolation: 'CUBICSPLINE',
  }, 0), /at least two/);
  assert.throws(() => sampleAnimationSampler({ ...base, output: [0] }, 0), /exactly/);
  assert.throws(() => sampleAnimationSampler({ ...base, output: [0, 0, 0, 1, Infinity, 1] }, 0), /finite/);
  assert.throws(() => sampleAnimationSampler({ ...base, interpolation: 'SPLINE' as never }, 0), /interpolation/);
  assert.throws(() => sampleAnimationSampler({
    input: [0], output: [1], targetPath: 'weights', weightsCount: 0,
  }, 0), /weightsCount/);
  assert.throws(() => sampleAnimationSampler({ ...base, weightsCount: 1 }, 0), /only valid/);
  assert.throws(() => sampleAnimationSampler(base, Number.NaN), /sample time/);
  assert.throws(() => sampleAnimationSampler({
    input: [0], output: [0, 0, 0, 0], targetPath: 'rotation',
  }, 0), /non-zero/);
});
