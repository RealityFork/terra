import assert from 'node:assert/strict';
import test from 'node:test';
import {
  PunctualLightTransformError,
  transformPunctualLightNode,
} from '../src/terra/lighting/punctual-light-transform.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function close(actual: readonly number[], expected: readonly number[], epsilon = 1e-6): void {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    assert.ok(Math.abs(actual[i]! - expected[i]!) <= epsilon, `component ${i}: ${actual[i]} != ${expected[i]}`);
  }
}

test('uses the world origin as light position and local -Z as the default direction', () => {
  const translated = new Float32Array(identity);
  translated[12] = 4;
  translated[13] = -2;
  translated[14] = 7;
  const result = transformPunctualLightNode(translated);
  assert.deepEqual(result.position, [4, -2, 7]);
  assert.deepEqual(result.direction, [0, 0, -1]);
});

test('rotates local -Z into normalized world direction', () => {
  // +90 degree Y rotation: local -Z becomes world -X.
  const rotationY90 = new Float32Array([
    0, 0, -1, 0,
    0, 1, 0, 0,
    1, 0, 0, 0,
    3, 4, 5, 1,
  ]);
  const result = transformPunctualLightNode(rotationY90);
  assert.deepEqual(result.position, [3, 4, 5]);
  close(result.direction, [-1, 0, 0]);
  assert.ok(Math.abs(Math.hypot(...result.direction) - 1) < 1e-6);
});

test('applies scale along local -Z: X/Y scaling leaves direction and negative Z reverses it', () => {
  const scaled = new Float32Array([
    2, 0, 0, 0,
    0, 3, 0, 0,
    0, 0, -4, 0,
    1, 2, 3, 1,
  ]);
  const result = transformPunctualLightNode(scaled);
  assert.deepEqual(result.position, [1, 2, 3]);
  assert.deepEqual(result.direction, [0, 0, 1]);

  const reflectedXY = new Float32Array([
    -2, 0, 0, 0,
    0, -3, 0, 0,
    0, 0, 4, 0,
    0, 0, 0, 1,
  ]);
  assert.deepEqual(transformPunctualLightNode(reflectedXY).direction, [0, 0, -1]);
});

test('rejects shear induced by a non-uniformly scaled parent and rotated child', () => {
  const rootTwoByOneByOneThenChildY45 = new Float32Array([
    1.4142135, 0, -0.70710677, 0,
    0, 1, 0, 0,
    1.4142135, 0, 0.70710677, 0,
    0, 0, 0, 1,
  ]);
  assert.throws(
    () => transformPunctualLightNode(rootTwoByOneByOneThenChildY45),
    /contains shear/,
  );
});

test('rejects malformed, non-finite, projective, and direction-collapsing matrices', () => {
  assert.throws(
    () => transformPunctualLightNode(null as unknown as ArrayLike<number>),
    PunctualLightTransformError,
  );
  assert.throws(
    () => transformPunctualLightNode(new Float32Array(15)),
    /exactly 16 components/,
  );
  const nonFinite = new Float32Array(identity);
  nonFinite[8] = NaN;
  assert.throws(() => transformPunctualLightNode(nonFinite), /component 8 must be finite/);

  const projective = new Float32Array(identity);
  projective[3] = 0.1;
  assert.throws(() => transformPunctualLightNode(projective), /must be affine/);

  const collapsed = new Float32Array(identity);
  collapsed[10] = 0;
  assert.throws(() => transformPunctualLightNode(collapsed), /collapses the punctual light direction/);
});
