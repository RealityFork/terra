import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4, vec3 } from '../src/math.ts';
import { classifySphere, classifyWorldAabb, extractFrustumPlanes } from '../src/terra/geometry/frustum.ts';

function perspectiveFrustum() {
  const view = mat4.create();
  mat4.lookAt(view, vec3.fromValues(0, 0, 5), vec3.fromValues(0, 0, 0), [0, 1, 0]);
  const projection = mat4.create();
  mat4.perspectiveZO(projection, Math.PI / 2, 1, 1, 10);
  const viewProjection = mat4.create();
  mat4.multiply(viewProjection, projection, view);
  return extractFrustumPlanes(viewProjection);
}

function orthographicFrustum() {
  // Orthographic camera looking down -Z, with WebGPU [0, 1] depth mapping.
  const left = -4, right = 0, bottom = -3, top = 1, near = 1, far = 9;
  const projection = new Float32Array([
    2 / (right - left), 0, 0, 0,
    0, 2 / (top - bottom), 0, 0,
    0, 0, 1 / (near - far), 0,
    -(right + left) / (right - left),
    -(top + bottom) / (top - bottom),
    near / (near - far),
    1,
  ]);
  return extractFrustumPlanes(projection);
}

test('perspective frustum classifies view interior, lateral exterior, near/far, and points behind camera', () => {
  const frustum = perspectiveFrustum();

  assert.equal(classifySphere(frustum, [0, 0, 0], 0.1), 'inside');
  assert.equal(classifySphere(frustum, [0, 0, 4.2], 0.1), 'outside', 'closer than near plane');
  assert.equal(classifySphere(frustum, [0, 0, -5.2], 0.1), 'outside', 'beyond far plane');
  assert.equal(classifySphere(frustum, [0, 0, 5.2], 0.1), 'outside', 'behind the camera');
  assert.equal(classifySphere(frustum, [20, 0, 0], 0.25), 'outside', 'beyond the side plane');

  assert.equal(classifySphere(frustum, [0, 0, 3.5], 0.5), 'intersect', 'sphere tangent to near plane');
  assert.equal(classifySphere(frustum, [0, 0, 3.75], 1), 'intersect', 'sphere crosses near plane');
});

test('orthographic frustum works for negative world coordinates and distinguishes AABB relations', () => {
  const frustum = orthographicFrustum();

  assert.equal(classifyWorldAabb(frustum, [-3.5, -2.5, -4], [-2.5, -1.5, -2]), 'inside');
  assert.equal(classifyWorldAabb(frustum, [-5, -1, -4], [-3, 0, -2]), 'intersect');
  assert.equal(classifyWorldAabb(frustum, [1, -1, -4], [2, 0, -2]), 'outside');
  assert.equal(classifyWorldAabb(frustum, [-3, -2, 0], [-2, -1, 2]), 'outside', 'in front of near plane');
  assert.equal(classifyWorldAabb(frustum, [-3, -2, -12], [-2, -1, -10]), 'outside', 'behind far plane');

  assert.equal(classifySphere(frustum, [-2, -1, -5], 0), 'inside');
  assert.equal(classifySphere(frustum, [-4.5, -1, -5], 0.5), 'intersect', 'sphere tangent to left plane');
});

test('AABB touching a plane is retained as intersecting', () => {
  const frustum = orthographicFrustum();
  assert.equal(classifyWorldAabb(frustum, [-4, -1, -5], [-3, 0, -4]), 'intersect');
});

test('rejects degenerate or invalid matrices and invalid bounds explicitly', () => {
  assert.throws(() => extractFrustumPlanes([1, 2, 3]), /exactly 16/);
  const nonFinite = mat4.create();
  nonFinite[0] = Number.NaN;
  assert.throws(() => extractFrustumPlanes(nonFinite), /must be finite/);
  assert.throws(() => extractFrustumPlanes(new Float32Array(16)), /degenerate/);

  const frustum = perspectiveFrustum();
  assert.throws(() => classifySphere(frustum, [0, 0, Number.POSITIVE_INFINITY], 1), /must be finite/);
  assert.throws(() => classifySphere(frustum, [0, 0, 0], -1), /nonnegative/);
  assert.throws(() => classifyWorldAabb(frustum, [2, 0, 0], [1, 1, 1]), /must not exceed/);
  assert.throws(() => classifyWorldAabb(frustum, [0, 0, 0], [1, Number.NaN, 1]), /must be finite/);
});
