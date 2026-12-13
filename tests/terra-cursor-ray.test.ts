import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4 } from '../src/math.ts';
import { CursorRayError, createCursorWorldRay, invertWebGpuViewProjection } from '../src/terra/interaction/cursor-ray.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

const viewport = { x: 100, y: 50, width: 200, height: 100 };

function close(actual: number, expected: number, tolerance = 1e-6): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${expected}, got ${actual}`);
}

test('maps CSS pixels through offset viewport with top-origin y and WebGPU near depth 0', () => {
  const ray = createCursorWorldRay({
    cursor: [150, 75],
    viewport,
    inverseViewProjection: identity,
  });
  close(ray.origin[0], -0.5);
  close(ray.origin[1], 0.5);
  close(ray.origin[2], 0);
  close(ray.direction[0], 0);
  close(ray.direction[1], 0);
  close(ray.direction[2], 1);
});

test('unprojects WebGPU NDC depth 0 and 1 for a perspective inverse projection', () => {
  const near = 0.5;
  const far = 10;
  const a = far / (near - far);
  const b = far * near / (near - far);
  const inversePerspective = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 0, 1 / b,
    0, 0, -1, a / b,
  ]);
  const ray = createCursorWorldRay({
    cursor: [200, 100],
    viewport: { x: 0, y: 0, width: 400, height: 200 },
    inverseViewProjection: inversePerspective,
  });
  close(ray.origin[2], -near);
  close(ray.direction[2], -1);
  close(ray.direction[0], 0);
  close(ray.direction[1], 0);
});

test('orthographic cursor rays have pixel-dependent origins and a common direction', () => {
  const left = createCursorWorldRay({
    cursor: [100, 100],
    viewport: { x: 0, y: 0, width: 200, height: 200 },
    inverseViewProjection: identity,
  });
  const right = createCursorWorldRay({
    cursor: [150, 100],
    viewport: { x: 0, y: 0, width: 200, height: 200 },
    inverseViewProjection: identity,
  });
  close(left.origin[0], 0);
  close(right.origin[0], 0.5);
  assert.deepEqual(left.direction, right.direction);
});

test('includes left/top viewport edges and excludes right/bottom edges', () => {
  assert.ok(createCursorWorldRay({ cursor: [100, 50], viewport, inverseViewProjection: identity }));
  assert.throws(() => createCursorWorldRay({ cursor: [300, 75], viewport, inverseViewProjection: identity }), /inside the viewport/);
  assert.throws(() => createCursorWorldRay({ cursor: [150, 150], viewport, inverseViewProjection: identity }), /inside the viewport/);
});

test('rejects zero homogeneous w at either unprojected depth', () => {
  const farWZero = identity.slice();
  farWZero[11] = -1;
  assert.throws(() => createCursorWorldRay({
    cursor: [200, 100],
    viewport: { x: 0, y: 0, width: 400, height: 200 },
    inverseViewProjection: farWZero,
  }), /far point has zero or unstable/);

  const bothWZero = identity.slice();
  bothWZero[15] = 0;
  assert.throws(() => createCursorWorldRay({
    cursor: [200, 100],
    viewport: { x: 0, y: 0, width: 400, height: 200 },
    inverseViewProjection: bothWZero,
  }), /near point has zero or unstable/);
});

test('rejects a degenerate unprojected ray', () => {
  const flatDepth = identity.slice();
  flatDepth[10] = 0;
  flatDepth[14] = 0;
  assert.throws(() => createCursorWorldRay({
    cursor: [200, 100],
    viewport: { x: 0, y: 0, width: 400, height: 200 },
    inverseViewProjection: flatDepth,
  }), /degenerate ray/);
});

test('inverts a WebGPU perspective view-projection and returns its center camera ray', () => {
  const projection = mat4.create();
  const view = mat4.create();
  const viewProjection = mat4.create();
  mat4.perspectiveZO(projection, Math.PI / 2, 1, 0.1, 100);
  mat4.lookAt(view, new Float32Array([0, 0, 5]), new Float32Array([0, 0, 0]), [0, 1, 0]);
  mat4.multiply(viewProjection, projection, view);
  const inverse = invertWebGpuViewProjection(viewProjection);
  const ray = createCursorWorldRay({
    cursor: [50, 50],
    viewport: { x: 0, y: 0, width: 100, height: 100 },
    inverseViewProjection: inverse,
  });
  close(ray.origin[2], 4.9, 2e-5);
  close(ray.direction[0], 0, 2e-5);
  close(ray.direction[1], 0, 2e-5);
  close(ray.direction[2], -1, 2e-5);
});

test('rejects singular and malformed view-projection matrices before inversion', () => {
  assert.throws(() => invertWebGpuViewProjection(new Float32Array(15)), /at least 16 elements/);
  assert.throws(() => invertWebGpuViewProjection(new Float32Array(16)), /singular/);
  const invalid = identity.slice();
  invalid[7] = Number.NaN;
  assert.throws(() => invertWebGpuViewProjection(invalid), /finite/);
});

test('rejects invalid cursor, viewport, and inverse matrix inputs', () => {
  assert.throws(() => createCursorWorldRay({ cursor: [0], viewport, inverseViewProjection: identity }), /cursor/);
  assert.throws(() => createCursorWorldRay({ cursor: [Number.NaN, 60], viewport, inverseViewProjection: identity }), /cursor x must be finite/);
  assert.throws(() => createCursorWorldRay({ cursor: [150, 60], viewport: { ...viewport, width: 0 }, inverseViewProjection: identity }), /must be positive/);
  assert.throws(() => createCursorWorldRay({ cursor: [150, 60], viewport, inverseViewProjection: new Float32Array(15) }), CursorRayError);
  const nonFinite = identity.slice();
  nonFinite[0] = Number.POSITIVE_INFINITY;
  assert.throws(() => createCursorWorldRay({ cursor: [150, 60], viewport, inverseViewProjection: nonFinite }), /component 0 must be finite/);
});
