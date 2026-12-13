import assert from 'node:assert/strict';
import test from 'node:test';
import { RayPickingError, rayPickIndexedMesh } from '../src/terra/interaction/ray-picking.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

const trianglePositions = new Float32Array([
  -1, -1, 0,
  1, -1, 0,
  0, 1, 0,
]);
const triangleIndices = new Uint32Array([0, 1, 2]);

function pick(options: {
  positions?: ArrayLike<number>;
  indices?: ArrayLike<number>;
  worldMatrix?: ArrayLike<number>;
  origin?: ArrayLike<number>;
  direction?: ArrayLike<number>;
  backfaceCulling?: boolean;
  frontFace?: 'ccw' | 'cw';
} = {}) {
  return rayPickIndexedMesh({
    positions: options.positions ?? trianglePositions,
    indices: options.indices ?? triangleIndices,
    worldMatrix: options.worldMatrix ?? identity,
    origin: options.origin ?? [0, 0, 2],
    direction: options.direction ?? [0, 0, -1],
    ...(options.backfaceCulling === undefined ? {} : { backfaceCulling: options.backfaceCulling }),
    ...(options.frontFace === undefined ? {} : { frontFace: options.frontFace }),
  });
}

function close(actual: number, expected: number, tolerance = 1e-6): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${expected}, got ${actual}`);
}

test('returns nearest world-space hit point, distance, barycentrics, and triangle ordinal', () => {
  const hit = pick({ direction: [0, 0, -4] });
  assert.ok(hit);
  close(hit.distance, 2);
  assert.deepEqual(hit.point, [0, 0, 0]);
  close(hit.barycentric[0], 0.25);
  close(hit.barycentric[1], 0.25);
  close(hit.barycentric[2], 0.5);
  close(hit.barycentric.reduce((sum, weight) => sum + weight, 0), 1);
  assert.equal(hit.triangleIndex, 0);
});

test('returns undefined for a miss and for a triangle behind the ray', () => {
  assert.equal(pick({ origin: [3, 0, 2] }), undefined);
  assert.equal(pick({ origin: [0, 0, -2], direction: [0, 0, -1] }), undefined);
});

test('chooses the closest triangle and ignores farther intersections', () => {
  const positions = new Float32Array([
    -1, -1, 0, 1, -1, 0, 0, 1, 0,
    -1, -1, -2, 1, -1, -2, 0, 1, -2,
  ]);
  const hit = pick({ positions, indices: new Uint32Array([0, 1, 2, 3, 4, 5]), origin: [0, 0, 3] });
  assert.ok(hit);
  assert.equal(hit.triangleIndex, 0);
  close(hit.distance, 3);
  assert.deepEqual(hit.point, [0, 0, 0]);
});

test('transforms object vertices into world space under rotation, nonuniform and negative scale', () => {
  // Rz(90deg) * scale(-2, 3, -4), then translate by (4, -2, 5).
  const matrix = new Float32Array([
    0, -2, 0, 0,
    -3, 0, 0, 0,
    0, 0, -4, 0,
    4, -2, 5, 1,
  ]);
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const hit = pick({
    positions,
    indices: triangleIndices,
    worldMatrix: matrix,
    origin: [3, -2.5, 8],
    direction: [0, 0, -5],
  });
  assert.ok(hit);
  close(hit.distance, 3);
  close(hit.point[0], 3);
  close(hit.point[1], -2.5);
  close(hit.point[2], 5);
  close(hit.barycentric[0], 5 / 12);
  close(hit.barycentric[1], 1 / 4);
  close(hit.barycentric[2], 1 / 3);
});

test('translation moves hits and preserves comparable world-ray distance', () => {
  const translated = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    2, 0, -3, 1,
  ]);
  const hit = pick({ worldMatrix: translated, origin: [2, 0, 1] });
  assert.ok(hit);
  close(hit.distance, 4);
  assert.deepEqual(hit.point, [2, 0, -3]);
});

test('is two-sided by default; optional culling follows transformed world winding', () => {
  const reversed = new Uint32Array([0, 2, 1]);
  assert.ok(pick({ indices: reversed }));
  assert.equal(pick({ indices: reversed, backfaceCulling: true }), undefined);
  assert.ok(pick({ backfaceCulling: true }));
});

test('front-face culling follows the viewer winding mode under a reflected instance', () => {
  const reflectedX = new Float32Array([
    -1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  const common = {
    worldMatrix: reflectedX,
    origin: [0, 0, 2],
    direction: [0, 0, -1],
    backfaceCulling: true,
  } as const;
  assert.equal(pick({ ...common, frontFace: 'ccw' }), undefined);
  assert.ok(pick({ ...common, frontFace: 'cw' }));
});

test('degenerate triangles do not produce hits', () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]);
  assert.equal(pick({ positions, origin: [1, 0, 1] }), undefined);
});

test('rejects malformed ray, geometry, indices, and non-affine transforms', () => {
  assert.throws(() => pick({ direction: [0, 0, 0] }), /non-zero finite length/);
  assert.throws(() => pick({ origin: [0, Number.NaN, 1] }), /finite Float32/);
  assert.throws(() => pick({ positions: [0, 0, 0, Number.POSITIVE_INFINITY, 0, 0, 0, 1, 0] }), /finite Float32/);
  assert.throws(() => pick({ positions: [0, 0, 0, 1, 0] }), /divisible by three/);
  assert.throws(() => pick({ indices: [0, 1] }), /divisible by three/);
  assert.throws(() => pick({ indices: [0, 1, 3] }), /outside the vertex array/);
  assert.throws(() => pick({ indices: [0, -1, 2] }), /outside the vertex array/);
  assert.throws(() => pick({ worldMatrix: new Float32Array(15) }), /worldMatrix/);
  const projective = identity.slice();
  projective[3] = 0.25;
  assert.throws(() => pick({ worldMatrix: projective }), /must be affine/);
  assert.throws(() => pick({ backfaceCulling: 1 as unknown as boolean }), RayPickingError);
});
