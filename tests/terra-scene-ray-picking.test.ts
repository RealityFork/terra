import assert from 'node:assert/strict';
import test from 'node:test';
import { SceneRayPickingError, pickStaticScene, type StaticRayPickObject } from '../src/terra/interaction/scene-ray-picking.ts';

const inverseViewProjection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);
const viewport = { x: 40, y: 70, width: 200, height: 120 };
const cursor = [140, 130];
const positions = new Float32Array([
  -1, -1, 0,
  1, -1, 0,
  0, 1, 0,
]);
const indices = new Uint32Array([0, 1, 2]);
const centerRayFromAbove = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -1, 0,
  0, 0, 2, 1,
]);

function translated(z: number, x = 0, scale = 1): Float32Array {
  return new Float32Array([
    scale, 0, 0, 0,
    0, scale, 0, 0,
    0, 0, scale, 0,
    x, 0, z, 1,
  ]);
}

function object(
  id: string,
  worldMatrix: ArrayLike<number>,
  doubleSided = true,
  frontFace?: 'ccw' | 'cw',
): StaticRayPickObject {
  return { id, positions, indices, worldMatrix, doubleSided, ...(frontFace ? { frontFace } : {}) };
}

function pick(objects: readonly StaticRayPickObject[]) {
  return pickStaticScene({ cursor, viewport, inverseViewProjection, objects });
}

function close(actual: number, expected: number, tolerance = 1e-6): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${expected}, got ${actual}`);
}

test('selects the closest among instances sharing geometry independent of input order', () => {
  const closeInstance = object('near-scaled', translated(2, 0, 2));
  const farInstance = object('far-small', translated(4, 0, 0.5));
  for (const list of [[farInstance, closeInstance], [closeInstance, farInstance]]) {
    const hit = pick(list);
    assert.ok(hit);
    assert.equal(hit.objectId, 'near-scaled');
    close(hit.distance, 2);
    assert.equal(hit.triangleIndex, 0);
    close(hit.point[2], 2);
  }
  assert.strictEqual(closeInstance.positions, farInstance.positions);
  assert.strictEqual(closeInstance.indices, farInstance.indices);
});

test('returns undefined when all objects miss and for an empty object list', () => {
  assert.equal(pick([]), undefined);
  assert.equal(pick([
    object('offset-x', translated(2, 20)),
    object('behind', translated(-2)),
  ]), undefined);
});

test('uses the matrix supplied at each call so external animation updates are observed', () => {
  const initial = pick([object('animated-transform', translated(2))]);
  assert.ok(initial);
  close(initial.distance, 2);

  const updated = pick([object('animated-transform', translated(5))]);
  assert.ok(updated);
  assert.equal(updated.objectId, 'animated-transform');
  close(updated.distance, 5);
  close(updated.point[2], 5);
});

test('maps double-sided policy to the mesh picker backface contract', () => {
  assert.ok(pick([object('two-sided', translated(2), true)]));
  assert.equal(pick([object('front-face-only', translated(2), false)]), undefined);
});

test('matches viewer CW front-face culling for a negative-X-scale instance', () => {
  const reflected = new Float32Array([
    -1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  const query = (frontFace: 'ccw' | 'cw') => pickStaticScene({
    cursor: [140, 130],
    viewport,
    inverseViewProjection: centerRayFromAbove,
    objects: [object('reflected', reflected, false, frontFace)],
  });
  assert.equal(query('ccw'), undefined);
  const hit = query('cw');
  assert.ok(hit);
  assert.equal(hit.objectId, 'reflected');
  close(hit.point[2], 0);
});

test('resolves exact ties by stable id and validates ids and object policy', () => {
  const hit = pick([object('zeta', translated(2)), object('alpha', translated(2))]);
  assert.ok(hit);
  assert.equal(hit.objectId, 'alpha');

  assert.throws(() => pick([object('duplicate', translated(2)), object('duplicate', translated(3))]), /duplicate object id/);
  assert.throws(() => pick([object('  ', translated(2))]), /non-empty string id/);
  assert.throws(() => pick([{ ...object('bad-side', translated(2)), doubleSided: 1 as unknown as boolean }]), SceneRayPickingError);
});

test('wraps invalid object geometry errors with the object id', () => {
  assert.throws(() => pick([{
    ...object('broken', translated(2)),
    indices: new Uint32Array([0, 1, 7]),
  }]), /object broken: triangle 0 contains an index/);
});

test('validates the screen ray even when the scene has no objects', () => {
  assert.throws(() => pickStaticScene({
    cursor: [500, 130],
    viewport,
    inverseViewProjection,
    objects: [],
  }), /inside the viewport/);
});
