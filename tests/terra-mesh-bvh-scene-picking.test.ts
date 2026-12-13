import assert from 'node:assert/strict';
import test from 'node:test';
import { buildIndexedMeshBvh } from '../src/terra/geometry/mesh-bvh.ts';
import { MeshBvhScenePickingError, pickBvhSceneAtCursor, type StaticBvhInstance } from '../src/terra/geometry/mesh-bvh-scene-picking.ts';

const positionsZ0 = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
const positionsZ1 = new Float32Array([-1, -1, 1, 1, -1, 1, 0, 1, 1]);
const indices = new Uint32Array([0, 1, 2]);
const bvhZ0 = buildIndexedMeshBvh(positionsZ0, indices);
const bvhZ1 = buildIndexedMeshBvh(positionsZ1, indices);
const inverseViewProjection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);
const viewport = { x: 40, y: 20, width: 100, height: 80 };
const cursor = [90, 60];

function transform(sx: number, sy: number, sz: number, tx: number, ty: number, tz: number): Float32Array {
  return new Float32Array([
    sx, 0, 0, 0,
    0, sy, 0, 0,
    0, 0, sz, 0,
    tx, ty, tz, 1,
  ]);
}

function pick(instances: readonly StaticBvhInstance[]) {
  return pickBvhSceneAtCursor({ cursor, viewport, inverseViewProjection, instances });
}

function close(actual: number, expected: number, tolerance = 1e-6): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${expected}, got ${actual}`);
}

test('returns nearest id and world hit among instances sharing one BVH regardless of order', () => {
  const near: StaticBvhInstance = { id: 'near-instance', bvh: bvhZ0, worldMatrix: transform(2, 0.5, 1, 0, 0, 2) };
  const far: StaticBvhInstance = { id: 'far-instance', bvh: bvhZ0, worldMatrix: transform(0.5, 3, 1, 0, 0, 5) };
  for (const instances of [[far, near], [near, far]]) {
    const hit = pick(instances);
    assert.ok(hit);
    assert.equal(hit.instanceId, 'near-instance');
    close(hit.distance, 2);
    assert.deepEqual(hit.point, [0, 0, 2]);
    assert.equal(hit.triangleIndex, 0);
  }
});

test('compares world distances for different z scales and chooses the closest hit', () => {
  const farther: StaticBvhInstance = { id: 'scaled-far', bvh: bvhZ1, worldMatrix: transform(1, 1, 3, 0, 0, 1) };
  const closer: StaticBvhInstance = { id: 'scaled-near', bvh: bvhZ1, worldMatrix: transform(2, 0.5, 0.5, 0, 0, 1) };
  const hit = pick([farther, closer]);
  assert.ok(hit);
  assert.equal(hit.instanceId, 'scaled-near');
  close(hit.distance, 1.5);
  close(hit.point[2], 1.5);
});

test('uses world-space ccw/cw front-face policy through mirrored instances', () => {
  const ordinary = transform(1, 1, 1, 0, 0, 2);
  const mirrored = transform(-1, 1, 1, 0, 0, 2);

  assert.ok(pick([{ id: 'two-sided-default', bvh: bvhZ0, worldMatrix: ordinary }]));

  assert.equal(pick([{
    id: 'ordinary-ccw-back',
    bvh: bvhZ0,
    worldMatrix: ordinary,
    backfaceCulling: true,
    frontFace: 'ccw',
  }]), undefined);
  assert.ok(pick([{
    id: 'ordinary-cw-front',
    bvh: bvhZ0,
    worldMatrix: ordinary,
    backfaceCulling: true,
    frontFace: 'cw',
  }]));

  assert.ok(pick([{
    id: 'mirrored-ccw-front',
    bvh: bvhZ0,
    worldMatrix: mirrored,
    backfaceCulling: true,
    frontFace: 'ccw',
  }]));
  assert.equal(pick([{
    id: 'mirrored-cw-back',
    bvh: bvhZ0,
    worldMatrix: mirrored,
    backfaceCulling: true,
    frontFace: 'cw',
  }]), undefined);
});

test('resolves equal world-distance ties by lexicographically smaller stable id', () => {
  const sameTransform = transform(1, 1, 1, 0, 0, 2);
  const hit = pick([
    { id: 'zeta', bvh: bvhZ0, worldMatrix: sameTransform },
    { id: 'alpha', bvh: bvhZ0, worldMatrix: sameTransform },
  ]);
  assert.ok(hit);
  assert.equal(hit.instanceId, 'alpha');
  close(hit.distance, 2);
});

test('returns undefined for empty and missed scenes', () => {
  assert.equal(pick([]), undefined);
  assert.equal(pick([
    { id: 'offset', bvh: bvhZ0, worldMatrix: transform(1, 1, 1, 20, 0, 2) },
    { id: 'behind', bvh: bvhZ0, worldMatrix: transform(1, 1, 1, 0, 0, -2) },
  ]), undefined);
});

test('rejects duplicate/empty ids and wraps invalid transform or BVH errors', () => {
  const a = { id: 'same', bvh: bvhZ0, worldMatrix: transform(1, 1, 1, 0, 0, 2) };
  const b = { id: 'same', bvh: bvhZ0, worldMatrix: transform(1, 1, 1, 0, 0, 3) };
  assert.throws(() => pick([a, b]), /duplicate instance id/);
  assert.throws(() => pick([{ ...a, id: ' ' }]), /non-empty string id/);
  assert.throws(() => pick([{ ...a, frontFace: 'bad' as unknown as 'ccw' }]), /frontFace/);
  assert.throws(() => pick([{ ...a, worldMatrix: transform(0, 1, 1, 0, 0, 2) }]), /singular/);
  assert.throws(() => pick([{
    id: 'forged',
    bvh: { triangleCount: 1, leafTriangleLimit: 8 } as unknown as typeof bvhZ0,
    worldMatrix: transform(1, 1, 1, 0, 0, 2),
  }]), /not created by buildIndexedMeshBvh/);
});

test('validates cursor ray even when no instances are present', () => {
  assert.throws(() => pickBvhSceneAtCursor({
    cursor: [500, 60],
    viewport,
    inverseViewProjection,
    instances: [],
  }), MeshBvhScenePickingError);
});
