import assert from 'node:assert/strict';
import test from 'node:test';
import { ViewerBvhPicker, type ViewerBvhPickObject } from '../src/terra/viewer/picking/viewer-bvh-picker.ts';
import { pickStaticScene } from '../src/terra/interaction/scene-ray-picking.ts';

const positions = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
const indices = new Uint32Array([0, 1, 2]);
const viewport = { x: 40, y: 20, width: 100, height: 80 };
const cursor = [90, 60];
const inverseViewProjection = new Float32Array([
  1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
]);

function matrix(sx: number, sy: number, sz: number, tx: number, ty: number, tz: number): Float32Array {
  return new Float32Array([sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, tx, ty, tz, 1]);
}

function object(
  id: string,
  key: object,
  worldMatrix: ArrayLike<number>,
  doubleSided = false,
  frontFace: 'ccw' | 'cw' = 'ccw',
): ViewerBvhPickObject {
  return { id, geometryKey: key, positions, indices, worldMatrix, doubleSided, frontFace };
}

function pick(picker: ViewerBvhPicker, objects: readonly ViewerBvhPickObject[]) {
  return picker.pick({ cursor, viewport, inverseViewProjection, objects });
}

test('BVH matches brute-force nearest result for shared geometry instances and reuses one build', () => {
  const key = {};
  const objects = [
    object('instance-near', key, matrix(1, 1, 1, 0, 0, 2), true),
    object('instance-far', key, matrix(1, 1, 1, 0, 0, 4), true),
  ];
  const picker = new ViewerBvhPicker();
  const result = pick(picker, objects);
  const brute = pickStaticScene({ cursor, viewport, inverseViewProjection, objects });
  assert.equal(result.mode, 'bvh');
  assert.deepEqual(result.hit, brute);
  assert.equal(result.hit?.objectId, 'instance-near');
  assert.equal(picker.buildCount, 1);

  pick(picker, objects);
  assert.equal(picker.buildCount, 1, 'the shared primitive cache must avoid a second build');
  picker.clear();
  assert.equal(picker.buildCount, 0);
  assert.equal(pick(picker, objects).mode, 'bvh');
  assert.equal(picker.buildCount, 1, 'scene replacement must allow a fresh lazy build');
});

test('current TRS world matrices are used for each query and mirrored culling matches brute force', () => {
  const key = {};
  const picker = new ViewerBvhPicker();
  const before = [object('animated', key, matrix(1, 1, 1, 0, 0, 1), true)];
  const after = [object('animated', key, matrix(1, 1, 1, 0, 0, 3), true)];
  const first = pick(picker, before);
  const second = pick(picker, after);
  assert.equal(first.hit?.objectId, 'animated');
  assert.equal(second.hit?.objectId, 'animated');
  assert.ok((second.hit?.distance ?? 0) > (first.hit?.distance ?? 0));
  assert.equal(picker.buildCount, 1);

  const mirrored = [object('mirrored', key, matrix(-1, 1, 1, 0, 0, 2), false, 'cw')];
  const bvhResult = pick(picker, mirrored);
  const brute = pickStaticScene({ cursor, viewport, inverseViewProjection, objects: mirrored });
  assert.equal(bvhResult.mode, 'bvh');
  assert.deepEqual(bvhResult.hit, brute, 'negative scale/front-face culling must match brute force');
});

test('oversized geometry is cached as fallback and preserves brute-force hit semantics', () => {
  const key = {};
  const objects = [object('fallback', key, matrix(1, 1, 1, 0, 0, 2), true)];
  const picker = new ViewerBvhPicker({ maxVertices: 2, maxTriangles: 1 });
  const first = pick(picker, objects);
  const brute = pickStaticScene({ cursor, viewport, inverseViewProjection, objects });
  assert.equal(first.mode, 'brute-force');
  assert.match(first.fallbackReason ?? '', /BVH cap/);
  assert.deepEqual(first.hit, brute);
  assert.equal(picker.buildCount, 0);
  const second = pick(picker, objects);
  assert.equal(second.mode, 'brute-force');
  assert.equal(picker.buildCount, 0, 'failed/capped primitive must not retry every click');
});

test('geometry edits require explicit per-key BVH invalidation', () => {
  const key = {};
  const mutablePositions = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
  const mutableObject: ViewerBvhPickObject = {
    id: 'mutable',
    geometryKey: key,
    positions: mutablePositions,
    indices: new Uint32Array([0, 1, 2]),
    worldMatrix: matrix(1, 1, 1, 0, 0, 0),
    doubleSided: true,
    frontFace: 'ccw',
  };
  const picker = new ViewerBvhPicker();

  const initial = pick(picker, [mutableObject]);
  assert.deepEqual(initial.hit?.point, [0, 0, 0]);
  assert.equal(picker.buildCount, 1);

  mutablePositions[2] = 3;
  mutablePositions[5] = 3;
  mutablePositions[8] = 3;
  assert.deepEqual(pick(picker, [mutableObject]).hit?.point, [0, 0, 0],
    'in-place changes are not watched automatically');

  picker.invalidateGeometry(key);
  const updated = pick(picker, [mutableObject]);
  const brute = pickStaticScene({ cursor, viewport, inverseViewProjection, objects: [mutableObject] });
  assert.deepEqual(updated.hit, brute);
  assert.deepEqual(updated.hit?.point, [0, 0, 3]);
  assert.equal(picker.buildCount, 2);
});

test('malformed geometry is rejected by the correctness-preserving brute-force fallback', () => {
  const key = {};
  const invalid = {
    ...object('invalid', key, matrix(1, 1, 1, 0, 0, 2), true),
    positions: new Float32Array([0, 0]),
  };
  const picker = new ViewerBvhPicker();
  assert.throws(
    () => picker.pick({ cursor, viewport, inverseViewProjection, objects: [invalid] }),
    /positions length must be divisible by three/,
  );
});
