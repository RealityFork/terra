import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerMorphBoundsController } from '../src/terra/viewer/animation/viewer-morph-bounds-controller.ts';
import { createViewerMorphBoundsUpdater, type ViewerMorphBoundsUpdater } from '../src/terra/viewer/animation/viewer-morph-bounds.ts';

function translation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function makeUpdater(baseX: number) {
  return createViewerMorphBoundsUpdater({
    positions: new Float32Array([baseX, 0, 0, baseX + 1, 1, 0, baseX, 0, 1]),
    targets: [
      new Float32Array([2, 0, 0, -1, 0, 0, 0, 1, 0]),
      new Float32Array([-3, 1, 0, 4, -2, 0, 1, 0, -1]),
    ],
  });
}

test('controller aggregates current world boxes for multiple instances and signed weights', () => {
  const left = makeUpdater(0);
  const right = makeUpdater(0);
  const controller = createViewerMorphBoundsController([
    { id: 'left', updater: left },
    { id: 'right', updater: right },
  ]);
  const result = controller.update([
    { weights: new Float32Array([0.5, -1]), meshWorldMatrix: translation(-4, 0, 0) },
    { weights: new Float32Array([-0.25, 0.75]), meshWorldMatrix: translation(5, 2, 0) },
  ]);
  assert.equal(result.failOpen, false);
  assert.equal(result.reason, undefined);
  assert.deepEqual(result.instances.map((record) => record.unbounded), [false, false]);
  assert.ok(result.bounds.min[0]! < -3.99);
  assert.ok(result.bounds.max[0]! > 5.99);
  assert.ok(result.instances[0]!.bounds.max[1]! > 1);
  assert.ok(result.instances[1]!.bounds.min[1]! < 2);
  assert.ok(result.instances[1]!.bounds.max[1]! > 2.5);

  const stableResult = result;
  const stableBounds = result.bounds;
  const stableMin = result.bounds.min;
  const moved = controller.update([
    { weights: new Float32Array([-1, 0.25]), meshWorldMatrix: translation(-8, 1, 0) },
    { weights: new Float32Array([0, -0.5]), meshWorldMatrix: translation(10, -3, 2) },
  ]);
  assert.equal(moved, stableResult);
  assert.equal(moved.bounds, stableBounds);
  assert.equal(moved.bounds.min, stableMin);
  assert.equal(moved.failOpen, false);
  assert.ok(moved.bounds.min[0]! < -7.99);
  assert.ok(moved.bounds.max[0]! > 9.99);
});

test('instances sharing one updater keep independent current bounds and aggregate correctly', () => {
  const shared = makeUpdater(0);
  const controller = createViewerMorphBoundsController([
    { id: 'near', updater: shared },
    { id: 'far', updater: shared },
  ]);
  const result = controller.update([
    { weights: new Float32Array([0.5, -0.25]), meshWorldMatrix: translation(-20, 0, 0) },
    { weights: new Float32Array([-1, 0.75]), meshWorldMatrix: translation(40, 0, 0) },
  ]);
  assert.equal(result.failOpen, false);
  assert.notEqual(result.instances[0]!.bounds, result.instances[1]!.bounds);
  assert.notEqual(result.instances[0]!.bounds.min, result.instances[1]!.bounds.min);
  assert.ok(result.instances[0]!.bounds.min[0]! < -19);
  assert.ok(result.instances[0]!.bounds.max[0]! < -17);
  assert.ok(result.instances[1]!.bounds.min[0]! > 35.5);
  assert.ok(result.instances[1]!.bounds.max[0]! > 41);
  assert.ok(result.bounds.min[0]! <= result.instances[0]!.bounds.min[0]!);
  assert.ok(result.bounds.max[0]! >= result.instances[1]!.bounds.max[0]!);

  const firstMin = result.instances[0]!.bounds.min[0];
  const secondMin = result.instances[1]!.bounds.min[0];
  shared.update(new Float32Array([0, 0]), translation(1000, 0, 0));
  assert.equal(result.instances[0]!.bounds.min[0], firstMin);
  assert.equal(result.instances[1]!.bounds.min[0], secondMin);
});

test('missing current-frame input does not reuse stale bounds and next valid frame recovers', () => {
  const controller = createViewerMorphBoundsController([
    { id: 'a', updater: makeUpdater(0) },
    { id: 'b', updater: makeUpdater(2) },
  ]);
  const frame = [
    { weights: new Float32Array([0, 0]), meshWorldMatrix: translation(1, 0, 0) },
    { weights: new Float32Array([0, 0]), meshWorldMatrix: translation(3, 0, 0) },
  ] as const;
  assert.equal(controller.update(frame).failOpen, false);

  const missing = controller.update([
    { weights: new Float32Array([0, 0]), meshWorldMatrix: translation(1, 0, 0) },
    { weights: new Float32Array([0, 0]), meshWorldMatrix: undefined as unknown as ArrayLike<number> },
  ]);
  assert.equal(missing.failOpen, true);
  assert.match(missing.reason ?? '', /Missing current-frame morph data for instance b/);
  assert.equal(missing.instances[0]!.unbounded, false);
  assert.equal(missing.instances[1]!.unbounded, true);
  assert.equal(missing.instances[1]!.bounds.min[0], -Infinity);
  assert.equal(missing.instances[1]!.bounds.max[0], Infinity);
  assert.equal(missing.bounds.min[1], -Infinity);
  assert.equal(missing.bounds.max[1], Infinity);

  const recovered = controller.update(frame);
  assert.equal(recovered.failOpen, false);
  assert.equal(recovered.reason, undefined);
  assert.deepEqual(recovered.instances.map((record) => record.unbounded), [false, false]);
  assert.ok(Number.isFinite(recovered.bounds.min[0]));
  assert.ok(Number.isFinite(recovered.bounds.max[0]));
});

test('updater errors and invalid returned boxes fail open, then recover', () => {
  const source = makeUpdater(0);
  let shouldThrow = true;
  const wrapped: ViewerMorphBoundsUpdater = {
    vertexCount: source.vertexCount,
    targetCount: source.targetCount,
    persistentCpuBytes: source.persistentCpuBytes,
    get bounds() { return source.bounds; },
    update(weights, world) {
      if (shouldThrow) throw new Error('simulated invalid morph weight');
      return source.update(weights, world);
    },
  };
  const controller = createViewerMorphBoundsController([{ id: 1, updater: wrapped }]);
  const inputs = [{ weights: new Float32Array([0.25, -0.75]), meshWorldMatrix: translation(0, 0, 0) }];
  const failed = controller.update(inputs);
  assert.equal(failed.failOpen, true);
  assert.match(failed.reason ?? '', /simulated invalid morph weight/);
  assert.equal(failed.instances[0]!.unbounded, true);

  shouldThrow = false;
  const good = controller.update(inputs);
  assert.equal(good.failOpen, false);
  assert.equal(good.instances[0]!.unbounded, false);

  const malformed: ViewerMorphBoundsUpdater = {
    ...source,
    update: () => ({
      local: source.bounds.local,
      world: { min: new Float64Array([1, 0, 0]), max: new Float64Array([0, 1, 1]) },
    }),
  };
  const invalidBoxController = createViewerMorphBoundsController([{ id: 'bad', updater: malformed }]);
  const invalid = invalidBoxController.update([{ weights: new Float32Array([0, 0]), meshWorldMatrix: translation(0, 0, 0) }]);
  assert.equal(invalid.failOpen, true);
  assert.match(invalid.reason ?? '', /inverted world AABB/);
});

test('controller snapshots the caller instance-to-updater mapping', () => {
  const entries = [{ id: 'original', updater: makeUpdater(0) }];
  const controller = createViewerMorphBoundsController(entries);
  entries[0] = { id: 'replacement', updater: makeUpdater(100) };

  const result = controller.update([{
    weights: new Float32Array([0, 0]),
    meshWorldMatrix: translation(0, 0, 0),
  }]);
  assert.equal(result.failOpen, false);
  assert.equal(result.instances[0]!.id, 'original');
  assert.ok(result.instances[0]!.bounds.min[0]! < 0.01);
  assert.ok(result.instances[0]!.bounds.max[0]! < 1.1);
});

test('controller rejects empty or ambiguous instance mappings', () => {
  assert.throws(() => createViewerMorphBoundsController([]), /at least one morph instance/);
  const updater = makeUpdater(0);
  assert.throws(() => createViewerMorphBoundsController([
    { id: 'same', updater },
    { id: 'same', updater },
  ]), /duplicate morph instance id/);
});
