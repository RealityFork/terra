import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerSkinningBoundsController } from '../src/terra/viewer/animation/viewer-skinning-bounds-controller.ts';
import { createViewerSkinningBoundsUpdater, type ViewerSkinningBoundsUpdater } from '../src/terra/viewer/animation/viewer-skinning-bounds.ts';

function translation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function makeUpdater(position: readonly [number, number, number]) {
  return createViewerSkinningBoundsUpdater({
    positions: new Float32Array(position),
    jointIndices0: new Uint32Array([0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0]),
    jointCount: 1,
  });
}

test('controller tracks per-instance movement and aggregates current world bounds without replacing storage', () => {
  const left = makeUpdater([0, 0, 0]);
  const right = makeUpdater([0, 0, 0]);
  const controller = createViewerSkinningBoundsController([
    { id: 'left', updater: left },
    { id: 'right', updater: right },
  ]);
  const leftPalette = translation(0, 0, 0);
  const rightPalette = translation(0, 0, 0);
  const leftWorld = translation(-2, 0, 0);
  const rightWorld = translation(2, 0, 0);
  const result = controller.update([
    { jointMatrices: leftPalette, meshWorldMatrix: leftWorld },
    { jointMatrices: rightPalette, meshWorldMatrix: rightWorld },
  ]);
  assert.equal(result.failOpen, false);
  assert.equal(result.reason, undefined);
  assert.deepEqual(result.instances.map((entry) => entry.unbounded), [false, false]);
  assert.ok(result.bounds.min[0]! < -1.99 && result.bounds.min[0]! > -2.01);
  assert.ok(result.bounds.max[0]! > 1.99 && result.bounds.max[0]! < 2.01);

  const aggregate = result.bounds;
  const min = result.bounds.min;
  const max = result.bounds.max;
  leftPalette.set(translation(0, 1.5, 0));
  rightWorld.set(translation(4, -1, 0));
  const next = controller.update([
    { jointMatrices: leftPalette, meshWorldMatrix: leftWorld },
    { jointMatrices: rightPalette, meshWorldMatrix: rightWorld },
  ]);
  assert.equal(next, result);
  assert.equal(next.bounds, aggregate);
  assert.equal(next.bounds.min, min);
  assert.equal(next.bounds.max, max);
  assert.equal(next.failOpen, false);
  assert.ok(next.instances[0]!.bounds.min[1]! > 1.49);
  assert.ok(next.instances[1]!.bounds.min[0]! > 3.99);
  assert.ok(next.bounds.max[0]! > 3.99);
});

test('instances sharing one updater retain independent boxes and aggregate both poses', () => {
  const shared = makeUpdater([0, 0, 0]);
  const controller = createViewerSkinningBoundsController([
    { id: 'near', updater: shared },
    { id: 'far', updater: shared },
  ]);
  const identity = translation(0, 0, 0);
  const result = controller.update([
    { jointMatrices: identity, meshWorldMatrix: translation(-5, 0, 0) },
    { jointMatrices: identity, meshWorldMatrix: translation(8, 0, 0) },
  ]);
  assert.equal(result.failOpen, false);
  assert.notEqual(result.instances[0]!.bounds, result.instances[1]!.bounds);
  assert.notEqual(result.instances[0]!.bounds.min, result.instances[1]!.bounds.min);
  const nearMin = result.instances[0]!.bounds.min[0]!;
  const nearMax = result.instances[0]!.bounds.max[0]!;
  const farMin = result.instances[1]!.bounds.min[0]!;
  const farMax = result.instances[1]!.bounds.max[0]!;
  assert.ok(nearMin < -4.99 && nearMax < -4.99);
  assert.ok(farMin > 7.99 && farMax > 7.99);
  assert.ok(result.bounds.min[0]! <= nearMin);
  assert.ok(result.bounds.max[0]! >= farMax);

  shared.update(identity, translation(1000, 0, 0));
  assert.equal(result.instances[0]!.bounds.min[0], nearMin);
  assert.equal(result.instances[0]!.bounds.max[0], nearMax);
  assert.equal(result.instances[1]!.bounds.min[0], farMin);
  assert.equal(result.instances[1]!.bounds.max[0], farMax);
});

test('a failed updater becomes unbounded and forces scene fail-open, then recovers', () => {
  const healthy = makeUpdater([0, 0, 0]);
  const backing = makeUpdater([1, 0, 0]);
  let shouldThrow = false;
  const failing: ViewerSkinningBoundsUpdater = {
    vertexCount: backing.vertexCount,
    jointCount: backing.jointCount,
    persistentCpuBytes: backing.persistentCpuBytes,
    get bounds() { return backing.bounds; },
    update(matrices, world) {
      if (shouldThrow) throw new Error('simulated invalid palette');
      return backing.update(matrices, world);
    },
  };
  const controller = createViewerSkinningBoundsController([
    { id: 1, updater: healthy },
    { id: 2, updater: failing },
  ]);
  const frame = [
    { jointMatrices: translation(0, 0, 0), meshWorldMatrix: translation(0, 0, 0) },
    { jointMatrices: translation(0, 0, 0), meshWorldMatrix: translation(2, 0, 0) },
  ] as const;

  const good = controller.update(frame);
  assert.equal(good.failOpen, false);
  assert.equal(good.instances[1]!.unbounded, false);

  shouldThrow = true;
  const failed = controller.update(frame);
  assert.equal(failed.failOpen, true);
  assert.match(failed.reason ?? '', /simulated invalid palette/);
  assert.equal(failed.instances[0]!.unbounded, false, 'valid instance retains its own valid box');
  assert.equal(failed.instances[1]!.unbounded, true);
  assert.equal(failed.instances[1]!.bounds.min[0], -Infinity);
  assert.equal(failed.instances[1]!.bounds.max[0], Infinity);
  assert.equal(failed.bounds.min[0], -Infinity);
  assert.equal(failed.bounds.max[0], Infinity);

  shouldThrow = false;
  const recovered = controller.update(frame);
  assert.equal(recovered.failOpen, false);
  assert.equal(recovered.reason, undefined);
  assert.deepEqual(recovered.instances.map((entry) => entry.unbounded), [false, false]);
  assert.ok(Number.isFinite(recovered.bounds.min[0]));
  assert.ok(Number.isFinite(recovered.bounds.max[0]));
});

test('a NaN pose fails open only its instance and later independent poses recover', () => {
  const controller = createViewerSkinningBoundsController([
    { id: 'good', updater: makeUpdater([0, 0, 0]) },
    { id: 'nan', updater: makeUpdater([1, 0, 0]) },
  ]);
  const goodPalette = translation(3, 0, 0);
  const badPalette = translation(0, 0, 0);
  const goodWorld = translation(-2, 0, 0);
  const badWorld = translation(5, 0, 0);

  const initial = controller.update([
    { jointMatrices: goodPalette, meshWorldMatrix: goodWorld },
    { jointMatrices: badPalette, meshWorldMatrix: badWorld },
  ]);
  assert.equal(initial.failOpen, false);

  badPalette[12] = Number.NaN;
  const failed = controller.update([
    { jointMatrices: goodPalette, meshWorldMatrix: goodWorld },
    { jointMatrices: badPalette, meshWorldMatrix: badWorld },
  ]);
  assert.equal(failed.failOpen, true);
  assert.equal(failed.instances[0]!.unbounded, false);
  assert.ok(Number.isFinite(failed.instances[0]!.bounds.min[0]));
  assert.equal(failed.instances[1]!.unbounded, true);
  assert.match(failed.instances[1]!.error ?? '', /non-finite Float32/);
  assert.equal(failed.instances[1]!.bounds.min[0], -Infinity);
  assert.equal(failed.instances[1]!.bounds.max[0], Infinity);
  assert.equal(failed.bounds.min[0], -Infinity);
  assert.equal(failed.bounds.max[0], Infinity);

  badPalette.set(translation(0, 4, 0));
  goodPalette.set(translation(-1, 2, 0));
  const recovered = controller.update([
    { jointMatrices: goodPalette, meshWorldMatrix: goodWorld },
    { jointMatrices: badPalette, meshWorldMatrix: badWorld },
  ]);
  assert.equal(recovered.failOpen, false);
  assert.deepEqual(recovered.instances.map((instance) => instance.unbounded), [false, false]);
  assert.ok(recovered.instances[0]!.bounds.min[1]! > 1.99);
  assert.ok(recovered.instances[1]!.bounds.min[1]! > 3.99);
});

test('missing frame inputs fail open rather than reusing stale bounds', () => {
  const controller = createViewerSkinningBoundsController([
    { id: 'mesh-a', updater: makeUpdater([0, 0, 0]) },
    { id: 'mesh-b', updater: makeUpdater([1, 0, 0]) },
  ]);
  controller.update([
    { jointMatrices: translation(0, 0, 0), meshWorldMatrix: translation(0, 0, 0) },
    { jointMatrices: translation(0, 0, 0), meshWorldMatrix: translation(0, 0, 0) },
  ]);
  const failed = controller.update([]);
  assert.equal(failed.failOpen, true);
  assert.match(failed.reason ?? '', /Expected 2 skinning bound inputs/);
  assert.deepEqual(failed.instances.map((entry) => entry.unbounded), [true, true]);
  assert.equal(failed.bounds.min[1], -Infinity);
  assert.equal(failed.bounds.max[1], Infinity);
});

test('controller snapshots the caller instance-to-updater mapping', () => {
  const entries = [{ id: 'original', updater: makeUpdater([0, 0, 0]) }];
  const controller = createViewerSkinningBoundsController(entries);
  entries[0] = { id: 'replacement', updater: makeUpdater([100, 0, 0]) };

  const result = controller.update([{
    jointMatrices: translation(0, 0, 0),
    meshWorldMatrix: translation(0, 0, 0),
  }]);
  assert.equal(result.failOpen, false);
  assert.equal(result.instances[0]!.id, 'original');
  assert.ok(Math.abs(result.instances[0]!.bounds.min[0]!) < 1e-4);
  assert.ok(Math.abs(result.instances[0]!.bounds.max[0]!) < 1e-4);
});

test('controller rejects empty or ambiguous scene instance mappings', () => {
  assert.throws(() => createViewerSkinningBoundsController([]), /at least one skinned instance/);
  const updater = makeUpdater([0, 0, 0]);
  assert.throws(() => createViewerSkinningBoundsController([
    { id: 'same', updater },
    { id: 'same', updater },
  ]), /duplicate skinned instance id/);
});
