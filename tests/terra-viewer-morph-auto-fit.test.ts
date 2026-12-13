import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerMorphBoundsController } from '../src/terra/viewer/animation/viewer-morph-bounds-controller.ts';
import { createViewerMorphBoundsUpdater } from '../src/terra/viewer/animation/viewer-morph-bounds.ts';
import { createViewerMorphAutoFitController } from '../src/terra/viewer/animation/viewer-morph-auto-fit.ts';
import type { ViewerMorphAabb } from '../src/terra/viewer/animation/viewer-morph-bounds.ts';

function translation(x: number, y = 0, z = 0): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function aabb(min: readonly [number, number, number], max: readonly [number, number, number]): ViewerMorphAabb {
  return { min: new Float64Array(min), max: new Float64Array(max) };
}

function makeController() {
  const updater = createViewerMorphBoundsUpdater({
    positions: new Float32Array([-1, -1, -1, 1, 1, 1]),
    targets: [new Float32Array([2, 0, 0, 2, 0, 0])],
  });
  return createViewerMorphBoundsController([{ id: 'morph', updater }]);
}

test('morph frame updates do not move the camera fit until an explicit request', () => {
  const autoFit = createViewerMorphAutoFitController(
    makeController(),
    aabb([-1, -1, -1], [1, 1, 1]),
  );
  const initial = autoFit.fit;
  const initialCenter = [...initial.center];
  const frame1 = autoFit.update([
    { weights: new Float32Array([1]), meshWorldMatrix: translation(10) },
  ]);
  assert.equal(frame1.failOpen, false);
  assert.equal(autoFit.fit, initial);
  assert.deepEqual([...autoFit.fit.center], initialCenter);
  assert.equal(autoFit.fit.revision, 0);

  const requested = autoFit.requestFit();
  assert.equal(requested.applied, true);
  assert.equal(requested.fit.revision, 1);
  assert.ok(requested.fit.center[0]! > 10);
  assert.ok(requested.fit.bounds.min[0]! > 10);

  const afterFirstFit = autoFit.fit;
  const afterFirstFitCenter = [...afterFirstFit.center];
  autoFit.update([
    { weights: new Float32Array([-0.5]), meshWorldMatrix: translation(100) },
  ]);
  assert.equal(autoFit.fit, afterFirstFit);
  assert.deepEqual([...autoFit.fit.center], afterFirstFitCenter,
    'animated frames update current bounds without causing repeated fit/jitter');
});

test('fail-open current bounds retain last fit and explicit request recovers after valid bounds return', () => {
  const autoFit = createViewerMorphAutoFitController(
    makeController(),
    aabb([-2, -2, -2], [2, 2, 2]),
  );
  autoFit.update([{ weights: new Float32Array([0]), meshWorldMatrix: translation(3) }]);
  assert.equal(autoFit.requestFit().applied, true);
  const lastFit = autoFit.fit;
  const savedBounds = {
    min: [...lastFit.bounds.min],
    max: [...lastFit.bounds.max],
    center: [...lastFit.center],
    radius: lastFit.radius,
    revision: lastFit.revision,
  };

  const failedFrame = autoFit.update([
    { weights: new Float32Array([Number.NaN]), meshWorldMatrix: translation(50) },
  ]);
  assert.equal(failedFrame.failOpen, true);
  const rejected = autoFit.requestFit();
  assert.equal(rejected.applied, false);
  assert.equal(rejected.fit, lastFit);
  assert.match(rejected.reason ?? '', /Could not update morph instance/);
  assert.deepEqual([...autoFit.fit.bounds.min], savedBounds.min);
  assert.deepEqual([...autoFit.fit.bounds.max], savedBounds.max);
  assert.deepEqual([...autoFit.fit.center], savedBounds.center);
  assert.equal(autoFit.fit.radius, savedBounds.radius);
  assert.equal(autoFit.fit.revision, savedBounds.revision);

  autoFit.update([{ weights: new Float32Array([0.5]), meshWorldMatrix: translation(-30) }]);
  const recovered = autoFit.requestFit();
  assert.equal(recovered.applied, true);
  assert.equal(recovered.fit.revision, savedBounds.revision + 1);
  assert.ok(recovered.fit.center[0]! <= -29);
});

test('malformed initial fit and camera-range overflow fail closed without replacing the fallback fit', () => {
  assert.throws(
    () => createViewerMorphAutoFitController(makeController(), aabb([1, 0, 0], [-1, 1, 1])),
    /finite, ordered/,
  );

  const autoFit = createViewerMorphAutoFitController(
    makeController(),
    aabb([-1, -1, -1], [1, 1, 1]),
  );
  const fallback = autoFit.fit;
  const hugeBoundsController = {
    update: () => ({
      bounds: aabb([-3e38, -3e38, -3e38], [3e38, 3e38, 3e38]),
      failOpen: false,
      reason: undefined,
      instances: [],
    }),
  };
  const hugeFit = createViewerMorphAutoFitController(
    hugeBoundsController,
    aabb([0, 0, 0], [1, 1, 1]),
  );
  hugeFit.update([]);
  const result = hugeFit.requestFit();
  assert.equal(result.applied, false);
  assert.equal(result.fit.revision, 0);
  assert.match(result.reason ?? '', /Float32 camera range/);
  assert.equal(fallback.revision, 0, 'an independent fallback fit remains a valid untouched snapshot');
});

test('fit sphere includes Float32 center rounding and rounds its radius outward', () => {
  const controller = createViewerMorphAutoFitController(
    makeController(),
    aabb([16_777_216, 0, 0], [16_777_218, 0, 0]),
  );
  assert.equal(controller.fit.center[0], Math.fround(16_777_217));
  const maxDistance = Math.max(
    Math.abs(16_777_216 - controller.fit.center[0]!),
    Math.abs(16_777_218 - controller.fit.center[0]!),
  );
  assert.ok(controller.fit.radius >= maxDistance * 1.05);
  assert.equal(Math.fround(controller.fit.radius), controller.fit.radius,
    'the returned radius is representable as Float32');
});

test('unexpected bounds-controller throw is exposed as fail-open and does not alter fit', () => {
  const autoFit = createViewerMorphAutoFitController({
    update: () => { throw new Error('synthetic updater failure'); },
  }, aabb([-1, -1, -1], [1, 1, 1]));
  const fit = autoFit.fit;
  const frame = autoFit.update([]);
  assert.equal(frame.failOpen, true);
  assert.match(frame.reason ?? '', /synthetic updater failure/);
  assert.equal(autoFit.requestFit().applied, false);
  assert.equal(autoFit.fit, fit);
});
