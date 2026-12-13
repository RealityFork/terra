import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerSkinningBoundsController } from '../src/terra/viewer/animation/viewer-skinning-bounds-controller.ts';
import { createViewerSkinningBoundsUpdater } from '../src/terra/viewer/animation/viewer-skinning-bounds.ts';
import { createViewerSkinningAutoFitController } from '../src/terra/viewer/animation/viewer-skinning-auto-fit.ts';
import type { ViewerSkinningAabb } from '../src/terra/viewer/animation/viewer-skinning-bounds.ts';

function translation(x: number, y = 0, z = 0): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function aabb(min: readonly [number, number, number], max: readonly [number, number, number]): ViewerSkinningAabb {
  return { min: new Float64Array(min), max: new Float64Array(max) };
}

function makeController() {
  const updater = createViewerSkinningBoundsUpdater({
    positions: new Float32Array([-1, 0, 0, 1, 0, 0]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 1,
  });
  return createViewerSkinningBoundsController([{ id: 'skinned', updater }]);
}

test('skinning pose updates do not change camera fit until an explicit request', () => {
  const autoFit = createViewerSkinningAutoFitController(
    makeController(),
    aabb([-1, -1, -1], [1, 1, 1]),
  );
  const initial = autoFit.fit;
  const initialCenter = [...initial.center];
  const frame = autoFit.update([{
    jointMatrices: translation(2),
    meshWorldMatrix: translation(10),
  }]);
  assert.equal(frame.failOpen, false);
  assert.equal(autoFit.fit, initial);
  assert.deepEqual([...autoFit.fit.center], initialCenter);
  assert.equal(autoFit.fit.revision, 0);

  const fitted = autoFit.requestFit();
  assert.equal(fitted.applied, true);
  assert.equal(fitted.fit.revision, 1);
  assert.ok(fitted.fit.center[0]! > 10);

  const fitBeforeAnimation = autoFit.fit;
  const fitCenterBeforeAnimation = [...fitBeforeAnimation.center];
  autoFit.update([{
    jointMatrices: translation(-20),
    meshWorldMatrix: translation(100),
  }]);
  assert.equal(autoFit.fit, fitBeforeAnimation);
  assert.deepEqual([...autoFit.fit.center], fitCenterBeforeAnimation,
    'per-frame pose changes do not automatically drag the camera');
});

test('invalid pose fail-opens and retains the last fit, then an explicit request recovers', () => {
  const autoFit = createViewerSkinningAutoFitController(
    makeController(),
    aabb([-2, -2, -2], [2, 2, 2]),
  );
  autoFit.update([{ jointMatrices: translation(0), meshWorldMatrix: translation(5) }]);
  assert.equal(autoFit.requestFit().applied, true);
  const oldFit = autoFit.fit;
  const oldCenter = [...oldFit.center];
  const oldBoundsMin = [...oldFit.bounds.min];

  const failedFrame = autoFit.update([{
    jointMatrices: new Float32Array(15),
    meshWorldMatrix: translation(100),
  }]);
  assert.equal(failedFrame.failOpen, true);
  const rejected = autoFit.requestFit();
  assert.equal(rejected.applied, false);
  assert.equal(rejected.fit, oldFit);
  assert.match(rejected.reason ?? '', /Could not update skinned instance/);
  assert.deepEqual([...autoFit.fit.center], oldCenter);
  assert.deepEqual([...autoFit.fit.bounds.min], oldBoundsMin);

  autoFit.update([{ jointMatrices: translation(3), meshWorldMatrix: translation(-40) }]);
  const recovered = autoFit.requestFit();
  assert.equal(recovered.applied, true);
  assert.equal(recovered.fit.revision, oldFit.revision + 1);
  assert.ok(recovered.fit.center[0]! < -35);
});

test('skin fit rounds camera center and radius conservatively in Float32', () => {
  const autoFit = createViewerSkinningAutoFitController(
    makeController(),
    aabb([16_777_216, 0, 0], [16_777_218, 0, 0]),
  );
  assert.equal(autoFit.fit.center[0], Math.fround(16_777_217));
  const maxDistance = Math.max(
    Math.abs(16_777_216 - autoFit.fit.center[0]!),
    Math.abs(16_777_218 - autoFit.fit.center[0]!),
  );
  assert.ok(autoFit.fit.radius >= maxDistance * 1.05);
  assert.equal(Math.fround(autoFit.fit.radius), autoFit.fit.radius);
});

test('bad or out-of-range fits fail open without replacing the previous fit', () => {
  assert.throws(
    () => createViewerSkinningAutoFitController(makeController(), aabb([1, 0, 0], [-1, 1, 1])),
    /finite, ordered/,
  );
  const huge = createViewerSkinningAutoFitController({
    update: () => ({
      bounds: aabb([-3e38, -3e38, -3e38], [3e38, 3e38, 3e38]),
      failOpen: false,
      reason: undefined,
      instances: [],
    }),
  }, aabb([0, 0, 0], [1, 1, 1]));
  huge.update([]);
  const result = huge.requestFit();
  assert.equal(result.applied, false);
  assert.equal(result.fit.revision, 0);
  assert.match(result.reason ?? '', /Float32 camera range/);
});

test('unexpected skin controller failure keeps the fallback camera fit', () => {
  const autoFit = createViewerSkinningAutoFitController({
    update: () => { throw new Error('synthetic skin update failure'); },
  }, aabb([-1, -1, -1], [1, 1, 1]));
  const oldFit = autoFit.fit;
  const frame = autoFit.update([]);
  assert.equal(frame.failOpen, true);
  assert.match(frame.reason ?? '', /synthetic skin update failure/);
  assert.equal(autoFit.requestFit().applied, false);
  assert.equal(autoFit.fit, oldFit);
});
