import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerMorphBoundsRefreshController } from '../src/terra/viewer/animation/viewer-morph-bounds-refresh.ts';
import type { ViewerMorphAabb } from '../src/terra/viewer/animation/viewer-morph-bounds.ts';
import type { ViewerMorphAutoFitFrameState } from '../src/terra/viewer/animation/viewer-morph-auto-fit.ts';

function box(x: number): ViewerMorphAabb {
  return {
    min: new Float64Array([x, 0, 0]),
    max: new Float64Array([x + 1, 1, 1]),
  };
}

test('refresh samples immediately then respects the configured frequency', () => {
  let calls = 0;
  let frame: ViewerMorphAutoFitFrameState = {
    bounds: box(0),
    failOpen: false,
    reason: undefined,
  };
  const controller = createViewerMorphBoundsRefreshController({
    updateCurrentFrame(elapsedSeconds = 0) {
      calls += 1;
      frame = { bounds: box(elapsedSeconds), failOpen: false, reason: undefined };
      return frame;
    },
  }, { maxUpdatesPerSecond: 10 });

  const first = controller.refresh(0);
  assert.equal(first.current, true);
  assert.equal(first.failOpen, false);
  assert.equal(first.updateCount, 1);
  assert.equal(calls, 1);
  assert.equal(first.bounds.min[0], 0);

  const skipped = controller.refresh(0.04);
  assert.equal(skipped, first);
  assert.equal(skipped.current, false);
  assert.equal(skipped.failOpen, true);
  assert.match(skipped.reason ?? '', /stale/);
  assert.equal(skipped.bounds.min[0], 0);
  assert.equal(calls, 1);

  const next = controller.refresh(0.1);
  assert.equal(next.current, true);
  assert.equal(next.failOpen, false);
  assert.equal(next.updateCount, 2);
  assert.equal(next.sampledElapsedSeconds, 0.1);
  assert.equal(next.bounds.min[0], 0.1);
  assert.equal(calls, 2);
});

test('time seek or reset refreshes immediately despite the interval', () => {
  const sampled: number[] = [];
  const controller = createViewerMorphBoundsRefreshController({
    updateCurrentFrame(elapsedSeconds = 0) {
      sampled.push(elapsedSeconds);
      return { bounds: box(elapsedSeconds), failOpen: false, reason: undefined };
    },
  }, { maxUpdatesPerSecond: 5 });

  controller.refresh(4);
  controller.refresh(4.05);
  assert.equal(controller.updateCount, 1);
  const sought = controller.refresh(0);
  assert.equal(sought.current, true);
  assert.equal(sought.sampledElapsedSeconds, 0);
  assert.equal(sought.updateCount, 2);
  assert.deepEqual(sampled, [4, 0]);
});

test('invalid time and failed source update never expose a stale box as current', () => {
  let throwNext = false;
  const controller = createViewerMorphBoundsRefreshController({
    updateCurrentFrame(elapsedSeconds = 0) {
      if (throwNext) throw new Error('sample failed');
      return { bounds: box(elapsedSeconds), failOpen: false, reason: undefined };
    },
  });

  controller.refresh(1);
  const invalid = controller.refresh(Number.NaN);
  assert.equal(invalid.current, false);
  assert.equal(invalid.failOpen, true);
  assert.match(invalid.reason ?? '', /finite Float32/);
  assert.equal(invalid.sampledElapsedSeconds, 1);
  assert.equal(invalid.updateCount, 1);

  throwNext = true;
  const failed = controller.refresh(1.1);
  assert.equal(failed.current, false);
  assert.equal(failed.failOpen, true);
  assert.match(failed.reason ?? '', /sample failed/);
  assert.equal(failed.sampledElapsedSeconds, 1.1);
  assert.equal(failed.bounds.min[0], -Infinity);
});

test('source fail-open status propagates and frequency is bounded', () => {
  const controller = createViewerMorphBoundsRefreshController({
    updateCurrentFrame() {
      return { bounds: box(5), failOpen: true, reason: 'invalid weights' };
    },
  }, { maxUpdatesPerSecond: 60 });

  const result = controller.refresh(0);
  assert.equal(result.current, false);
  assert.equal(result.failOpen, true);
  assert.equal(result.reason, 'invalid weights');
  assert.throws(() => createViewerMorphBoundsRefreshController({
    updateCurrentFrame() {
      return { bounds: box(0), failOpen: false, reason: undefined };
    },
  }, { maxUpdatesPerSecond: 60.01 }), /\(0, 60\]/);
});
