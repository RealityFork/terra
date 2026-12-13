import assert from 'node:assert/strict';
import test from 'node:test';
import { createFrameCapture } from '../src/terra/performance.ts';

test('pairs each start interval with synchronous work from the same frame', () => {
  let clock = 0;
  let calls = 0;
  let reads = 0;
  const capture = createFrameCapture({ frames: 2, now: () => { reads++; return clock; } });
  const frame = capture.wrap(() => { clock += ++calls; });
  assert.equal(capture.report().fps, null);
  for (const t of [0, 10, 40, 70]) frame(t);
  assert.deepEqual(capture.report(), {
    version: 1, frames: 2, targetFrames: 2, fps: 50,
    frameIntervalMs: { mean: 20, p50: 10, p95: 30, max: 30 },
    cpuWorkMs: { mean: 1.5, p50: 1, p95: 2, max: 2 },
  });
  assert.equal(reads, 4);
  assert.equal(calls, 4);
  assert.equal(capture.complete, true);
});

test('driver forwards scheduling and cancellation and drops interrupted intervals', () => {
  const capture = createFrameCapture({ frames: 1, now: () => 0 });
  let pending: ((time: number) => void) | undefined;
  const driver = capture.driver({
    request(callback) { pending = callback; return 17; },
    cancel(id) { assert.equal(id, 17); pending = undefined; },
  });
  driver.cancel(driver.request(() => assert.fail()));
  assert.equal(pending, undefined);
  const tick = (t: number) => { driver.request(() => {}); pending!(t); };
  tick(5);
  capture.interrupt();
  tick(1000);
  tick(1016);
  assert.equal(capture.report().frameIntervalMs?.mean, 16);
});

test('a pause requested inside the wrapped callback excludes the entire gap', () => {
  let clock = 0;
  const capture = createFrameCapture({ frames: 2, now: () => clock });
  const frame = capture.wrap(time => {
    if (time === 20) {
      capture.interrupt();
      clock += 300;
    } else {
      clock += 2;
    }
  });
  frame(0);
  frame(20);
  frame(2020);
  assert.equal(capture.report().frames, 1);
  frame(2040);
  assert.equal(capture.report().fps, 50);
  assert.equal(capture.report().frameIntervalMs?.max, 20);
  assert.equal(capture.report().cpuWorkMs?.max, 2);
});

test('a thrown draw cannot pair its work with a later interval', () => {
  const capture = createFrameCapture({ frames: 1, now: () => 1 });
  const frame = capture.wrap(time => { if (!time) throw new Error('failed draw'); });
  assert.throws(() => frame(0), /failed draw/);
  frame(3000);
  assert.equal(capture.report().frames, 0);
  frame(3016);
  assert.equal(capture.report().frameIntervalMs?.mean, 16);
});
