import assert from 'node:assert/strict';
import test from 'node:test';
import { planViewerHiZFrameSlotBudget, ViewerHiZFrameSlotPool } from '../src/terra/viewer/geometry/viewer-hiz-frame-slots.ts';

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

test('frame slots are distinct, bounded, and queue loss poisons the slot generation', async () => {
  const cleaned: number[] = [];
  const pool = new ViewerHiZFrameSlotPool(2, (index) => cleaned.push(index));
  const first = pool.acquire()!;
  const second = pool.acquire()!;
  assert.ok(first);
  assert.ok(second);
  assert.notEqual(first.slotIndex, second.slotIndex);
  assert.equal(pool.acquire(), undefined);
  assert.equal(pool.inUseCount, 2);

  const firstFence = deferred<void>();
  const secondFence = deferred<void>();
  const firstReleased = first.releaseAfter(firstFence.promise);
  const secondReleased = second.releaseAfter(secondFence.promise);
  assert.equal(pool.acquire(), undefined);
  secondFence.resolve();
  await secondReleased;
  const reused = pool.acquire()!;
  assert.equal(reused.slotIndex, second.slotIndex);
  assert.equal(pool.inUseCount, 2);

  firstFence.reject(new Error('device lost'));
  await assert.rejects(firstReleased, /device lost/);
  assert.equal(pool.acquire(), undefined);
  assert.deepEqual(cleaned.sort(), [0, 1]);
});

test('dispose cleans free and encoded slots immediately, then in-flight slots after fence rejection', async () => {
  const cleaned: number[] = [];
  const pool = new ViewerHiZFrameSlotPool(3, (index) => cleaned.push(index));
  const inflight = pool.acquire()!;
  const encoded = pool.acquire()!;
  const fence = deferred<void>();
  const released = inflight.releaseAfter(fence.promise);
  pool.dispose();
  assert.deepEqual(cleaned.sort(), [1, 2]);
  assert.equal(pool.acquire(), undefined);
  fence.reject(new Error('device lost'));
  await assert.rejects(released, /device lost/);
  assert.deepEqual(cleaned.sort(), [0, 1, 2]);
  assert.throws(() => encoded.releaseAfter(Promise.resolve()), /stale or already submitted/);
});

test('slot budget accepts exact aggregate fit and rejects one byte short before allocation', () => {
  const exact = planViewerHiZFrameSlotBudget(3, 4, 2, 2 * (3 * 72 + 4 * 32 + 16));
  assert.equal(exact.slotBytes, 3 * 72 + 4 * 32 + 16);
  assert.equal(exact.totalBytes, 2 * exact.slotBytes);
  assert.throws(
    () => planViewerHiZFrameSlotBudget(3, 4, 2, exact.totalBytes - 1),
    /exceed maxTotalBytes/,
  );
  assert.throws(
    () => planViewerHiZFrameSlotBudget(Number.MAX_SAFE_INTEGER, 1, 2, Number.MAX_SAFE_INTEGER),
    /overflowed/,
  );
});
