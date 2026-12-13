import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assertTerraDemoSetupActive,
  createTerraDemoLifecycle,
  startTerraDemoWithPagehide,
  disposeTerraDemoResources,
} from './support/terra/fixtures/gi-demo-lifecycle.ts';

test('early pagehide during deferred startup aborts before RAF and rolls back once', async () => {
  let releaseSetup!: () => void;
  const setupGate = new Promise<void>((resolve) => { releaseSetup = resolve; });
  let cleanupCalls = 0;
  let frameRequests = 0;
  const lifecycle = createTerraDemoLifecycle(() => { cleanupCalls += 1; });
  const target = new EventTarget();

  const start = async (): Promise<void> => {
    try {
      await setupGate;
      assertTerraDemoSetupActive(lifecycle);
      lifecycle.markReady();
      frameRequests += 1;
    } catch (error) {
      await lifecycle.dispose();
      throw error;
    }
  };
  const pendingStart = startTerraDemoWithPagehide(
    target,
    () => { void lifecycle.notifyPageHidden(); },
    start,
  );
  target.dispatchEvent(new Event('pagehide'));
  releaseSetup();

  await assert.rejects(pendingStart, /demo setup was interrupted/);
  assert.equal(frameRequests, 0);
  assert.equal(cleanupCalls, 1);
  await lifecycle.dispose();
  assert.equal(cleanupCalls, 1);
});

test('pagehide after readiness performs one cleanup and prevents further setup work', async () => {
  let cleanupCalls = 0;
  let frameRequests = 0;
  const lifecycle = createTerraDemoLifecycle(() => { cleanupCalls += 1; });
  const target = new EventTarget();
  const started = startTerraDemoWithPagehide(target, () => { void lifecycle.notifyPageHidden(); }, async () => {
    lifecycle.markReady();
    frameRequests += 1;
  });
  await started;
  target.dispatchEvent(new Event('pagehide'));
  assert.throws(() => assertTerraDemoSetupActive(lifecycle), /demo setup was interrupted/);
  await lifecycle.dispose();
  assert.equal(frameRequests, 1);
  assert.equal(cleanupCalls, 1);
});

test('setup rejection after early pagehide preserves factory error and rolls back once', async () => {
  let rejectSetup!: (error: Error) => void;
  const setupGate = new Promise<void>((_resolve, reject) => { rejectSetup = reject; });
  let cleanupCalls = 0;
  const lifecycle = createTerraDemoLifecycle(() => { cleanupCalls += 1; });
  const target = new EventTarget();
  const pendingStart = startTerraDemoWithPagehide(target, () => { void lifecycle.notifyPageHidden(); }, async () => {
    try {
      await setupGate;
      assertTerraDemoSetupActive(lifecycle);
    } catch (error) {
      await lifecycle.dispose();
      throw error;
    }
  });

  target.dispatchEvent(new Event('pagehide'));
  rejectSetup(new Error('GPU pipeline creation failed'));
  await assert.rejects(pendingStart, /GPU pipeline creation failed/);
  assert.equal(cleanupCalls, 1);
});

test('setup failure rolls back every registered resource once despite disposal errors', async () => {
  const released: string[] = [];
  const lifecycle = createTerraDemoLifecycle(() => disposeTerraDemoResources([
    () => { released.push('history'); throw new Error('history teardown'); },
    async () => { released.push('GI pass'); },
    () => { released.push('buffers'); },
    () => { released.push('context and device'); },
  ]));

  await assert.rejects((async () => {
    try {
      await Promise.resolve();
      throw new Error('pipeline setup failed');
    } catch (error) {
      try { await lifecycle.dispose(); } catch { /* preserve setup error */ }
      throw error;
    }
  })(), /pipeline setup failed/);

  assert.deepEqual(released, ['history', 'GI pass', 'buffers', 'context and device']);
  assert.equal(lifecycle.state, 'stopped');
  await lifecycle.dispose().catch(() => {});
  assert.deepEqual(released, ['history', 'GI pass', 'buffers', 'context and device']);
});

test('device loss during initialization defers cleanup until setup rollback', async () => {
  let disposed = 0;
  const lifecycle = createTerraDemoLifecycle(() => { disposed += 1; });

  await lifecycle.notifyDeviceLost();
  assert.equal(lifecycle.state, 'stopped');
  assert.equal(disposed, 0, 'do not destroy resources while an async factory may still be assigning them');

  await lifecycle.dispose();
  assert.equal(disposed, 1);
});

test('ready device loss, runtime failure and pagehide share one idempotent cleanup promise', async () => {
  let resolveTeardown!: () => void;
  let disposeCalls = 0;
  const delayedTeardown = new Promise<void>((resolve) => { resolveTeardown = resolve; });
  const lifecycle = createTerraDemoLifecycle(() => {
    disposeCalls += 1;
    return delayedTeardown;
  });
  lifecycle.markReady();

  const deviceLoss = lifecycle.notifyDeviceLost();
  const runtimeFailure = lifecycle.dispose();
  const pagehide = lifecycle.dispose();
  assert.strictEqual(deviceLoss, runtimeFailure);
  assert.strictEqual(runtimeFailure, pagehide);
  await Promise.resolve();
  assert.equal(disposeCalls, 1);
  assert.equal(lifecycle.stopped, true);

  resolveTeardown();
  await Promise.all([deviceLoss, runtimeFailure, pagehide]);
  assert.equal(disposeCalls, 1);
});

test('all disposers run in order and AggregateError is cached across repeated cleanup', async () => {
  const calls: string[] = [];
  const lifecycle = createTerraDemoLifecycle(() => disposeTerraDemoResources([
    () => { calls.push('history'); throw new Error('history failed'); },
    () => { calls.push('pass'); throw new Error('pass failed'); },
    () => { calls.push('buffers'); },
    () => { calls.push('context'); },
    () => { calls.push('device'); },
  ]));

  const first = lifecycle.dispose();
  const second = lifecycle.dispose();
  assert.strictEqual(first, second);
  await assert.rejects(first, (error: unknown) => {
    assert.ok(error instanceof AggregateError);
    assert.equal(error.errors.length, 2);
    return true;
  });
  await assert.rejects(second, AggregateError);
  assert.deepEqual(calls, ['history', 'pass', 'buffers', 'context', 'device']);
});
