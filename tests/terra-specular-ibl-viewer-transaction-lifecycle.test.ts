import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraSpecularIblViewerTransactionQueue } from '../src/terra/lighting/environment/specular-ibl-viewer-runtime.ts';

function deferred<T>(): { promise: Promise<T>; resolve(value: T): void } {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

test('stale candidate is disposed before the next serialized environment transaction starts', async () => {
  const enqueue = createTerraSpecularIblViewerTransactionQueue();
  const buildGate = deferred<void>();
  const events: string[] = [];
  let currentRevision = 1;
  const isCurrent = (revision: number) => revision === currentRevision;

  const first = enqueue(async () => {
    const revision = currentRevision;
    events.push('first:worker-result');
    const candidate = { dispose: () => events.push('first:dispose') };
    await buildGate.promise;
    events.push('first:gpu-build-finished');
    if (!isCurrent(revision)) {
      candidate.dispose();
      return;
    }
    events.push('first:commit');
  });

  const second = enqueue(async () => {
    events.push('second:start');
    if (!isCurrent(2)) return;
    events.push('second:worker-start');
    events.push('second:commit');
  });

  await Promise.resolve();
  assert.deepEqual(events, ['first:worker-result']);
  currentRevision = 2;
  assert.deepEqual(events, ['first:worker-result'], 'the next worker cannot start while the old GPU candidate is pending');

  buildGate.resolve();
  await Promise.all([first, second]);
  assert.deepEqual(events, [
    'first:worker-result',
    'first:gpu-build-finished',
    'first:dispose',
    'second:start',
    'second:worker-start',
    'second:commit',
  ]);
});

test('device loss disposes the in-flight candidate and lets stale queued work drain without committing', async () => {
  const enqueue = createTerraSpecularIblViewerTransactionQueue();
  const buildGate = deferred<void>();
  const events: string[] = [];
  let generation = 4;
  let deviceActive = true;
  const isCurrent = (candidateGeneration: number) =>
    deviceActive && candidateGeneration === generation;

  const active = enqueue(async () => {
    const candidateGeneration = generation;
    events.push('active:worker-result');
    const candidate = { dispose: () => events.push('active:dispose') };
    await buildGate.promise;
    if (!isCurrent(candidateGeneration)) {
      candidate.dispose();
      return;
    }
    events.push('active:commit');
  });

  const queued = enqueue(async () => {
    events.push('queued:start');
    if (!isCurrent(5)) return;
    events.push('queued:worker-start');
  });

  await Promise.resolve();
  assert.deepEqual(events, ['active:worker-result']);
  deviceActive = false;
  generation += 1;
  buildGate.resolve();
  await Promise.all([active, queued]);

  assert.deepEqual(events, ['active:worker-result', 'active:dispose', 'queued:start']);
  assert.equal(events.includes('active:commit'), false);
  assert.equal(events.includes('queued:worker-start'), false);
  await enqueue(async () => { events.push('after-loss:start'); });
  assert.equal(events.at(-1), 'after-loss:start', 'the queue remains usable after stale device-loss transactions drain');
});
