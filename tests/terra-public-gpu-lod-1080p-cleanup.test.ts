import test from 'node:test';
import assert from 'node:assert/strict';
import { settleLongBenchmarkCleanup } from './terra-public-gpu-lod-1080p-cleanup.ts';

test('late setup and renderer fences settle before device destruction', async () => {
  let finishSetup!: () => void, finishDispose!: () => void;
  const setup = new Promise<void>(resolve => { finishSetup = resolve; });
  const fence = new Promise<void>(resolve => { finishDispose = resolve; });
  const calls: string[] = [];
  const completion = settleLongBenchmarkCleanup([setup], [
    async () => { calls.push('dispose'); await fence; calls.push('disposed'); },
  ], () => calls.push('destroy'));
  await Promise.resolve();
  assert.deepEqual(calls, []);
  finishSetup();
  await new Promise<void>(resolve => setTimeout(resolve, 0));
  assert.deepEqual(calls, ['dispose']);
  finishDispose();
  await completion;
  assert.deepEqual(calls, ['dispose', 'disposed', 'destroy']);
});

test('late renderer and an already active renderer both retire before destroying the device', async () => {
  let finishOpening!: (renderer: { dispose(): Promise<void> }) => void;
  let finishLateDispose!: () => void;
  const opening = new Promise<{ dispose(): Promise<void> }>(resolve => { finishOpening = resolve; });
  const lateFence = new Promise<void>(resolve => { finishLateDispose = resolve; });
  const calls: string[] = [];
  const done = settleLongBenchmarkCleanup([opening], [
    () => opening.then(renderer => renderer.dispose()),
    async () => { calls.push('active disposed'); },
  ], () => calls.push('device destroyed'));
  finishOpening({ async dispose() { calls.push('late dispose'); await lateFence; } });
  await new Promise<void>(resolve => setTimeout(resolve, 0));
  assert.ok(calls.includes('active disposed'));
  assert.ok(calls.includes('late dispose'));
  assert.ok(!calls.includes('device destroyed'));
  finishLateDispose();
  await done;
  assert.equal(calls.at(-1), 'device destroyed');
});

test('failed retirement does not destroy a device that could still be borrowed', async () => {
  let destroyed = false;
  await assert.rejects(settleLongBenchmarkCleanup([], [
    async () => { throw new Error('fence failed'); },
  ], () => { destroyed = true; }), /Renderer cleanup failed/);
  assert.equal(destroyed, false);
});
