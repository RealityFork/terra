import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assertTerraParticleDemoNotAborted,
  claimTerraParticleDemoCanvas,
  createTerraParticleResourceAbortably,
  coalesceTerraParticleDemoReset,
} from './terra-particle-compaction-demo.browser.ts';

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((accept) => { resolve = accept; });
  return { promise, resolve };
}

test('only one initializing or running demo can own a canvas; release is idempotent', () => {
  const canvas = {};
  const release = claimTerraParticleDemoCanvas(canvas);
  assert.throws(() => claimTerraParticleDemoCanvas(canvas), /already initializing or running/);
  const otherCanvasRelease = claimTerraParticleDemoCanvas({});
  otherCanvasRelease();
  release();
  release();
  const reacquired = claimTerraParticleDemoCanvas(canvas);
  reacquired();
});

test('rapid reset calls share one in-flight reset and can retry after settlement', async () => {
  const gate = deferred();
  let invocations = 0;
  const reset = coalesceTerraParticleDemoReset(async () => {
    invocations += 1;
    await gate.promise;
  });
  const first = reset();
  const second = reset();
  assert.equal(second, first);
  await Promise.resolve();
  assert.equal(invocations, 1);
  gate.resolve();
  await Promise.all([first, second]);

  const third = reset();
  assert.notEqual(third, first);
  await third;
  assert.equal(invocations, 2);
});

test('aborting async scene initialization disposes the resources when setup resolves', async () => {
  const gate = deferred();
  const controller = new AbortController();
  let disposed = 0;
  const pending = createTerraParticleResourceAbortably(
    controller.signal,
    () => gate.promise.then(() => ({ label: 'allocated scene resources' })),
    () => { disposed += 1; },
  );
  controller.abort();
  gate.resolve();
  await assert.rejects(pending, (error: unknown) => error instanceof Error && error.name === 'AbortError');
  assert.equal(disposed, 1);
});

test('initialization observes an abort signal before GPU allocation', () => {
  const controller = new AbortController();
  assert.doesNotThrow(() => assertTerraParticleDemoNotAborted(controller.signal));
  controller.abort();
  assert.throws(
    () => assertTerraParticleDemoNotAborted(controller.signal),
    (error: unknown) => error instanceof Error && error.name === 'AbortError',
  );
});
