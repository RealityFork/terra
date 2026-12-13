import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraParticleSceneHandoff } from './terra-particle-emitter-visual-demo.browser.ts';

function deferred<T>(): { promise: Promise<T>; resolve(value: T): void } {
  let resolvePromise!: (value: T) => void;
  const promise = new Promise<T>((resolve) => { resolvePromise = resolve; });
  return { promise, resolve: resolvePromise };
}

test('rapid emitter changes publish only the latest completed scene and dispose stale GPU scenes', async () => {
  const a = deferred<string>();
  const b = deferred<string>();
  const disposed: string[] = [];
  const published: string[] = [];
  let queueWaits = 0;
  const handoff = createTerraParticleSceneHandoff(
    'initial',
    async () => { queueWaits += 1; },
    (scene) => { disposed.push(scene); },
    (scene) => { published.push(scene); },
  );

  const first = handoff.replace(() => a.promise);
  const second = handoff.replace(() => b.promise);
  b.resolve('sphere-scene');
  assert.equal(await second, true);
  assert.equal(handoff.current, 'sphere-scene');
  a.resolve('stale-point-scene');
  assert.equal(await first, false);

  assert.deepEqual(published, ['sphere-scene']);
  assert.deepEqual(disposed.sort(), ['initial', 'stale-point-scene']);
  assert.ok(queueWaits >= 2, 'drain the queue before disposing the replaced and stale scenes');
});

test('dispose waits for pending scene creation and destroys its late result', async () => {
  const pendingScene = deferred<string>();
  const disposed: string[] = [];
  const published: string[] = [];
  const handoff = createTerraParticleSceneHandoff(
    'current-scene',
    async () => {},
    (scene) => { disposed.push(scene); },
    (scene) => { published.push(scene); },
  );

  const replacement = handoff.replace(() => pendingScene.promise);
  const shutdown = handoff.dispose();
  pendingScene.resolve('late-scene');
  assert.equal(await replacement, false);
  await shutdown;

  assert.equal(handoff.current, undefined);
  assert.deepEqual(published, []);
  assert.deepEqual(disposed.sort(), ['current-scene', 'late-scene']);
  assert.equal(await handoff.replace(async () => 'after-dispose'), false);
});

test('failed latest scene creation leaves the current scene alive for retry', async () => {
  const disposed: string[] = [];
  const handoff = createTerraParticleSceneHandoff(
    'stable-scene',
    async () => {},
    (scene) => { disposed.push(scene); },
    () => {},
  );
  await assert.rejects(handoff.replace(async () => { throw new Error('synthetic setup failure'); }), /synthetic setup failure/);
  assert.equal(handoff.current, 'stable-scene');
  assert.deepEqual(disposed, []);
  await handoff.dispose();
  assert.deepEqual(disposed, ['stable-scene']);
});
