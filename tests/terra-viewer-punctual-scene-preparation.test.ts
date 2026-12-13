import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareViewerPunctualScene } from '../src/terra/viewer/lighting/viewer-punctual-scene-preparation.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function fixture() {
  const disposed: string[] = [];
  let current = true;
  const light: any = { async dispose() { disposed.push('light'); } };
  const shadow: any = { async dispose() { disposed.push('shadow'); } };
  const pipelines: any = { dispose() { disposed.push('pipelines'); } };
  const input: any = { device: {}, fileBytes: new ArrayBuffer(0), hasExtension: true, sceneIndex: 0,
    drawItems: [{ instance: { visible: true, mirrored: true }, material: { doubleSided: false } }],
    materialLayout: {}, modelLayout: {}, format: 'rgba16float', isCurrent: () => current };
  const factories: any = {
    async createLight() { return light; }, async createShadowAdapter() { return shadow; },
    async createShadowPipelines() { return pipelines; },
  };
  return { disposed, input, factories, light, shadow, pipelines, stale() { current = false; } };
}

test('optional shadow failure retires partial adapter but transfers working direct light', async () => {
  const env = fixture();
  env.factories.createShadowPipelines = async () => { throw new Error('pipeline failed'); };
  const ready = await prepareViewerPunctualScene(env.input, env.factories);
  assert.equal(ready.state, 'ready');
  if (ready.state !== 'ready') return;
  assert.match(ready.shadowError ?? '', /pipeline failed/);
  assert.deepEqual(env.disposed, ['shadow']);
  const ownership = ready.transferOwnership();
  assert.equal(ownership.integration, env.light);
  assert.equal(ownership.shadowAdapter, undefined);
  await ready.dispose();
  assert.deepEqual(env.disposed, ['shadow']);
});

test('empty shadow failure message remains distinguishable from success', async () => {
  const env = fixture();
  env.factories.createShadowPipelines = async () => { throw new Error(''); };
  const ready = await prepareViewerPunctualScene(env.input, env.factories);
  assert.equal(ready.state, 'ready');
  if (ready.state !== 'ready') return;
  assert.equal(ready.shadowError, '');
  assert.ok(Object.hasOwn(ready, 'shadowError'));
  await ready.dispose();
});

test('stale delayed shadow allocation disposes every untransferred candidate', async () => {
  const env = fixture();
  const pending = deferred<any>();
  env.factories.createShadowAdapter = () => pending.promise;
  const building = prepareViewerPunctualScene(env.input, env.factories);
  await new Promise<void>(resolve => setImmediate(resolve));
  env.stale();
  pending.resolve(env.shadow);
  assert.equal((await building).state, 'stale');
  assert.deepEqual(env.disposed, ['shadow', 'light']);
});

test('untransferred ready owner disposes pipelines before scene owners exactly once', async () => {
  const env = fixture();
  const ready = await prepareViewerPunctualScene(env.input, env.factories);
  assert.equal(ready.state, 'ready');
  if (ready.state !== 'ready') return;
  assert.equal(ready.rendererMirrored, true);
  await Promise.all([ready.dispose(), ready.dispose()]);
  assert.deepEqual(env.disposed, ['pipelines', 'shadow', 'light']);
  assert.throws(() => ready.transferOwnership(), /no longer current/);
});
