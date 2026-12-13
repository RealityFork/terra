import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareViewerSceneRequest } from '../src/terra/viewer/viewer-scene-request.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function fixture() {
  const disposed: string[] = [];
  const device = {} as GPUDevice, materialLayout = {} as GPUBindGroupLayout, modelLayout = {} as GPUBindGroupLayout;
  let current = true, activeDevice = device;
  const imported: any = {
    textureScene: { dispose() { disposed.push('texture'); } },
    skinnedTextureImages: { dispose() { disposed.push('skin'); } },
  };
  const input: any = {
    file: { name: 'scene.glb', async arrayBuffer() { return new ArrayBuffer(8); } },
    initialize: Promise.resolve(), isCurrent: () => current,
    readGpuContext: () => ({ device: activeDevice, materialLayout, modelLayout }),
    readImportOptions: () => ({}), readSceneLoadOptions: () => ({}),
  };
  const factories: any = { importGlb: async () => imported, prepareScene: () => ({ ready: true }) };
  return { input, factories, imported, disposed, stale() { current = false; }, changeDevice() { activeDevice = {} as GPUDevice; } };
}

test('request hands decoded images to caller only after scene preparation succeeds', async () => {
  const env = fixture();
  const result = await prepareViewerSceneRequest(env.input, env.factories);
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.imported, env.imported);
  assert.deepEqual(env.disposed, []);
});

test('late import after cancellation disposes both decoded image owners', async () => {
  const env = fixture();
  const pending = deferred<any>();
  env.factories.importGlb = () => pending.promise;
  const request = prepareViewerSceneRequest(env.input, env.factories);
  await new Promise<void>(resolve => setImmediate(resolve));
  env.stale();
  pending.resolve(env.imported);
  assert.equal((await request).state, 'stale');
  assert.deepEqual(env.disposed, ['texture', 'skin']);
});

test('device replacement during import disposes late decoded image owners', async () => {
  const env = fixture();
  const pending = deferred<any>();
  env.factories.importGlb = () => pending.promise;
  const request = prepareViewerSceneRequest(env.input, env.factories);
  await new Promise<void>(resolve => setImmediate(resolve));
  env.changeDevice();
  pending.resolve(env.imported);
  assert.equal((await request).state, 'stale');
  assert.deepEqual(env.disposed, ['texture', 'skin']);
});

test('scene preparation failure disposes imported images', async () => {
  const env = fixture();
  env.factories.prepareScene = () => { throw new Error('invalid scene'); };
  await assert.rejects(prepareViewerSceneRequest(env.input, env.factories), /invalid scene/);
  assert.deepEqual(env.disposed, ['texture', 'skin']);
});

test('device replacement while reading file prevents import', async () => {
  const env = fixture();
  const pending = deferred<ArrayBuffer>();
  let calls = 0;
  env.input.file.arrayBuffer = () => pending.promise;
  env.factories.importGlb = async () => { calls += 1; return env.imported; };
  const request = prepareViewerSceneRequest(env.input, env.factories);
  await new Promise<void>(resolve => setImmediate(resolve));
  env.changeDevice();
  pending.resolve(new ArrayBuffer(8));
  assert.equal((await request).state, 'stale');
  assert.equal(calls, 0);
});
