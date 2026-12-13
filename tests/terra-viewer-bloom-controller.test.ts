import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerBloomController } from '../src/terra/viewer/effects/viewer-bloom-controller.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function fixture(create: (...args: any[]) => Promise<any>) {
  const state = { requested: true, device: {} as GPUDevice, deviceActive: true,
    hdrTexture: {} as GPUTexture, width: 10, height: 10 };
  const statuses: string[] = [];
  const controller = createViewerBloomController({
    read: () => state,
    awaitReady: async () => {},
    makeToneMapBindGroup: view => ({ view }) as unknown as GPUBindGroup,
    setStatus: message => statuses.push(message),
    disable: () => { state.requested = false; },
  }, create as any);
  return { state, statuses, controller };
}

function resource(resize: (...args: any[]) => Promise<void> = async () => {}) {
  return { outputView: {} as GPUTextureView, disposed: 0, resize,
    dispose() { this.disposed++; } };
}

test('disabling while creation is pending disposes the late resource', async () => {
  const pending = deferred<any>();
  const candidate = resource();
  const { state, controller } = fixture(() => pending.promise);
  const enabling = controller.setEnabled(true);
  await Promise.resolve();
  state.requested = false;
  await controller.setEnabled(false);
  pending.resolve(candidate);
  await enabling;
  assert.equal(candidate.disposed, 1);
  assert.equal(controller.resource, undefined);
});

test('retirement waits for in-flight creation and releases stale candidate', async () => {
  const pending = deferred<any>(); const candidate = resource();
  const { controller } = fixture(() => pending.promise);
  const enabling = controller.setEnabled(true);
  await Promise.resolve();
  controller.release();
  let done = false; const retired = controller.retirement.then(() => { done = true; });
  await Promise.resolve(); assert.equal(done, false);
  pending.resolve(candidate); await enabling; await retired;
  assert.equal(candidate.disposed, 1);
});

test('target change during creation retries once using the new source', async () => {
  const pending = deferred<any>();
  const first = resource();
  const second = resource();
  const sources: GPUTexture[] = [];
  const { state, controller } = fixture(async (_device, _width, _height, source) => {
    sources.push(source);
    return sources.length === 1 ? pending.promise : second;
  });
  const initial = state.hdrTexture;
  const enabling = controller.setEnabled(true);
  await Promise.resolve();
  state.hdrTexture = {} as GPUTexture;
  pending.resolve(first);
  await enabling;
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(sources, [initial, state.hdrTexture]);
  assert.equal(first.disposed, 1);
  assert.equal(controller.resource, second);
  assert.ok(controller.toneMapBindGroup);
});

test('resize keeps the old source alive until completion, including after release', async () => {
  const pending = deferred<void>();
  const bloom = resource(() => pending.promise);
  const { state, controller } = fixture(async () => bloom);
  await controller.setEnabled(true);
  let destroyed = 0;
  const previous = { destroy: () => { destroyed++; } } as unknown as GPUTexture;
  controller.resize(20, 20, state.hdrTexture, previous);
  assert.equal(controller.toneMapBindGroup, undefined);
  assert.equal(destroyed, 0);
  controller.release();
  pending.resolve();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(destroyed, 1);
  assert.equal(bloom.disposed, 1);
  assert.equal(controller.toneMapBindGroup, undefined);
});

test('resize failure disables bloom and frees the previous source', async () => {
  const pending = deferred<void>();
  const bloom = resource(() => pending.promise);
  const { state, statuses, controller } = fixture(async () => bloom);
  await controller.setEnabled(true);
  let destroyed = 0;
  controller.resize(20, 20, state.hdrTexture, { destroy: () => { destroyed++; } } as unknown as GPUTexture);
  pending.reject(new Error('resize failed'));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(destroyed, 1);
  assert.equal(bloom.disposed, 1);
  assert.equal(controller.resource, undefined);
  assert.equal(state.requested, false);
  assert.match(statuses.at(-1)!, /resize failed/);
});
