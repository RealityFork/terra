import assert from 'node:assert/strict';
import test from 'node:test';
import { TerraDevice } from '../src/terra/gpu/device.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function makeMock(canvasOverrides: Record<string, unknown> = {}) {
  const lostSignal = deferred<GPUDeviceLostInfo>();
  let destroyed = 0;
  let unconfigured = 0;
  let configured = 0;
  let adaptersRequested = 0;
  let devicesRequested = 0;
  const texture = {} as GPUTexture;
  const device = {
    lost: lostSignal.promise,
    limits: { maxTextureDimension2D: 4096 },
    destroy() { destroyed += 1; },
  } as unknown as GPUDevice;
  const adapter = {
    features: new Set<GPUFeatureName>(),
    async requestDevice() {
      devicesRequested += 1;
      return device;
    },
  } as unknown as GPUAdapter;
  const gpu = {
    async requestAdapter() {
      adaptersRequested += 1;
      return adapter;
    },
    getPreferredCanvasFormat() { return 'bgra8unorm'; },
  } as unknown as GPU;
  const context = {
    configure() { configured += 1; },
    unconfigure() { unconfigured += 1; },
    getCurrentTexture() { return texture; },
  } as unknown as GPUCanvasContext;
  const canvas = {
    width: 1,
    height: 1,
    getContext() { return context; },
    ...canvasOverrides,
  } as unknown as HTMLCanvasElement;
  return {
    canvas, gpu, device, adapter, context, texture, lostSignal,
    stats: () => ({ destroyed, unconfigured, configured, adaptersRequested, devicesRequested }),
  };
}

test('reservation is held across each asynchronous initialization stage', async () => {
  const adapterGate = deferred<GPUAdapter | null>();
  const f = makeMock();
  const gpu = {
    async requestAdapter() { return adapterGate.promise; },
    getPreferredCanvasFormat() { return 'bgra8unorm'; },
  } as unknown as GPU;
  const create = TerraDevice.create(f.canvas, { gpu });

  await assert.rejects(TerraDevice.create(f.canvas, { gpu: f.gpu }), /already has/);
  adapterGate.resolve(f.adapter);
  const terra = await create;
  assert.equal(f.stats().configured, 1);
  terra.destroy();
});

test('adapter and device request rejections release the canvas reservation', async () => {
  const adapterFailure = makeMock();
  const failingGpu = {
    async requestAdapter() { throw new Error('adapter request failed'); },
  } as unknown as GPU;
  await assert.rejects(TerraDevice.create(adapterFailure.canvas, { gpu: failingGpu }), /adapter request failed/);
  const afterAdapterFailure = await TerraDevice.create(adapterFailure.canvas, { gpu: adapterFailure.gpu });
  afterAdapterFailure.destroy();

  const deviceFailure = makeMock();
  const failingAdapter = {
    features: new Set<GPUFeatureName>(),
    async requestDevice() { throw new Error('device request failed'); },
  } as unknown as GPUAdapter;
  const gpuWithFailingDevice = {
    async requestAdapter() { return failingAdapter; },
    getPreferredCanvasFormat() { return 'bgra8unorm'; },
  } as unknown as GPU;
  await assert.rejects(TerraDevice.create(deviceFailure.canvas, { gpu: gpuWithFailingDevice }), /device request failed/);
  const afterDeviceFailure = await TerraDevice.create(deviceFailure.canvas, { gpu: deviceFailure.gpu });
  afterDeviceFailure.destroy();
});

test('device loss before and after destroy never revives or overwrites lifecycle state', async () => {
  const f = makeMock();
  const terra = await TerraDevice.create(f.canvas, { gpu: f.gpu });

  f.lostSignal.resolve({ reason: 'unknown', message: 'mock loss' } as GPUDeviceLostInfo);
  await f.device.lost;
  await Promise.resolve();
  assert.equal(terra.state, 'lost');
  assert.throws(() => terra.currentTexture(), /lost/);
  terra.destroy();
  assert.equal(terra.state, 'destroyed');
  await Promise.resolve();
  assert.equal(terra.state, 'destroyed');
});

test('destroy cleans up and releases ownership when unconfigure throws', async () => {
  const f = makeMock();
  let failUnconfigure = true;
  const brokenContext = {
    configure() {},
    unconfigure() {
      if (failUnconfigure) throw new Error('unconfigure failed');
    },
    getCurrentTexture() { return f.texture; },
  } as unknown as GPUCanvasContext;
  const canvas = {
    width: 1,
    height: 1,
    getContext() { return brokenContext; },
  } as unknown as HTMLCanvasElement;
  const terra = await TerraDevice.create(canvas, { gpu: f.gpu });

  assert.throws(() => terra.destroy(), /unconfigure failed/);
  assert.equal(terra.state, 'destroyed');
  assert.equal(f.stats().destroyed, 1);
  failUnconfigure = false;
  const replacement = await TerraDevice.create(canvas, { gpu: f.gpu });
  replacement.destroy();
  assert.equal(f.stats().destroyed, 2);
});
