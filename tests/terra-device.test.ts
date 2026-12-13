import assert from 'node:assert/strict';
import test from 'node:test';
import { TerraDevice } from '../src/terra/gpu/device.ts';

function fixture() {
  let lose!: (info: GPUDeviceLostInfo) => void;
  let destroyed = 0;
  let unconfigured = 0;
  let configureCount = 0;
  let configured: GPUCanvasConfiguration | undefined;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lose = resolve; });
  const texture = {} as GPUTexture;
  const device = {
    lost,
    limits: { maxTextureDimension2D: 2048 },
    destroy() { destroyed += 1; },
  } as unknown as GPUDevice;
  const adapter = {
    features: new Set(['timestamp-query']),
    async requestDevice() { return device; },
  } as unknown as GPUAdapter;
  const gpu = {
    async requestAdapter() { return adapter; },
    getPreferredCanvasFormat() { return 'bgra8unorm'; },
  } as unknown as GPU;
  const context = {
    configure(config: GPUCanvasConfiguration) { configureCount += 1; configured = config; },
    unconfigure() { unconfigured += 1; },
    getCurrentTexture() { return texture; },
  } as unknown as GPUCanvasContext;
  const canvas = {
    width: 300, height: 150,
    getContext(kind: string) { return kind === 'webgpu' ? context : null; },
  } as unknown as HTMLCanvasElement;
  return { canvas, gpu, device, adapter, texture, lose, stats: () => ({ destroyed, unconfigured, configureCount, configured }) };
}

test('discovers compatibility adapters and preserves explicit device requirements', async () => {
  for (const coreAvailable of [false, true]) {
    for (const featureLevel of [undefined, 'core']) {
      if (featureLevel === 'core' && !coreAvailable) continue;
      const f = fixture();
      const features = new Set<GPUFeatureName>(['timestamp-query']);
      if (coreAvailable) features.add('core-features-and-limits');
      const gpu = {
        ...f.gpu,
        async requestAdapter(options: GPURequestAdapterOptions) {
          assert.deepEqual(options, { powerPreference: 'low-power', featureLevel: featureLevel ?? 'compatibility' });
          return {
            features,
            async requestDevice(descriptor: GPUDeviceDescriptor) {
              assert.deepEqual(new Set(descriptor.requiredFeatures), features);
              assert.deepEqual(descriptor.requiredLimits, { maxBindGroups: 3 });
              return f.device;
            },
          };
        },
      } as unknown as GPU;
      const owner = await TerraDevice.create(f.canvas, {
        gpu,
        adapterOptions: { powerPreference: 'low-power', featureLevel },
        requiredFeatures: ['timestamp-query'],
        requiredLimits: { maxBindGroups: 3 },
      });
      owner.destroy();
    }
  }
});

test('configures a device, resizes to pixel dimensions and disposes once', async () => {
  const f = fixture();
  const t = await TerraDevice.create(f.canvas, { gpu: f.gpu, requiredFeatures: ['timestamp-query'] });
  assert.equal(t.state, 'active');
  assert.equal(f.stats().configureCount, 1);
  assert.equal(f.stats().configured?.format, 'bgra8unorm');
  assert.equal(t.currentTexture(), f.texture);
  assert.equal(t.resize(200, 150, 2), true);
  assert.equal(f.canvas.width, 400);
  assert.equal(f.canvas.height, 300);
  assert.equal(t.resize(200, 150, 2), false);
  t.destroy(); t.destroy();
  assert.equal(t.state, 'destroyed');
  assert.equal(f.stats().destroyed, 1);
  assert.equal(f.stats().unconfigured, 1);
  assert.throws(() => t.currentTexture(), /destroyed/);
});

test('clamps dimensions, rejects invalid inputs and reports lost device', async () => {
  const f = fixture();
  const t = await TerraDevice.create(f.canvas, { gpu: f.gpu });
  t.resize(10000, 0);
  assert.equal(f.canvas.width, 2048);
  assert.equal(f.canvas.height, 1);
  assert.throws(() => t.resize(NaN, 2), RangeError);
  assert.throws(() => t.resize(1, 1, 0), RangeError);
  f.lose({ reason: 'unknown', message: 'test' } as GPUDeviceLostInfo);
  await f.device.lost;
  await Promise.resolve();
  assert.equal(t.state, 'lost');
  assert.throws(() => t.resize(1, 1), /lost/);
  t.destroy();
});

test('required features are checked before requesting a device', async () => {
  const f = fixture();
  await assert.rejects(
    TerraDevice.create(f.canvas, { gpu: f.gpu, requiredFeatures: ['depth-clip-control'] }),
    /depth-clip-control/,
  );
  assert.equal(f.stats().configureCount, 0);
  assert.equal(f.stats().destroyed, 0);
});

test('a configure failure destroys the requested device', async () => {
  const f = fixture();
  const canvas = {
    getContext() { return { configure() { throw new Error('configure failed'); } }; },
  } as unknown as HTMLCanvasElement;
  await assert.rejects(TerraDevice.create(canvas, { gpu: f.gpu }), /configure failed/);
  assert.equal(f.stats().destroyed, 1);
});

test('a canvas has one owner even while device creation is pending', async () => {
  const f = fixture();
  const firstRequest = TerraDevice.create(f.canvas, { gpu: f.gpu });
  await assert.rejects(TerraDevice.create(f.canvas, { gpu: f.gpu }), /already has/);
  const first = await firstRequest;
  await assert.rejects(TerraDevice.create(f.canvas, { gpu: f.gpu }), /already has/);
  first.destroy();
  const replacement = await TerraDevice.create(f.canvas, { gpu: f.gpu });
  assert.equal(replacement.state, 'active');
  replacement.destroy();
});

test('a failed device request releases its canvas reservation', async () => {
  const f = fixture();
  await assert.rejects(TerraDevice.create(f.canvas, { gpu: f.gpu, requiredFeatures: ['depth-clip-control'] }));
  const second = await TerraDevice.create(f.canvas, { gpu: f.gpu });
  assert.equal(second.state, 'active');
  second.destroy();
});
