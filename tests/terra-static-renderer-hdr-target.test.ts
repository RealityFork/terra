import test from 'node:test';
import assert from 'node:assert/strict';
import { createTerraStaticHdrTargetOwner } from '../src/terra/renderer/static/static-renderer-hdr-target.ts';
import { createStaticRendererGpuLifetime } from '../src/terra/renderer/static/static-renderer-gpu-lifetime.ts';

function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve }; }
function mockDevice() {
  Object.defineProperty(globalThis, 'GPUTextureUsage', { configurable: true, value: { RENDER_ATTACHMENT: 16, TEXTURE_BINDING: 4, COPY_SRC: 1, COPY_DST: 2 } });
  const loss = deferred<GPUDeviceLostInfo>(), textures: Array<{ descriptor: GPUTextureDescriptor; destroyed: number }> = [];
  let fence: Promise<void> = Promise.resolve(), scope: Promise<GPUError | null> = Promise.resolve(null);
  const device = { limits: { maxTextureDimension2D: 4096 }, lost: loss.promise,
    pushErrorScope() {}, popErrorScope() { return scope; },
    createTexture(descriptor: GPUTextureDescriptor) {
      const record = { descriptor, destroyed: 0 }; textures.push(record);
      return { createView() { return {}; }, destroy() { record.destroyed++; } };
    },
    queue: { onSubmittedWorkDone() { return fence; } },
  } as unknown as GPUDevice;
  return { device, textures, lose() { loss.resolve({ reason: 'unknown', message: 'test loss' } as GPUDeviceLostInfo); },
    setFence(value: Promise<void>) { fence = value; }, setScope(value: Promise<GPUError | null>) { scope = value; } };
}

test('HDR target enforces overlap budget and retires previous texture only after fence', async () => {
  const mock = mockDevice(), owner = createTerraStaticHdrTargetOwner(mock.device, 8 * (64 * 64 + 80 * 80));
  const first = await owner.prepare(64, 64, () => true);
  assert.equal(first.texture, owner.current?.texture);
  assert.equal(mock.textures[0]!.descriptor.format, 'rgba16float');
  assert.equal(mock.textures[0]!.descriptor.usage, 20);
  assert.equal(await owner.prepare(64, 64, () => true), first);
  const fence = deferred<void>(); mock.setFence(fence.promise);
  const second = await owner.prepare(80, 80, () => true);
  assert.equal(owner.allocatedBytes, first.bytes + second.bytes);
  assert.equal(mock.textures[0]!.destroyed, 0);
  await assert.rejects(owner.prepare(1, 1, () => true), /budget/);
  assert.equal(mock.textures.length, 2, 'budget rejects before allocation');
  fence.resolve(); await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(mock.textures[0]!.destroyed, 1);
  assert.equal(owner.allocatedBytes, second.bytes);
  await owner.dispose();
  assert.equal(mock.textures[1]!.destroyed, 1);
  assert.equal(owner.allocatedBytes, 0);
});

test('stale and allocation failures preserve active target and destroy candidates', async () => {
  const mock = mockDevice(), owner = createTerraStaticHdrTargetOwner(mock.device, 1024 * 1024);
  const original = await owner.prepare(8, 8, () => true);
  const scope = deferred<GPUError | null>(); mock.setScope(scope.promise);
  let current = true;
  const pending = owner.prepare(16, 16, () => current);
  await new Promise<void>(resolve => setImmediate(resolve));
  current = false; scope.resolve(null);
  await assert.rejects(pending, /stale/);
  assert.equal(owner.current, original);
  assert.equal(mock.textures[1]!.destroyed, 1);
  mock.setScope(Promise.resolve({ message: 'out of memory' } as GPUError));
  await assert.rejects(owner.prepare(16, 16, () => true), /allocation failed/);
  assert.equal(owner.current, original);
  assert.equal(mock.textures[2]!.destroyed, 1);
  await assert.rejects(owner.prepare(4097, 1, () => true), /dimensions/);
  await owner.dispose();
});

test('a later renderer fence releases retired HDR color and snapshot after a rejected fence', async (t) => {
  const mock = mockDevice();
  const lifetime = createStaticRendererGpuLifetime(mock.device);
  const owner = createTerraStaticHdrTargetOwner(mock.device, 16 * (8 * 8 + 16 * 16), true, lifetime);
  t.after(async () => { mock.lose(); await owner.dispose(); });
  const first = await owner.prepare(8, 8, () => true);
  mock.device.queue.onSubmittedWorkDone = () => Promise.reject(new Error('injected fence failure'));
  const second = await owner.prepare(16, 16, () => true);
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(owner.allocatedBytes, first.bytes + second.bytes);
  assert.deepEqual(mock.textures.map(texture => texture.destroyed), [0, 0, 0, 0]);

  mock.device.queue.onSubmittedWorkDone = () => Promise.resolve();
  assert.equal(await lifetime.waitForQueue(), 'completed');
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(owner.allocatedBytes, second.bytes);
  assert.deepEqual(mock.textures.map(texture => texture.destroyed), [1, 1, 0, 0]);

  await owner.dispose();
  assert.equal(owner.allocatedBytes, 0);
  assert.deepEqual(mock.textures.map(texture => texture.destroyed), [1, 1, 1, 1]);
});

test('loss and dispose settle pending candidate and retire without waiting unresolved fences', async () => {
  const mock = mockDevice(), owner = createTerraStaticHdrTargetOwner(mock.device, 1024 * 1024);
  await owner.prepare(8, 8, () => true);
  const blocked = deferred<GPUError | null>(); mock.setScope(blocked.promise);
  const pending = owner.prepare(16, 16, () => true);
  await new Promise<void>(resolve => setImmediate(resolve));
  const fence = deferred<void>(); mock.setFence(fence.promise);
  const disposing = owner.dispose();
  assert.equal(owner.dispose(), disposing);
  mock.lose();
  await assert.rejects(pending, /disposed|lost/);
  await disposing;
  assert.equal(owner.current, undefined);
  assert.equal(owner.allocatedBytes, 0);
  assert.ok(mock.textures.every(texture => texture.destroyed === 1));
});
