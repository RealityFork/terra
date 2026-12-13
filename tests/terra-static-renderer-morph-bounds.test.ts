import test from 'node:test';
import assert from 'node:assert/strict';
import { createTerraMorphBoundsReadback } from '../src/terra/renderer/static/static-renderer-morph-bounds.ts';
import { createStaticRendererGpuLifetime } from '../src/terra/renderer/static/static-renderer-gpu-lifetime.ts';

function mock(mapGate?: Promise<void>) {
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8 } });
  Object.defineProperty(globalThis, 'GPUMapMode', { configurable: true, value: { READ: 1 } });
  let lose!: () => void, allocated = 0, destroyed = 0, mapped = 0;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { lose = () => resolve({ reason: 'unknown', message: 'lost' } as GPUDeviceLostInfo); });
  const device = {
    lost, limits: { maxBufferSize: 1024 }, pushErrorScope() {}, async popErrorScope() { return null; },
    queue: { async onSubmittedWorkDone() {} },
    createBuffer(descriptor: GPUBufferDescriptor) {
      allocated++;
      const data = new ArrayBuffer(descriptor.size);
      return { data, size: descriptor.size, usage: descriptor.usage, async mapAsync() { mapped++; await mapGate; }, getMappedRange() { return data; },
        unmap() {}, destroy() { destroyed++; } };
    },
  } as unknown as GPUDevice;
  const encoder = { copyBufferToBuffer(source: any, sourceOffset: number, destination: any, offset: number, size: number) {
    new Uint8Array(destination.data, offset, size).set(new Uint8Array(source.data, sourceOffset, size));
  } } as unknown as GPUCommandEncoder;
  const positions = new Float32Array([1, 2, 3, 1, -2, 4, 0, 1]);
  const gate = new Uint32Array([6, 1, 0, 0, 0]);
  const draw = { positions: { data: positions.buffer, size: positions.byteLength, usage: 4 } as unknown as GPUBuffer,
    gateBuffer: { data: gate.buffer, size: 20, usage: 4 } as unknown as GPUBuffer,
    vertexCount: 2, indexCount: 6, modelMatrix: new Float32Array([-2,0,0,0, 0,3,0,0, 0,0,1,0, 10,0,0,1]) };
  return { device, encoder, draw, gate, positions, lose, stats: () => ({ allocated, destroyed, mapped }) };
}

test('bounded morph readback snapshots matrix and includes transformed vertex extrema', async () => {
  const m = mock(), result = createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true });
  m.draw.modelMatrix[12] = 999;
  const bounds = await result.finish();
  assert.ok(bounds.min[0] < 8 && bounds.max[0] > 14);
  assert.ok(bounds.min[1] < 6 && bounds.max[1] > 12);
  assert.ok(bounds.min[2] < 0 && bounds.max[2] > 3);
  assert.deepEqual(m.stats(), { allocated: 1, destroyed: 1, mapped: 1 });
});

test('budget, gate, stale and nonfinite values fail closed', async () => {
  const m = mock();
  assert.throws(() => createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 51, isCurrent: () => true }), /budget/);
  assert.equal(m.stats().allocated, 0);
  m.gate[1] = 0;
  await assert.rejects(createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true }).finish(), /GPU gate/);
  m.gate[1] = 1; m.positions[0] = NaN;
  await assert.rejects(createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true }).finish(), /non-finite/);
  m.positions[0] = 1; let current = true;
  const pending = createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => current });
  current = false;
  await assert.rejects(pending.finish(), /stale/);
});

test('cancel discards an unsubmitted copy and scoped validation fails closed', async () => {
  const m = mock();
  const canceled = createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true });
  canceled.cancel();
  assert.equal(m.stats().destroyed, 1);
  await assert.rejects(canceled.finish(), /already completed/);
  const scopedDevice = m.device as GPUDevice & { popErrorScope: () => Promise<GPUError | null> };
  let calls = 0;
  scopedDevice.popErrorScope = async () => ++calls === 1 ? { message: 'invalid copy' } as GPUError : null;
  const bad = createTerraMorphBoundsReadback(scopedDevice, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true });
  await assert.rejects(bad.finish(), /validation/);
  assert.equal(m.stats().destroyed, 2);
});

test('device loss settles pending error scopes after submitted work completes', async () => {
  const m = mock();
  let release!: () => void;
  const gate = new Promise<GPUError | null>(resolve => { release = () => resolve(null); });
  const device = m.device as GPUDevice & { popErrorScope: () => Promise<GPUError | null> };
  device.popErrorScope = () => gate;
  const readback = createTerraMorphBoundsReadback(device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true });
  const result = readback.finish();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(m.stats().destroyed, 0);
  m.lose();
  await assert.rejects(result, /lost during validation/);
  assert.equal(m.stats().destroyed, 1);
  release();
});

test('device loss settles a pending map after submitted work completes', async () => {
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const m = mock(gate);
  const readback = createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true });
  const result = readback.finish();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(m.stats().mapped, 1);
  assert.equal(m.stats().destroyed, 0);
  m.lose();
  await assert.rejects(result, /lost during mapping/);
  assert.equal(m.stats().destroyed, 1);
  release();
});

test('rejected completion retains staging until device loss', async () => {
  const m = mock();
  const pending = createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], { maxBytes: 52, isCurrent: () => true });
  m.device.queue.onSubmittedWorkDone = () => Promise.reject(new Error('fence failed'));
  const result = pending.finish();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(m.stats().destroyed, 0);
  m.lose();
  await assert.rejects(result, /lost|completion/);
  assert.equal(m.stats().destroyed, 1);
});

test('morph bounds readback resumes after a later renderer fence confirms the copy', async (t) => {
  const m = mock();
  t.after(m.lose);
  const lifetime = createStaticRendererGpuLifetime(m.device);
  m.device.queue.onSubmittedWorkDone = () => Promise.reject(new Error('fence failed'));
  const readback = createTerraMorphBoundsReadback(m.device, m.encoder, [m.draw], {
    maxBytes: 52, isCurrent: () => true, lifetime,
  });
  const result = readback.finish();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.deepEqual(m.stats(), { allocated: 1, destroyed: 0, mapped: 0 });

  m.device.queue.onSubmittedWorkDone = () => Promise.resolve();
  assert.equal(await lifetime.waitForQueue(), 'completed');
  const bounds = await result;
  assert.ok(bounds.min[0] < 8 && bounds.max[0] > 14);
  assert.deepEqual(m.stats(), { allocated: 1, destroyed: 1, mapped: 1 });
});
