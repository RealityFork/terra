import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraTaaHistoryGpuController,
  TERRA_TAA_HISTORY_MAX_SET_BYTES,
  type TerraTaaFrameBuffers,
} from '../src/terra/postprocess/taa-history-gpu.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
class FakeBuffer {
  destroyed = false;
  constructor(readonly size: number, readonly usage: number, readonly id: number) {}
  destroy() { this.destroyed = true; }
}
function fakeDevice(fences: Array<Promise<void>> = []) {
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  const buffers: FakeBuffer[] = [];
  const bindGroups: Array<{ entries: Array<{ binding: number; resource: { buffer: FakeBuffer } }> }> = [];
  const events: string[] = [];
  const submissions: unknown[] = [];
  let failCreateBufferAt: number | undefined;
  let popGate: Promise<void> | undefined;
  let pushed = 0;
  const device = {
    limits: {
      maxBufferSize: 64 * 1024 * 1024,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBuffersPerShaderStage: 8,
    },
    lost,
    pushErrorScope() { pushed++; },
    popErrorScope() {
      pushed--;
      return popGate ? popGate.then(() => null) : Promise.resolve(null);
    },
    createBuffer(descriptor: { size: number; usage: number }) {
      if (failCreateBufferAt === buffers.length) throw new Error('injected OOM');
      const buffer = new FakeBuffer(descriptor.size, descriptor.usage, buffers.length);
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { getCompilationInfo: async () => ({ messages: [] }) };
    },
    createComputePipeline() {
      return { getBindGroupLayout: () => ({}) };
    },
    createBindGroup(descriptor: { entries: Array<{ binding: number; resource: { buffer: FakeBuffer } }> }) {
      const group = { entries: descriptor.entries };
      bindGroups.push(group);
      return group;
    },
    createCommandEncoder() {
      const operations: string[] = [];
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() { operations.push('dispatch'); },
            end() {},
          };
        },
        copyBufferToBuffer() { operations.push('depth-copy'); },
        finish() { events.push('finish:' + operations.join(',')); return { operations }; },
      };
    },
    queue: {
      writeBuffer() { events.push('write-uniform'); },
      submit(commandBuffers: unknown[]) { events.push('submit'); submissions.push(commandBuffers[0]); },
      onSubmittedWorkDone() { events.push('fence'); return fences.shift() ?? Promise.resolve(); },
    },
  } as unknown as GPUDevice;
  return {
    device, buffers, bindGroups, events, submissions,
    lose() { resolveLost({ message: 'fake loss', reason: 'unknown' } as GPUDeviceLostInfo); },
    failNextBuffer() { failCreateBufferAt = buffers.length; },
    holdScopePops(promise: Promise<void>) { popGate = promise; },
    get scopeDepth() { return pushed; },
  };
}

function frame(device: ReturnType<typeof fakeDevice>, width: number, height: number): TerraTaaFrameBuffers {
  const pixels = width * height;
  const make = (size: number, usage: number) => device.device.createBuffer({ size, usage }) as unknown as FakeBuffer as GPUBuffer;
  return {
    currentColor: make(pixels * 16, 0x80),
    currentDepth: make(pixels * 4, 0x80 | 0x04),
    motion: make(pixels * 8, 0x80),
  };
}

test('ping-pong submits current frame then chains resolved color/depth in queue order', async () => {
  const mock = fakeDevice();
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 2, height: 1, historyWeight: 0.5 });
  const slot0Color = mock.buffers[0]!;
  const slot1Color = mock.buffers[2]!;
  const first = taa.submitFrame(frame(mock, 2, 1));
  assert.equal(first.bypassed, false);
  assert.equal(first.historyUsed, false);
  assert.equal(first.outputColor, slot0Color);
  assert.equal(taa.historyValid, true);

  const second = taa.submitFrame(frame(mock, 2, 1));
  assert.equal(second.bypassed, false);
  assert.equal(second.historyUsed, true);
  assert.equal(second.outputColor, slot1Color);
  assert.equal(mock.bindGroups[1]!.entries.find(entry => entry.binding === 3)!.resource.buffer, slot0Color);
  assert.equal(mock.bindGroups[1]!.entries.find(entry => entry.binding === 5)!.resource.buffer, slot1Color);
  assert.match(mock.events.join(','), /write-uniform,finish:dispatch,depth-copy,submit,write-uniform,finish:dispatch,depth-copy,submit/);
  assert.equal(mock.scopeDepth, 0);
  await taa.dispose();
  assert.equal(taa.status, 'disposed');
});

test('reset and validation failure fail open and invalidate previous history', async () => {
  const mock = fakeDevice();
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 1, height: 1 });
  const current = frame(mock, 1, 1);
  const initial = taa.submitFrame(current);
  assert.equal(initial.historyUsed, false);

  const aliasInputs = frame(mock, 1, 1);
  const submitCount = mock.submissions.length;
  const aliasResult = taa.submitFrame({ ...aliasInputs, currentColor: initial.outputColor });
  assert.equal(aliasResult.bypassed, true);
  assert.equal(aliasResult.outputColor, initial.outputColor);
  assert.equal(mock.submissions.length, submitCount);
  assert.equal(taa.historyValid, false);

  taa.reset();
  const afterReset = taa.submitFrame(frame(mock, 1, 1));
  assert.equal(afterReset.historyUsed, false);

  const aliased = frame(mock, 1, 1);
  const duplicateInputResult = taa.submitFrame({
    currentColor: aliased.currentColor,
    currentDepth: aliased.currentColor,
    motion: aliased.motion,
  });
  assert.equal(duplicateInputResult.bypassed, true);
  assert.equal(duplicateInputResult.outputColor, aliased.currentColor);

  const invalid = frame(mock, 1, 1);
  const invalidDepth = invalid.currentDepth as unknown as FakeBuffer;
  Object.defineProperty(invalidDepth, 'usage', { value: 0x80, configurable: true });
  const rejected = taa.submitFrame(invalid);
  assert.equal(rejected.bypassed, true);
  assert.equal(rejected.outputColor, invalid.currentColor);
  assert.equal(taa.historyValid, false);
  const recovered = taa.submitFrame(frame(mock, 1, 1));
  assert.equal(recovered.bypassed, false);
  assert.equal(recovered.historyUsed, false);
  await taa.dispose();
});

test('resize is fenced, retains old resources until swap, and first new frame resets history', async () => {
  const fence = deferred<void>();
  const mock = fakeDevice([fence.promise]);
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 2, height: 2 });
  const oldColors = [mock.buffers[0]!, mock.buffers[2]!];
  taa.submitFrame(frame(mock, 2, 2));
  const resize = taa.resize(3, 2);
  for (let i = 0; i < 20 && !mock.events.includes('fence'); i++) await new Promise(resolve => setImmediate(resolve));
  assert.equal(mock.events.includes('fence'), true);
  assert.equal(taa.status, 'resizing');
  assert.ok(oldColors.every(buffer => !buffer.destroyed));
  const bypassInput = frame(mock, 2, 2);
  const bypass = taa.submitFrame(bypassInput);
  assert.equal(bypass.bypassed, true);
  assert.equal(bypass.outputColor, bypassInput.currentColor);
  fence.resolve();
  assert.equal(await resize, true);
  assert.equal(taa.width, 3);
  assert.equal(taa.height, 2);
  assert.ok(oldColors.every(buffer => buffer.destroyed));
  assert.equal(taa.historyValid, false);
  const firstNew = taa.submitFrame(frame(mock, 3, 2));
  assert.equal(firstNew.historyUsed, false);
  await taa.dispose();
});

test('failed candidate allocation keeps current resources active and reports error', async () => {
  const mock = fakeDevice();
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 1, height: 1 });
  const original = mock.buffers.slice(0, 4);
  mock.failNextBuffer();
  assert.equal(await taa.resize(2, 1), false);
  assert.match(String(taa.error), /injected OOM/);
  assert.equal(taa.width, 1);
  assert.equal(taa.status, 'ready');
  assert.ok(original.every(buffer => !buffer.destroyed));
  assert.equal(mock.scopeDepth, 0);
  await taa.dispose();
});

test('device loss destroys owned ping-pong and uniform resources and bypasses', async () => {
  const mock = fakeDevice();
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 1, height: 1 });
  const owned = mock.buffers.slice(0, 5);
  mock.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(taa.status, 'device-lost');
  assert.ok(owned.every(buffer => buffer.destroyed));
  const source = frame(mock, 1, 1);
  const result = taa.submitFrame(source);
  assert.equal(result.bypassed, true);
  assert.equal(result.outputColor, source.currentColor);
  await taa.dispose();
});

test('dispose waits for submitted work before releasing owned buffers', async () => {
  const fence = deferred<void>();
  const mock = fakeDevice([fence.promise]);
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 1, height: 1 });
  const owned = mock.buffers.slice(0, 5);
  taa.submitFrame(frame(mock, 1, 1));
  const disposed = taa.dispose();
  assert.equal(taa.status, 'disposed');
  assert.ok(owned.every(buffer => !buffer.destroyed));
  const duplicateDispose = taa.dispose();
  assert.strictEqual(duplicateDispose, disposed);
  fence.resolve();
  await duplicateDispose;
  assert.ok(owned.every(buffer => buffer.destroyed));
});

test('dispose waits for deferred resize allocation scopes and releases active plus candidate resources', async () => {
  const popGate = deferred<void>();
  const mock = fakeDevice();
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 1, height: 1 });
  assert.equal(taa.ownedBytes, 40);
  mock.holdScopePops(popGate.promise);

  const resize = taa.resize(2, 1);
  for (let i = 0; i < 20 && mock.buffers.length < 9; i++) await new Promise(resolve => setImmediate(resolve));
  assert.equal(mock.buffers.length, 9);
  assert.equal(mock.scopeDepth, 0);
  assert.equal(taa.ownedBytes, 120);

  let disposeSettled = false;
  const disposing = taa.dispose().then(() => { disposeSettled = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(disposeSettled, false);
  assert.ok(mock.buffers.slice(0, 9).some(buffer => !buffer.destroyed));

  popGate.resolve();
  assert.equal(await resize, false);
  await disposing;
  assert.equal(disposeSettled, true);
  assert.equal(taa.ownedBytes, 0);
  assert.ok(mock.buffers.slice(0, 9).every(buffer => buffer.destroyed));
});

test('device loss during deferred resize allocation releases active and candidate accounting', async () => {
  const popGate = deferred<void>();
  const mock = fakeDevice();
  const taa = await createTerraTaaHistoryGpuController(mock.device, { width: 1, height: 1 });
  mock.holdScopePops(popGate.promise);

  const resize = taa.resize(2, 1);
  for (let i = 0; i < 20 && mock.buffers.length < 9; i++) await new Promise(resolve => setImmediate(resolve));
  assert.equal(mock.buffers.length, 9);
  assert.equal(taa.ownedBytes, 120);

  mock.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(taa.status, 'device-lost');
  assert.equal(taa.ownedBytes, 0);
  assert.ok(mock.buffers.slice(0, 9).every(buffer => buffer.destroyed));

  popGate.resolve();
  assert.equal(await resize, false);
  assert.equal(taa.ownedBytes, 0);
  await taa.dispose();
  assert.ok(mock.buffers.slice(0, 9).every(buffer => buffer.destroyed));
});

test('memory and device limits reject before GPU allocations', async () => {
  const mock = fakeDevice();
  Object.defineProperty(mock.device.limits, 'maxStorageBufferBindingSize', { value: 8, configurable: true });
  await assert.rejects(
    createTerraTaaHistoryGpuController(mock.device, { width: 2, height: 2 }),
    /history buffers exceed/,
  );
  assert.equal(mock.buffers.length, 0);
  assert.equal(TERRA_TAA_HISTORY_MAX_SET_BYTES, 40 * 1_048_576);
});
