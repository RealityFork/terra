import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerHiZGpuDiagnostics,
  VIEWER_HIZ_DIAGNOSTIC_INDIRECT_STRIDE_BYTES,
} from '../src/terra/viewer/geometry/viewer-hiz-gpu-diagnostics.ts';

function installGpuConstants(): void {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { COPY_SRC: 4, COPY_DST: 8, INDIRECT: 256, MAP_READ: 1 },
  });
  Object.defineProperty(globalThis, 'GPUMapMode', { configurable: true, value: { READ: 1 } });
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function mockDevice() {
  const buffers: Array<{
    size: number;
    usage: number;
    data: ArrayBuffer;
    mapped: boolean;
    mapCalls: number;
    destroyed: number;
  }> = [];
  const lost = deferred<GPUDeviceLostInfo>();
  const device = {
    limits: { maxBufferSize: 1024 * 1024 },
    lost: lost.promise,
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer(descriptor: GPUBufferDescriptor) {
      const state = {
        size: descriptor.size,
        usage: descriptor.usage,
        data: new ArrayBuffer(descriptor.size),
        mapped: false,
        mapCalls: 0,
        destroyed: 0,
      };
      buffers.push(state);
      return {
        size: state.size,
        usage: state.usage,
        destroy() { state.destroyed += 1; },
        async mapAsync() { state.mapCalls += 1; state.mapped = true; },
        getMappedRange() { assert.equal(state.mapped, true); return state.data; },
        unmap() { state.mapped = false; },
      };
    },
  } as unknown as GPUDevice;
  return { device, buffers, lost };
}

function makeCommandBuffer(clusterCount: number): GPUBuffer {
  return {
    size: clusterCount * VIEWER_HIZ_DIAGNOSTIC_INDIRECT_STRIDE_BYTES,
    usage: 4 | 256,
  } as GPUBuffer;
}

function putCommand(buffer: ArrayBuffer, index: number, indexCount: number, instanceCount: number): void {
  const view = new DataView(buffer);
  const offset = index * VIEWER_HIZ_DIAGNOSTIC_INDIRECT_STRIDE_BYTES;
  view.setUint32(offset, indexCount, true);
  view.setUint32(offset + 4, instanceCount, true);
}

test('diagnostics parses actual indexed-indirect instance counts and triangle totals asynchronously', async () => {
  installGpuConstants();
  const mock = mockDevice();
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, {
    clusterCount: 3,
    maxReadbackSlots: 1,
  });
  const copies: unknown[][] = [];
  const ticket = diagnostics.encode({
    copyBufferToBuffer(...args: unknown[]) { copies.push(args); },
  } as unknown as GPUCommandEncoder, makeCommandBuffer(3))!;
  assert.equal(copies.length, 1);
  assert.equal(copies[0]![4], 3 * VIEWER_HIZ_DIAGNOSTIC_INDIRECT_STRIDE_BYTES);

  putCommand(mock.buffers[0]!.data, 0, 3, 1);
  putCommand(mock.buffers[0]!.data, 1, 6, 0);
  putCommand(mock.buffers[0]!.data, 2, 12, 2);

  const completion = deferred<void>();
  let settled = false;
  const samplePromise = ticket.collectAfterSubmission(completion.promise).then(sample => {
    settled = true;
    return sample;
  });
  await Promise.resolve();
  assert.equal(settled, false);
  assert.equal(mock.buffers[0]!.mapCalls, 0);
  completion.resolve();
  const sample = await samplePromise;
  assert.equal(sample.clusterCount, 3);
  assert.equal(sample.visibleClusterCount, 2);
  assert.equal(sample.culledClusterCount, 1);
  assert.equal(sample.submittedTriangleCount, 9);
  assert.equal(mock.buffers[0]!.mapped, false);
  diagnostics.dispose();
});

test('LOD breakdown uses GPU indexCount for each selected level and snapshots per-command metadata', async () => {
  installGpuConstants();
  const mock = mockDevice();
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, {
    clusterCount: 4,
    maxReadbackSlots: 1,
  });
  const encoder = { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder;
  const levels = new Uint8Array([0, 2, 1, 2]);
  const ticket = diagnostics.encode(encoder, makeCommandBuffer(4), levels)!;
  levels.fill(31);
  putCommand(mock.buffers[0]!.data, 0, 300, 1);
  putCommand(mock.buffers[0]!.data, 1, 120, 0);
  putCommand(mock.buffers[0]!.data, 2, 180, 1);
  putCommand(mock.buffers[0]!.data, 3, 60, 2);
  const sample = await ticket.collectAfterSubmission(Promise.resolve());

  assert.equal(sample.visibleClusterCount, 3);
  assert.equal(sample.culledClusterCount, 1);
  assert.equal(sample.submittedTriangleCount, 200);
  assert.deepEqual(sample.lodLevels, [
    { levelIndex: 0, commandCount: 1, visibleCommandCount: 1, culledCommandCount: 0, submittedTriangleCount: 100 },
    { levelIndex: 1, commandCount: 1, visibleCommandCount: 1, culledCommandCount: 0, submittedTriangleCount: 60 },
    { levelIndex: 2, commandCount: 2, visibleCommandCount: 1, culledCommandCount: 1, submittedTriangleCount: 40 },
  ]);
  assert.equal(Object.isFrozen(sample.lodLevels), true);
  assert.ok(sample.lodLevels?.every(Object.isFrozen));
  diagnostics.dispose();
});

test('invalid LOD command metadata is rejected before recording a diagnostic copy', async () => {
  installGpuConstants();
  const mock = mockDevice();
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, {
    clusterCount: 2,
    maxReadbackSlots: 1,
  });
  const source = makeCommandBuffer(2);
  let copyCount = 0;
  const encoder = { copyBufferToBuffer() { copyCount += 1; } } as unknown as GPUCommandEncoder;
  assert.throws(() => diagnostics.encode(encoder, source, [0]), /one level for each indirect record/);
  assert.throws(() => diagnostics.encode(encoder, source, [0, 32]), /integers in \[0, 31\]/);
  assert.throws(() => diagnostics.encode(encoder, source, [0, 1.5]), /integers in \[0, 31\]/);
  assert.equal(copyCount, 0);
  diagnostics.dispose();
});

test('diagnostics rejects incomplete triangle-list indexCount instead of reporting fractional triangles', async () => {
  installGpuConstants();
  const mock = mockDevice();
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, { clusterCount: 1, maxReadbackSlots: 1 });
  const ticket = diagnostics.encode(
    { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder,
    makeCommandBuffer(1),
  )!;
  putCommand(mock.buffers[0]!.data, 0, 4, 1);
  await assert.rejects(
    ticket.collectAfterSubmission(Promise.resolve()),
    /indexCount is not a triangle-list count/,
  );
  assert.equal(mock.buffers[0]!.mapped, false);
  diagnostics.dispose();
});

test('a busy readback ring skips capture without waiting and discard releases an unsubmitted slot', async () => {
  installGpuConstants();
  const mock = mockDevice();
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, { clusterCount: 1, maxReadbackSlots: 1 });
  const encoder = { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder;
  const source = makeCommandBuffer(1);
  const ticket = diagnostics.encode(encoder, source)!;
  assert.equal(diagnostics.encode(encoder, source), undefined);
  assert.equal(diagnostics.droppedCaptureCount, 1);
  ticket.discard();
  assert.ok(diagnostics.encode(encoder, source));
  diagnostics.dispose();
});

test('invalid source and byte caps fail before readback allocations', async () => {
  installGpuConstants();
  const mock = mockDevice();
  await assert.rejects(
    createViewerHiZGpuDiagnostics(mock.device, {
      clusterCount: 3,
      maxReadbackSlots: 2,
      maxTotalReadbackBytes: 100,
    }),
    /maxTotalReadbackBytes/,
  );
  assert.equal(mock.buffers.length, 0);
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, { clusterCount: 1 });
  assert.throws(() => diagnostics.encode(
    { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder,
    { size: 20, usage: 4 } as GPUBuffer,
  ), /COPY_SRC\|INDIRECT/);
  diagnostics.dispose();
});

test('dispose while collection is pending rejects late result and destroys each readback once', async () => {
  installGpuConstants();
  const mock = mockDevice();
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, { clusterCount: 1, maxReadbackSlots: 2 });
  const ticket = diagnostics.encode(
    { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder,
    makeCommandBuffer(1),
  )!;
  const completion = deferred<void>();
  const pending = ticket.collectAfterSubmission(completion.promise);
  diagnostics.dispose();
  diagnostics.dispose();
  completion.resolve();
  await assert.rejects(pending, /disposed/);
  assert.deepEqual(mock.buffers.map(buffer => buffer.destroyed), [1, 1]);
  assert.throws(() => diagnostics.encode(
    { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder,
    makeCommandBuffer(1),
  ), /disposed|device-lost/);
});

test('device loss aborts pending asynchronous readback and idempotently destroys the ring', async () => {
  installGpuConstants();
  const mock = mockDevice();
  const diagnostics = await createViewerHiZGpuDiagnostics(mock.device, { clusterCount: 1, maxReadbackSlots: 1 });
  const ticket = diagnostics.encode(
    { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder,
    makeCommandBuffer(1),
  )!;
  const completion = deferred<void>();
  const pending = ticket.collectAfterSubmission(completion.promise);
  mock.lost.resolve({ reason: 'unknown', message: 'test device loss' } as GPUDeviceLostInfo);
  await mock.lost.promise;
  await Promise.resolve();
  await Promise.resolve();
  completion.resolve();
  await assert.rejects(pending, /disposed|device lost/);
  assert.equal(mock.buffers[0]!.destroyed, 1);
  assert.throws(() => diagnostics.encode(
    { copyBufferToBuffer() {} } as unknown as GPUCommandEncoder,
    makeCommandBuffer(1),
  ), /disposed|device-lost/);
});
