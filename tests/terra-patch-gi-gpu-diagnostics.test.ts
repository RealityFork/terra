import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraPatchGiGpuDiagnostics,
  TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS,
} from '../src/terra/gi/patch/patch-gi-gpu-diagnostics.ts';

interface Deferred<T> {
  readonly promise: Promise<T>;
  resolve(value: T): void;
  reject(error: unknown): void;
}
function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function flushPromises(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

function mockDevice(options: {
  timestamp?: boolean; synchronousMapThrow?: boolean; failFirstScope?: boolean; failBufferAt?: number;
} = {}) {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { QUERY_RESOLVE: 0x0200, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 1 },
  });
  Object.defineProperty(globalThis, 'GPUMapMode', {
    configurable: true,
    value: { READ: 1 },
  });
  const events: string[] = [];
  const buffers: Array<{
    usage: number;
    destroyCount: number;
    mapped: boolean;
    ticks: bigint[];
    destroy(): void;
    mapAsync(mode: number, offset: number, size: number): Promise<void>;
    getMappedRange(offset?: number, size?: number): ArrayBuffer;
    unmap(): void;
  }> = [];
  const mapWaiters: Deferred<void>[] = [];
  const destroyedQueries: number[] = [];
  const scopes: string[] = [];
  let loseDevice!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { loseDevice = resolve; });
  const device = {
    features: { has: (name: string) => name === 'timestamp-query' && options.timestamp !== false },
    lost,
    pushErrorScope(filter: GPUErrorFilter) {
      if (options.failFirstScope && scopes.length === 0) throw new Error('scope unavailable');
      scopes.push(filter);
      events.push('push:' + filter);
    },
    popErrorScope() { const filter = scopes.pop(); events.push('pop:' + filter); return Promise.resolve(null); },
    createQuerySet(descriptor: GPUQuerySetDescriptor) {
      events.push('query:' + descriptor.count);
      let destroyed = 0;
      return { destroy() { destroyed += 1; destroyedQueries.push(destroyed); } };
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      if (options.failBufferAt === buffers.length + 1) throw new Error('mock allocation failure');
      const buffer = {
        usage: descriptor.usage,
        destroyCount: 0,
        mapped: false,
        ticks: [0n, 5n, 5n, 13n, 13n, 18n, 18n, 40n],
        destroy() { this.destroyCount += 1; },
        mapAsync(mode: number, offset: number, size: number) {
          events.push('map:' + mode + ':' + offset + ':' + size);
          if (options.synchronousMapThrow) throw new Error('sync map failure');
          const wait = deferred<void>();
          mapWaiters.push(wait);
          return wait.promise.then(() => { this.mapped = true; });
        },
        getMappedRange() {
          const result = new ArrayBuffer(64);
          new BigUint64Array(result).set(this.ticks);
          return result;
        },
        unmap() { this.mapped = false; events.push('unmap'); },
      };
      buffers.push(buffer);
      return buffer;
    },
  } as unknown as GPUDevice;
  return {
    device,
    events,
    buffers,
    mapWaiters,
    destroyedQueries,
    scopeDepth: () => scopes.length,
    resolveMaps() { for (const waiter of mapWaiters.splice(0)) waiter.resolve(); },
    lose() { loseDevice({ message: 'mock loss' } as GPUDeviceLostInfo); },
  };
}

test('timestamp diagnostics explicitly report unavailable when the feature was not enabled', async () => {
  const mock = mockDevice({ timestamp: false });
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device);
  assert.equal(diagnostics.enabled, false);
  assert.match(diagnostics.unavailableReason ?? '', /timestamp-query/);
  assert.deepEqual(diagnostics.reserve(0), {
    status: 'unavailable',
    reason: diagnostics.unavailableReason,
  });
  assert.deepEqual(diagnostics.poll(0), []);
  diagnostics.dispose();
});

test('diagnostic setup failure to open optional scopes degrades to unavailable', async () => {
  const mock = mockDevice({ failFirstScope: true });
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device);
  assert.equal(diagnostics.enabled, false);
  assert.match(diagnostics.unavailableReason ?? '', /scope unavailable/);
  assert.equal(mock.scopeDepth(), 0);
  diagnostics.dispose();
});

test('partial diagnostic allocation is cleaned and degrades to unavailable', async () => {
  const mock = mockDevice({ failBufferAt: 2 });
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device, { readbackSlots: 1 });
  assert.equal(diagnostics.enabled, false);
  assert.match(diagnostics.unavailableReason ?? '', /mock allocation failure/);
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0]?.destroyCount, 1);
  assert.deepEqual(mock.destroyedQueries, [1]);
  assert.equal(mock.scopeDepth(), 0);
  diagnostics.dispose();
});

test('query scopes are popped synchronously in LIFO order before setup awaits', async () => {
  const mock = mockDevice();
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device, { readbackSlots: 2 });
  assert.equal(mock.scopeDepth(), 0);
  assert.deepEqual(mock.events.filter(event => event.startsWith('push:') || event.startsWith('pop:')), [
    'push:out-of-memory',
    'push:validation',
    'pop:validation',
    'pop:out-of-memory',
  ]);
  assert.equal(diagnostics.readbackSlots, 2);
  diagnostics.dispose();
});

test('four pass timestamps resolve into an asynchronous bounded readback result', async () => {
  const mock = mockDevice();
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device, {
    readbackSlots: 1,
    maxAgeFrames: 4,
  });
  const reservation = diagnostics.reserve(7);
  assert.equal('slotIndex' in reservation, true);
  if (!('slotIndex' in reservation)) throw new Error('expected a slot reservation');
  const writes = TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS.map((_, index) =>
    diagnostics.timestampWrites(reservation, index));
  assert.deepEqual(writes.map(item => [item.beginningOfPassWriteIndex, item.endOfPassWriteIndex]), [
    [0, 1], [2, 3], [4, 5], [6, 7],
  ]);
  const encoderEvents: string[] = [];
  const encoder = {
    resolveQuerySet(_query: GPUQuerySet, first: number, count: number, _buffer: GPUBuffer, offset: number) {
      encoderEvents.push('resolve:' + first + ':' + count + ':' + offset);
    },
    copyBufferToBuffer(_source: GPUBuffer, _sourceOffset: number, _target: GPUBuffer, _targetOffset: number, size: number) {
      encoderEvents.push('copy:' + size);
    },
  } as unknown as GPUCommandEncoder;
  diagnostics.encodeResolve(reservation, encoder);
  diagnostics.submitted(reservation);
  assert.deepEqual(encoderEvents, ['resolve:0:8:0', 'copy:64']);
  assert.equal(mock.mapWaiters.length, 1);
  assert.deepEqual(diagnostics.poll(7), []);
  assert.deepEqual(diagnostics.reserve(8), {
    status: 'dropped',
    reason: 'timestamp readback ring is full',
  });
  mock.resolveMaps();
  await flushPromises();
  const result = diagnostics.poll(8);
  assert.equal(result.length, 1);
  assert.deepEqual(result[0], {
    status: 'available',
    frameIndex: 7,
    unit: 'nanoseconds',
    passes: [
      { label: 'solve', durationNanoseconds: 5 },
      { label: 'temporal', durationNanoseconds: 8 },
      { label: 'spatial', durationNanoseconds: 5 },
      { label: 'interpolation', durationNanoseconds: 22 },
    ],
  });
  assert.equal(mock.events.filter(event => event === 'unmap').length, 1);
  diagnostics.dispose();
});

test('stale in-flight readbacks are reported once and do not block later slots', async () => {
  const mock = mockDevice();
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device, {
    readbackSlots: 1,
    maxAgeFrames: 0,
  });
  const reservation = diagnostics.reserve(0);
  if (!('slotIndex' in reservation)) throw new Error('expected a slot reservation');
  diagnostics.submitted(reservation);
  assert.deepEqual(diagnostics.poll(2), [{ status: 'stale', frameIndex: 0, ageFrames: 2 }]);
  assert.deepEqual(diagnostics.poll(2), []);
  mock.resolveMaps();
  await flushPromises();
  assert.deepEqual(diagnostics.poll(2), []);
  assert.equal('slotIndex' in diagnostics.reserve(3), true);
  diagnostics.dispose();
});

test('synchronous map failure becomes unavailable instead of escaping into frame submission', async () => {
  const mock = mockDevice({ synchronousMapThrow: true });
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device);
  const reservation = diagnostics.reserve(3);
  if (!('slotIndex' in reservation)) throw new Error('expected a slot reservation');
  assert.doesNotThrow(() => diagnostics.submitted(reservation));
  const result = diagnostics.poll(3);
  assert.equal(result.length, 1);
  assert.equal(result[0]?.status, 'unavailable');
  if (result[0]?.status === 'unavailable') assert.match(result[0].reason, /sync map failure/);
  diagnostics.dispose();
});

test('device loss reports unavailable without waiting for a pending map, then frees it when mapping settles', async () => {
  const mock = mockDevice();
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device, { readbackSlots: 1 });
  const reservation = diagnostics.reserve(4);
  if (!('slotIndex' in reservation)) throw new Error('expected a slot reservation');
  diagnostics.submitted(reservation);
  mock.lose();
  await flushPromises();
  const unavailable = diagnostics.poll(4);
  assert.deepEqual(unavailable, [{
    status: 'unavailable',
    frameIndex: 4,
    reason: 'device was lost during timestamp readback',
  }]);
  assert.deepEqual(diagnostics.poll(4), []);
  mock.resolveMaps();
  await flushPromises();
  assert.deepEqual(diagnostics.poll(4), []);
  assert.deepEqual(diagnostics.reserve(5), {
    status: 'unavailable',
    reason: 'device was lost',
  });
  diagnostics.dispose();
});

test('a reserved frame cannot record GPU commands after diagnostics disposal', async () => {
  const mock = mockDevice();
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device, { readbackSlots: 1 });
  const reservation = diagnostics.reserve(12);
  if (!('slotIndex' in reservation)) throw new Error('expected a slot reservation');
  diagnostics.dispose();

  let encoderCalls = 0;
  const encoder = {
    resolveQuerySet() { encoderCalls += 1; },
    copyBufferToBuffer() { encoderCalls += 1; },
  } as unknown as GPUCommandEncoder;
  assert.throws(() => diagnostics.timestampWrites(reservation, 0), /disposed/);
  assert.throws(() => diagnostics.encodeResolve(reservation, encoder), /disposed/);
  assert.equal(encoderCalls, 0);
  assert.ok(mock.buffers.every(buffer => buffer.destroyCount === 1));
});

test('dispose is idempotent and destroys every bounded slot resource once', async () => {
  const mock = mockDevice();
  const diagnostics = await createTerraPatchGiGpuDiagnostics(mock.device, { readbackSlots: 2 });
  diagnostics.dispose();
  diagnostics.dispose();
  assert.equal(mock.buffers.length, 4);
  assert.ok(mock.buffers.every(buffer => buffer.destroyCount === 1));
  assert.deepEqual(mock.destroyedQueries, [1, 1]);
  assert.deepEqual(diagnostics.reserve(1), {
    status: 'unavailable',
    reason: 'timestamp diagnostics are disposed',
  });
});
