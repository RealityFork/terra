import assert from 'node:assert/strict';
import test from 'node:test';
import { createGpuTimingProfiler, GpuTimingError } from '../src/terra/gpu/gpu-timing.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

function mockDevice(options: {
  readonly timestampQuery?: boolean;
  readonly ticks?: readonly bigint[];
  readonly mapGate?: Promise<void>;
  readonly popGate?: Promise<void>;
  readonly validationError?: GPUError | null;
  readonly allocationValidationError?: GPUError | null;
  readonly allocationOutOfMemoryError?: GPUError | null;
  readonly failCreateBufferAt?: number;
} = {}) {
  const lost = deferred<GPUDeviceLostInfo>();
  const buffers: Array<{
    descriptor: GPUBufferDescriptor;
    destroyed: number;
    mapState: GPUBufferMapState;
    mapAsyncCalls: number;
    unmapCalls: number;
    getMappedRange: () => ArrayBuffer;
    mapAsync: () => Promise<void>;
    unmap: () => void;
    destroy: () => void;
  }> = [];
  let querySetDescriptor: GPUQuerySetDescriptor | undefined;
  let querySetDestroyed = 0;
  let createBufferCalls = 0;
  let submitCount = 0;
  let pushScopes = 0;
  let popScopes = 0;
  const errorScopeStack: string[] = [];
  let allocationScopePops = 0;
  const values = new BigUint64Array(options.ticks ?? []);
  const device = {
    features: new Set(options.timestampQuery === false ? [] : ['timestamp-query']),
    lost: lost.promise,
    pushErrorScope(filter: string) { pushScopes += 1; errorScopeStack.push(filter); },
    async popErrorScope() {
      popScopes += 1;
      const filter = errorScopeStack.pop();
      if (allocationScopePops < 2) {
        allocationScopePops += 1;
        return filter === 'validation'
          ? options.allocationValidationError ?? null
          : options.allocationOutOfMemoryError ?? null;
      }
      await options.popGate;
      return options.validationError ?? null;
    },
    createQuerySet(descriptor: GPUQuerySetDescriptor) {
      querySetDescriptor = descriptor;
      return { destroy() { querySetDestroyed += 1; } };
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      createBufferCalls += 1;
      if (createBufferCalls === options.failCreateBufferAt) throw new Error('mock buffer allocation failed');
      const buffer = {
        descriptor,
        destroyed: 0,
        mapState: 'unmapped' as GPUBufferMapState,
        mapAsyncCalls: 0,
        unmapCalls: 0,
        async mapAsync() {
          buffer.mapAsyncCalls += 1;
          buffer.mapState = 'pending';
          await options.mapGate;
          buffer.mapState = 'mapped';
        },
        getMappedRange() {
          const copy = new ArrayBuffer(descriptor.size);
          new BigUint64Array(copy).set(values.subarray(0, copy.byteLength / 8));
          return copy;
        },
        unmap() { buffer.unmapCalls += 1; buffer.mapState = 'unmapped'; },
        destroy() { buffer.destroyed += 1; },
      };
      buffers.push(buffer);
      return buffer;
    },
    queue: { submit() { submitCount += 1; } },
  } as unknown as GPUDevice;
  return {
    device,
    lost,
    buffers,
    get querySetDescriptor() { return querySetDescriptor; },
    get querySetDestroyed() { return querySetDestroyed; },
    get createBufferCalls() { return createBufferCalls; },
    get submitCount() { return submitCount; },
    get pushScopes() { return pushScopes; },
    get popScopes() { return popScopes; },
  };
}

function mockEncoder() {
  const calls: unknown[][] = [];
  return {
    encoder: {
      resolveQuerySet(...args: unknown[]) { calls.push(['resolve', ...args]); },
      copyBufferToBuffer(...args: unknown[]) { calls.push(['copy', ...args]); },
      finish() { calls.push(['finish']); return {}; },
    } as unknown as GPUCommandEncoder,
    calls,
  };
}

test('returns honest N/A and allocates nothing when timestamp-query is unavailable', async () => {
  const mock = mockDevice({ timestampQuery: false });
  const profiler = await createGpuTimingProfiler(mock.device);
  assert.equal(profiler.status, 'unavailable');
  assert.equal(profiler.reservePass('draw'), undefined);
  assert.deepEqual(await profiler.resolveAndReadAsync(mockEncoder().encoder), {
    status: 'unavailable',
    reason: 'timestamp-query feature is not enabled on this device',
  });
  assert.equal(mock.querySetDescriptor, undefined);
  assert.equal(mock.buffers.length, 0);
  profiler.dispose();
  assert.equal(profiler.status, 'disposed');
});

test('allocates bounded query storage and returns asynchronous GPU timestamp deltas', async () => {
  const mock = mockDevice({ ticks: [100n, 350n, 1_000n, 1_600n] });
  const profiler = await createGpuTimingProfiler(mock.device, { maxPasses: 2 });
  assert.equal(profiler.status, 'supported');
  assert.deepEqual(mock.querySetDescriptor, { type: 'timestamp', count: 4, label: 'Terra GPU timestamp queries' });
  const first = profiler.reservePass('compute');
  const second = profiler.reservePass('render');
  assert.equal(first?.querySet, second?.querySet);
  assert.equal(first?.beginningOfPassWriteIndex, 0);
  assert.equal(first?.endOfPassWriteIndex, 1);
  assert.equal(second?.beginningOfPassWriteIndex, 2);
  assert.equal(second?.endOfPassWriteIndex, 3);
  assert.equal(profiler.reservePass('extra'), undefined);

  const { encoder, calls } = mockEncoder();
  const result = await profiler.resolveAndReadAsync(encoder);
  assert.deepEqual(result, {
    status: 'available',
    unit: 'nanoseconds',
    passes: [
      { label: 'compute', durationNanoseconds: 250 },
      { label: 'render', durationNanoseconds: 600 },
    ],
  });
  assert.equal(mock.submitCount, 1);
  assert.equal(mock.pushScopes, 3);
  assert.equal(mock.popScopes, 3);
  assert.deepEqual(calls.map((call) => call[0]), ['resolve', 'copy', 'finish']);
  assert.equal(mock.buffers[1]!.mapAsyncCalls, 1);
  assert.equal(mock.buffers[1]!.unmapCalls, 1);
  assert.equal(mock.buffers[0]!.descriptor.size, 32);
  assert.equal(mock.buffers[1]!.descriptor.size, 32);
  await assert.rejects(profiler.resolveAndReadAsync(mockEncoder().encoder), /already been submitted/);
  profiler.resetBatch();
  assert.ok(profiler.reservePass('next'));
  profiler.dispose();
});

test('does not block a caller frame on mapping and rejects concurrent resolve/reset', async () => {
  const gate = deferred<void>();
  const mock = mockDevice({ ticks: [10n, 20n], mapGate: gate.promise });
  const profiler = await createGpuTimingProfiler(mock.device, { maxPasses: 1 });
  profiler.reservePass('pass');
  const pending = profiler.resolveAndReadAsync(mockEncoder().encoder);
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(mock.submitCount, 1);
  assert.equal(mock.buffers[1]!.mapState, 'pending');
  assert.throws(() => profiler.resetBatch(), /in flight/);
  await assert.rejects(profiler.resolveAndReadAsync(mockEncoder().encoder), /already in flight/);
  gate.resolve();
  assert.deepEqual(await pending, {
    status: 'available',
    unit: 'nanoseconds',
    passes: [{ label: 'pass', durationNanoseconds: 10 }],
  });
  profiler.dispose();
});

test('device loss during asynchronous map makes results unavailable', async () => {
  const gate = deferred<void>();
  const mock = mockDevice({ ticks: [20n, 30n], mapGate: gate.promise });
  const profiler = await createGpuTimingProfiler(mock.device);
  profiler.reservePass('draw');
  const pending = profiler.resolveAndReadAsync(mockEncoder().encoder);
  await Promise.resolve();
  mock.lost.resolve({ reason: 'unknown', message: 'device removed' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.equal(profiler.status, 'lost');
  gate.resolve();
  assert.deepEqual(await pending, {
    status: 'unavailable',
    reason: 'device was lost during timestamp readback',
  });
  assert.throws(() => profiler.reservePass('after loss'), /lost/);
  profiler.dispose();
});

test('dispose during pending validation prevents submit and map after the scope resolves', async () => {
  const gate = deferred<void>();
  const mock = mockDevice({ ticks: [5n, 9n], popGate: gate.promise });
  const profiler = await createGpuTimingProfiler(mock.device, { maxPasses: 1 });
  profiler.reservePass('draw');
  const pending = profiler.resolveAndReadAsync(mockEncoder().encoder);
  assert.equal(mock.popScopes, 3);
  profiler.dispose();
  gate.resolve();
  assert.deepEqual(await pending, {
    status: 'unavailable',
    reason: 'timestamp profiler was disposed during readback',
  });
  assert.equal(mock.submitCount, 0);
  assert.equal(mock.buffers[1]!.mapAsyncCalls, 0);
});

test('device loss during pending validation prevents submit and map after the scope resolves', async () => {
  const gate = deferred<void>();
  const mock = mockDevice({ ticks: [5n, 9n], popGate: gate.promise });
  const profiler = await createGpuTimingProfiler(mock.device, { maxPasses: 1 });
  profiler.reservePass('draw');
  const pending = profiler.resolveAndReadAsync(mockEncoder().encoder);
  mock.lost.resolve({ reason: 'unknown', message: 'device removed' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.equal(profiler.status, 'lost');
  gate.resolve();
  assert.deepEqual(await pending, {
    status: 'unavailable',
    reason: 'device was lost during timestamp readback',
  });
  assert.equal(mock.submitCount, 0);
  assert.equal(mock.buffers[1]!.mapAsyncCalls, 0);
  profiler.dispose();
});

test('equal timestamps are valid zero while reversed timestamps are unavailable', async () => {
  const zeroMock = mockDevice({ ticks: [42n, 42n] });
  const zeroProfiler = await createGpuTimingProfiler(zeroMock.device, { maxPasses: 1 });
  zeroProfiler.reservePass('zero');
  assert.deepEqual(await zeroProfiler.resolveAndReadAsync(mockEncoder().encoder), {
    status: 'available',
    unit: 'nanoseconds',
    passes: [{ label: 'zero', durationNanoseconds: 0 }],
  });
  zeroProfiler.dispose();

  const reversedMock = mockDevice({ ticks: [43n, 42n] });
  const reversedProfiler = await createGpuTimingProfiler(reversedMock.device, { maxPasses: 1 });
  reversedProfiler.reservePass('reset');
  assert.deepEqual(await reversedProfiler.resolveAndReadAsync(mockEncoder().encoder), {
    status: 'unavailable',
    reason: 'timestamp reset or negative delta detected for "reset"',
  });
  assert.equal(reversedMock.buffers[1]!.unmapCalls, 1);
  reversedProfiler.dispose();
});

test('validation failure is surfaced and resources dispose idempotently', async () => {
  const validationError = { message: 'bad resolve' } as GPUError;
  const mock = mockDevice({ ticks: [1n, 2n], validationError });
  const profiler = await createGpuTimingProfiler(mock.device, { maxPasses: 1 });
  profiler.reservePass('draw');
  await assert.rejects(profiler.resolveAndReadAsync(mockEncoder().encoder), /validation failed: bad resolve/);
  assert.equal(mock.submitCount, 0);
  assert.equal(mock.popScopes, 3);
  profiler.dispose();
  profiler.dispose();
  assert.equal(profiler.status, 'disposed');
  assert.equal(mock.querySetDestroyed, 1);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1, 1]);
  assert.throws(() => profiler.reservePass('after dispose'), /disposed/);
});

test('cleans up partially allocated GPU resources when construction fails', async () => {
  const mock = mockDevice({ failCreateBufferAt: 2 });
  await assert.rejects(createGpuTimingProfiler(mock.device, { maxPasses: 1 }), /mock buffer allocation failed/);
  assert.equal(mock.querySetDestroyed, 1);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1]);
  assert.equal(mock.createBufferCalls, 2);
});

test('captures asynchronous validation and out-of-memory errors during resource creation', async () => {
  for (const [options, expected] of [
    [{ allocationValidationError: { message: 'invalid query allocation' } as GPUError }, /creation validation failed: invalid query allocation/],
    [{ allocationOutOfMemoryError: { message: 'allocation exhausted' } as GPUError }, /creation out-of-memory failed: allocation exhausted/],
  ] as const) {
    const mock = mockDevice(options);
    await assert.rejects(createGpuTimingProfiler(mock.device, { maxPasses: 1 }), expected);
    assert.equal(mock.querySetDestroyed, 1);
    assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1, 1]);
    assert.equal(mock.pushScopes, 2);
    assert.equal(mock.popScopes, 2);
  }
});

test('validates the pass limit and non-empty labels', async () => {
  const mock = mockDevice();
  await assert.rejects(createGpuTimingProfiler(mock.device, { maxPasses: 0 }), GpuTimingError);
  const profiler = await createGpuTimingProfiler(mock.device, { maxPasses: 1 });
  assert.throws(() => profiler.reservePass('  '), /non-empty/);
  assert.ok(profiler.reservePass('valid'));
  profiler.dispose();
});
