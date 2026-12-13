import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import {
  AttributeAwareLodGpuCacheError,
  AttributeAwareLodGpuGeometryCache,
} from '../src/terra/geometry/attribute-aware-lod-gpu-cache.ts';
import type { PreparedAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';

interface MockBuffer {
  readonly descriptor: { label?: string; size: number; usage: number };
  destroyed: boolean;
  destroy(): void;
}
interface MockDeviceControl {
  readonly device: GPUDevice;
  readonly buffers: MockBuffer[];
  readonly counters: { create: number; writes: number; scopesPushed: number; scopesPopped: number };
  resolveLost(info?: unknown): void;
  failCreateAt: number;
  failWriteAt: number;
  scopeError: unknown;
  onWrite?: () => void;
  openScopes: number;
  delayPops: boolean;
  unrelatedErrorsCaptured: number;
  resolveDelayedPops(): void;
  simulateUnrelatedDeviceError(): void;
}
function mockDevice(): MockDeviceControl {
  const buffers: MockBuffer[] = [];
  const counters = { create: 0, writes: 0, scopesPushed: 0, scopesPopped: 0 };
  let resolveLost!: (info: unknown) => void;
  const lost = new Promise<unknown>((resolve) => { resolveLost = resolve; });
  const delayedPops: Array<(error: GPUError | null) => void> = [];
  const control: MockDeviceControl = {
    device: undefined as unknown as GPUDevice,
    buffers,
    counters,
    resolveLost(info = { reason: 'destroyed', message: 'mock device lost' }) { resolveLost(info); },
    failCreateAt: 0,
    failWriteAt: 0,
    scopeError: null,
    openScopes: 0,
    delayPops: false,
    unrelatedErrorsCaptured: 0,
    resolveDelayedPops() {
      const result = control.scopeError ? control.scopeError as GPUError : null;
      for (const resolve of delayedPops.splice(0)) resolve(result);
    },
    simulateUnrelatedDeviceError() {
      if (control.openScopes > 0) control.unrelatedErrorsCaptured += 1;
    },
  };
  const device = {
    limits: { maxBufferSize: 64 * 1024 * 1024, maxVertexBufferArrayStride: 2048 },
    lost,
    createBuffer(descriptor: { label?: string; size: number; usage: number }): GPUBuffer {
      counters.create += 1;
      if (control.failCreateAt === counters.create) throw new Error('mock createBuffer failure');
      const buffer: MockBuffer = {
        descriptor,
        destroyed: false,
        destroy() { this.destroyed = true; },
      };
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, _data: ArrayBufferView): void {
        counters.writes += 1;
        if (control.failWriteAt === counters.writes) throw new Error('mock writeBuffer failure');
        control.onWrite?.();
      },
    },
    pushErrorScope(_filter: GPUErrorFilter): void {
      counters.scopesPushed += 1;
      control.openScopes += 1;
    },
    popErrorScope(): Promise<GPUError | null> {
      counters.scopesPopped += 1;
      control.openScopes -= 1;
      if (control.delayPops) {
        return new Promise((resolve) => { delayedPops.push(resolve); });
      }
      return Promise.resolve(control.scopeError ? control.scopeError as GPUError : null);
    },
  };
  control.device = device as unknown as GPUDevice;
  return control;
}

function preparedFixture(): PreparedAttributeAwareLodSet {
  const size = 7;
  const positions = new Float32Array(size * size * 3);
  const normals = new Float32Array(size * size * 3);
  const uvs = new Float32Array(size * size * 2);
  const colors = new Float32Array(size * size * 4);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const vertex = y * size + x, p = vertex * 3, uv = vertex * 2, c = vertex * 4;
    positions[p] = x;
    positions[p + 1] = y;
    positions[p + 2] = 0.1 * Math.sin(x * 0.7) * Math.cos(y * 0.5);
    normals[p + 2] = 1;
    uvs[uv] = x / (size - 1);
    uvs[uv + 1] = y / (size - 1);
    colors[c] = 0.6;
    colors[c + 1] = 0.7;
    colors[c + 2] = 0.8;
    colors[c + 3] = 1;
  }
  for (let y = 0; y < size - 1; y += 1) for (let x = 0; x < size - 1; x += 1) {
    const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
    indices.push(a, b, c, a, c, d);
  }
  const input = {
    positions,
    indices: new Uint32Array(indices),
    attributes: { NORMAL: normals, TEXCOORD_0: uvs, COLOR_0: colors },
  };
  const result = prepareAttributeAwareLods(input, { targetTriangleCounts: [60, 40, 20] });
  assert.equal(result.status, 'prepared');
  return result;
}

test('uploads each level once and reuses buffers for concurrent/shared acquires', async () => {
  const prepared = preparedFixture();
  const mock = mockDevice();
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device);
  const [first, second] = await Promise.all([cache.acquire(prepared), cache.acquire(prepared)]);
  assert.equal(mock.counters.create, prepared.levels.length * 2);
  assert.equal(mock.counters.writes, prepared.levels.length * 2);
  assert.equal(first.levelCount, prepared.levels.length);
  assert.equal(second.getLevel(1).vertexBuffer, first.getLevel(1).vertexBuffer);
  assert.equal(first.getLevel(0).vertexAttributes.map((attribute) => attribute.semantic).join(','), 'POSITION,NORMAL,TEXCOORD_0,COLOR_0');
  assert.equal(first.getLevel(0).vertexStride, 48);
  assert.equal(cache.stats.residentPrimitiveCount, 1);
  assert.equal(cache.stats.residentBytes, first.byteSize);

  first.release();
  assert.equal(mock.buffers.some((buffer) => buffer.destroyed), false);
  assert.doesNotThrow(() => second.getLevel(0));
  second.release();
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  assert.equal(cache.stats.residentPrimitiveCount, 0);
  assert.equal(cache.stats.residentBytes, 0);
});

test('cleans all partial allocations after createBuffer or writeBuffer failure and allows retry', async () => {
  for (const failMode of ['create', 'write'] as const) {
    const mock = mockDevice();
    const prepared = preparedFixture();
    const cache = new AttributeAwareLodGpuGeometryCache(mock.device);
    if (failMode === 'create') mock.failCreateAt = 3;
    else mock.failWriteAt = 3;
    await assert.rejects(cache.acquire(prepared), AttributeAwareLodGpuCacheError);
    assert.ok(mock.buffers.length > 0);
    assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
    assert.equal(cache.stats.residentBytes, 0);
    assert.equal(cache.stats.reservedBytes, 0);
    assert.equal(mock.counters.scopesPushed, mock.counters.scopesPopped);
    mock.failCreateAt = 0;
    mock.failWriteAt = 0;
    const handle = await cache.acquire(prepared);
    assert.equal(handle.levelCount, prepared.levels.length);
    handle.release();
    cache.dispose();
  }
});

test('enforces per-primitive byte budget before allocating any buffers', async () => {
  const mock = mockDevice();
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxBytesPerPrimitive: 1 });
  await assert.rejects(cache.acquire(preparedFixture()), /above the per-primitive GPU cache limit/);
  assert.equal(mock.counters.create, 0);
  assert.equal(cache.stats.residentBytes, 0);
});

test('dispose invalidates active handles and is idempotent', async () => {
  const mock = mockDevice();
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device);
  const handle = await cache.acquire(preparedFixture());
  cache.dispose();
  cache.dispose();
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  assert.throws(() => handle.getLevel(0), /released or invalid/);
  await assert.rejects(cache.acquire(preparedFixture()), AttributeAwareLodGpuCacheError);
  handle.release();
});

test('cleans partial upload when device loss arrives during queue writes', async () => {
  const mock = mockDevice();
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device);
  let lossTriggered = false;
  mock.onWrite = () => {
    if (!lossTriggered) {
      lossTriggered = true;
      mock.resolveLost();
    }
  };
  await assert.rejects(cache.acquire(preparedFixture()), /GPU geometry upload failed/);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(cache.stats.deviceLost, true);
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  assert.equal(mock.counters.scopesPushed, mock.counters.scopesPopped);
});

test('closes all device error scopes before awaiting delayed pop results', async () => {
  const mock = mockDevice();
  mock.delayPops = true;
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device);
  const pendingAcquire = cache.acquire(preparedFixture());
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(mock.openScopes, 0);
  mock.simulateUnrelatedDeviceError();
  assert.equal(mock.unrelatedErrorsCaptured, 0);
  mock.resolveDelayedPops();
  const handle = await pendingAcquire;
  assert.equal(mock.counters.scopesPushed, mock.counters.scopesPopped);
  handle.release();
});

test('cleans buffers when WebGPU validation scopes report an asynchronous error', async () => {
  const mock = mockDevice();
  mock.scopeError = { message: 'mock async validation error' };
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device);
  await assert.rejects(cache.acquire(preparedFixture()), /mock async validation error/);
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  assert.equal(mock.counters.scopesPushed, mock.counters.scopesPopped);
});

test('enforces an exact-fit aggregate budget and returns capacity after final release', async () => {
  const sizingMock = mockDevice();
  const sizingCache = new AttributeAwareLodGpuGeometryCache(sizingMock.device);
  const sizingHandle = await sizingCache.acquire(preparedFixture());
  const byteSize = sizingHandle.byteSize;
  sizingHandle.release();
  sizingCache.dispose();

  const mock = mockDevice();
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxTotalBytes: byteSize });
  const firstPrepared = preparedFixture();
  const secondPrepared = preparedFixture();
  const first = await cache.acquire(firstPrepared);
  assert.equal(first.byteSize, byteSize);
  assert.equal(cache.stats.residentBytes, byteSize);
  assert.equal(cache.stats.reservedBytes, 0);
  const allocationsAtLimit = mock.counters.create;
  await assert.rejects(cache.acquire(secondPrepared), /aggregate GPU cache budget exceeded/);
  assert.equal(mock.counters.create, allocationsAtLimit);
  assert.equal(cache.stats.residentBytes, byteSize);
  assert.equal(first.getLevel(0).indexCount > 0, true);

  first.release();
  assert.equal(cache.stats.residentBytes, 0);
  const second = await cache.acquire(secondPrepared);
  assert.equal(second.byteSize, byteSize);
  second.release();
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(cache.stats.reservedBytes, 0);
  cache.dispose();
});

test('pending concurrent uploads reserve aggregate bytes before allocation and reject over-budget races', async () => {
  const sizingMock = mockDevice();
  const sizingCache = new AttributeAwareLodGpuGeometryCache(sizingMock.device);
  const sizingHandle = await sizingCache.acquire(preparedFixture());
  const byteSize = sizingHandle.byteSize;
  sizingHandle.release();
  sizingCache.dispose();

  const mock = mockDevice();
  mock.delayPops = true;
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxTotalBytes: byteSize });
  const firstPrepared = preparedFixture();
  const secondPrepared = preparedFixture();
  const firstPending = cache.acquire(firstPrepared);
  const secondPending = cache.acquire(secondPrepared);
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(cache.stats.reservedBytes, byteSize);
  assert.equal(mock.counters.create, firstPrepared.levels.length * 2);
  await assert.rejects(secondPending, /aggregate GPU cache budget exceeded/);
  mock.resolveDelayedPops();
  const first = await firstPending;
  assert.equal(cache.stats.reservedBytes, 0);
  assert.equal(cache.stats.residentBytes, byteSize);
  first.release();
  assert.equal(cache.stats.residentBytes, 0);
  cache.dispose();
});

test('releases pending aggregate reservation on upload failure and permits another entry', async () => {
  const sizingMock = mockDevice();
  const sizingCache = new AttributeAwareLodGpuGeometryCache(sizingMock.device);
  const sizingHandle = await sizingCache.acquire(preparedFixture());
  const byteSize = sizingHandle.byteSize;
  sizingHandle.release();
  sizingCache.dispose();

  const mock = mockDevice();
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxTotalBytes: byteSize });
  mock.failWriteAt = 1;
  await assert.rejects(cache.acquire(preparedFixture()), /GPU geometry upload failed/);
  assert.equal(cache.stats.reservedBytes, 0);
  assert.equal(cache.stats.residentBytes, 0);
  mock.failWriteAt = 0;
  const retry = await cache.acquire(preparedFixture());
  assert.equal(retry.byteSize, byteSize);
  retry.release();
  assert.equal(cache.stats.reservedBytes, 0);
  cache.dispose();
});

test('dispose during a pending upload releases its aggregate reservation after scope completion', async () => {
  const sizingMock = mockDevice();
  const sizingCache = new AttributeAwareLodGpuGeometryCache(sizingMock.device);
  const sizingHandle = await sizingCache.acquire(preparedFixture());
  const byteSize = sizingHandle.byteSize;
  sizingHandle.release();
  sizingCache.dispose();

  const mock = mockDevice();
  mock.delayPops = true;
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxTotalBytes: byteSize });
  const pendingAcquire = cache.acquire(preparedFixture());
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(cache.stats.reservedBytes, byteSize);
  cache.dispose();
  assert.equal(cache.stats.reservedBytes, byteSize);
  mock.resolveDelayedPops();
  await assert.rejects(pendingAcquire, /invalidated during upload/);
  assert.equal(cache.stats.reservedBytes, 0);
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
});

test('concurrent acquires of one prepared set share a single exact-budget reservation and upload', async () => {
  const sizingMock = mockDevice();
  const sizingCache = new AttributeAwareLodGpuGeometryCache(sizingMock.device);
  const sizingHandle = await sizingCache.acquire(preparedFixture());
  const byteSize = sizingHandle.byteSize;
  sizingHandle.release();
  sizingCache.dispose();

  const mock = mockDevice();
  mock.delayPops = true;
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxTotalBytes: byteSize });
  const prepared = preparedFixture();
  const firstPending = cache.acquire(prepared);
  const secondPending = cache.acquire(prepared);
  assert.equal(cache.stats.reservedBytes, byteSize);
  assert.equal(mock.counters.create, prepared.levels.length * 2);
  mock.resolveDelayedPops();
  const [first, second] = await Promise.all([firstPending, secondPending]);
  assert.equal(first.byteSize, byteSize);
  assert.equal(second.getLevel(0).vertexBuffer, first.getLevel(0).vertexBuffer);
  assert.equal(cache.stats.residentBytes, byteSize);
  assert.equal(cache.stats.reservedBytes, 0);
  first.release();
  assert.equal(cache.stats.residentBytes, byteSize);
  second.release();
  assert.equal(cache.stats.residentBytes, 0);
  cache.dispose();
});

test('rolls back aggregate reservation after async scope error or device loss', async () => {
  const sizingMock = mockDevice();
  const sizingCache = new AttributeAwareLodGpuGeometryCache(sizingMock.device);
  const sizingHandle = await sizingCache.acquire(preparedFixture());
  const byteSize = sizingHandle.byteSize;
  sizingHandle.release();
  sizingCache.dispose();

  {
    const mock = mockDevice();
    mock.scopeError = { message: 'mock async validation error' };
    const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxTotalBytes: byteSize });
    await assert.rejects(cache.acquire(preparedFixture()), /mock async validation error/);
    assert.equal(cache.stats.reservedBytes, 0);
    assert.equal(cache.stats.residentBytes, 0);
    cache.dispose();
  }

  {
    const mock = mockDevice();
    mock.delayPops = true;
    const cache = new AttributeAwareLodGpuGeometryCache(mock.device, { maxTotalBytes: byteSize });
    const pending = cache.acquire(preparedFixture());
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(cache.stats.reservedBytes, byteSize);
    mock.resolveLost();
    await new Promise((resolve) => setTimeout(resolve, 0));
    mock.resolveDelayedPops();
    await assert.rejects(pending, /invalidated during upload/);
    assert.equal(cache.stats.reservedBytes, 0);
    assert.equal(cache.stats.residentBytes, 0);
    assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  }
});

test('device loss destroys resident buffers, invalidates handles, and rejects later acquires', async () => {
  const mock = mockDevice();
  const cache = new AttributeAwareLodGpuGeometryCache(mock.device);
  const prepared = preparedFixture();
  const handle = await cache.acquire(prepared);
  mock.resolveLost();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(cache.stats.deviceLost, true);
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  assert.throws(() => handle.getLevel(0), /released or invalid/);
  await assert.rejects(cache.acquire(prepared), /device is lost/);
  handle.release();
});
