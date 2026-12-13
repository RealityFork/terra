import assert from 'node:assert/strict';
import test from 'node:test';
import type { RepackedViewerLodLevel } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import {
  ViewerAttributeAwareLodSceneCache,
  ViewerAttributeAwareLodSceneCacheError,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-scene-cache.ts';

interface MockBuffer {
  readonly descriptor: { label?: string; size: number; usage: number };
  destroyed: boolean;
  destroy(): void;
}
interface MockControl {
  readonly device: GPUDevice;
  readonly buffers: MockBuffer[];
  readonly counters: { creates: number; writes: number; pushed: number; popped: number };
  maxBufferSize: number;
  failCreateAt: number;
  failWriteAt: number;
  scopeError: GPUError | null;
  delayPops: boolean;
  openScopes: number;
  resolvePops(): void;
  lose(): void;
}
function mockDevice(): MockControl {
  const buffers: MockBuffer[] = [];
  const counters = { creates: 0, writes: 0, pushed: 0, popped: 0 };
  const delayed: Array<(error: GPUError | null) => void> = [];
  let resolveLost!: () => void;
  const lost = new Promise<unknown>((resolve) => { resolveLost = () => resolve({ reason: 'destroyed' }); });
  const control: MockControl = {
    device: undefined as unknown as GPUDevice,
    buffers,
    counters,
    maxBufferSize: 16 * 1024 * 1024,
    failCreateAt: 0,
    failWriteAt: 0,
    scopeError: null,
    delayPops: false,
    openScopes: 0,
    resolvePops() { for (const resolve of delayed.splice(0)) resolve(control.scopeError); },
    lose() { resolveLost(); },
  };
  const device = {
    limits: { get maxBufferSize() { return control.maxBufferSize; } },
    lost,
    createBuffer(descriptor: MockBuffer['descriptor']): GPUBuffer {
      counters.creates += 1;
      if (control.failCreateAt === counters.creates) throw new Error('mock allocation failure');
      const buffer: MockBuffer = { descriptor, destroyed: false, destroy() { this.destroyed = true; } };
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, _data: ArrayBufferView): void {
        counters.writes += 1;
        if (control.failWriteAt === counters.writes) throw new Error('mock upload failure');
      },
    },
    pushErrorScope(_filter: GPUErrorFilter): void { counters.pushed += 1; control.openScopes += 1; },
    popErrorScope(): Promise<GPUError | null> {
      counters.popped += 1;
      control.openScopes -= 1;
      if (control.delayPops) return new Promise((resolve) => delayed.push(resolve));
      return Promise.resolve(control.scopeError);
    },
  };
  control.device = device as unknown as GPUDevice;
  return control;
}

function levels(vertexBytes = 64 * 4, sourceIndexBytes = 6 * 4): readonly RepackedViewerLodLevel[] {
  const vertexCount = vertexBytes / 64;
  const indices = new Uint32Array(sourceIndexBytes / 4);
  const sourcePattern = [0, 1, 2, 0, 2, 3];
  for (let i = 0; i < indices.length; i += 1) indices[i] = sourcePattern[i % sourcePattern.length]!;
  const sourcePositions = new Float32Array(vertexCount * 3);
  const source: RepackedViewerLodLevel = {
    kind: 'source',
    sourceLevelIndex: 0,
    geometryIdentity: {
      kind: 'source', positions: sourcePositions, indices,
      triangleCount: indices.length / 3, objectSpaceErrorBound: 0,
    },
    vertices: new Float32Array(vertexBytes / 4),
    indices,
    vertexCount,
    indexCount: indices.length,
    triangleCount: indices.length / 3,
    objectSpaceErrorBound: 0,
  };
  const reducedIndices = new Uint32Array([0, 1, 2]);
  const reduced: RepackedViewerLodLevel = {
    kind: 'reduced',
    sourceLevelIndex: 1,
    geometryIdentity: {
      kind: 'reduced', positions: new Float32Array(vertexCount * 3), indices: reducedIndices,
      triangleCount: 1, objectSpaceErrorBound: 0.25,
    },
    vertices: new Float32Array(vertexBytes / 4),
    indices: reducedIndices,
    vertexCount,
    indexCount: 3,
    triangleCount: 1,
    objectSpaceErrorBound: 0.25,
  };
  return Object.freeze([source, reduced]);
}

test('UV1 sidecars are budgeted, checked against geometry, and retired with their levels', async () => {
  const fixture = levels().map(level => {
    const uv1 = Float32Array.from({ length:level.vertexCount * 2 }, (_, i) => i / 10);
    return { ...level, texcoord1Stream:uv1,
      geometryIdentity: { ...level.geometryIdentity!, attributes:{ TEXCOORD_1:uv1.slice() } } };
  });
  const expectedBytes = fixture.reduce((n, level) => n + level.vertices.byteLength + level.indices.byteLength + level.texcoord1Stream.byteLength,0);
  const deniedDevice = mockDevice();
  const denied = new ViewerAttributeAwareLodSceneCache(deniedDevice.device, { maxTotalBytes:expectedBytes - 1 });
  await assert.rejects(denied.acquire(fixture), /budget/);
  assert.equal(deniedDevice.counters.creates,0); assert.equal(denied.usedBytes,0); denied.dispose();

  const wrongDevice = mockDevice();
  const wrong = new ViewerAttributeAwareLodSceneCache(wrongDevice.device);
  const corrupted = fixture.map((level,i) => i ? { ...level, texcoord1Stream:Float32Array.from(level.texcoord1Stream, (v,n) => n === 0 ? v + 1 : v) } : level);
  await assert.rejects(wrong.acquire(corrupted), /UV1 differs/);
  assert.equal(wrongDevice.counters.creates,0); assert.equal(wrong.usedBytes,0); wrong.dispose();

  const failureDevice = mockDevice(); failureDevice.failCreateAt = 3;
  const failed = new ViewerAttributeAwareLodSceneCache(failureDevice.device);
  await assert.rejects(failed.acquire(fixture), /GPU upload failed/);
  assert.equal(failureDevice.buffers.length,2);
  assert.ok(failureDevice.buffers.every(buffer => buffer.destroyed));
  assert.equal(failed.usedBytes,0); failed.dispose();

  const mock = mockDevice(), cache = new ViewerAttributeAwareLodSceneCache(mock.device, { maxTotalBytes:expectedBytes });
  const lease = await cache.acquire(fixture);
  assert.equal(lease.byteSize,expectedBytes);
  assert.equal(mock.counters.creates,fixture.length * 3);
  assert.ok(lease.levels.every(level => level.uv1VertexBuffer && level.uv1VertexCount === 4));
  lease.release(); assert.ok(mock.buffers.every(buffer => buffer.destroyed)); assert.equal(cache.usedBytes,0);
  cache.dispose();
});

test('concurrent same-key acquires share one upload and release only frees bytes at last handle', async () => {
  const mock = mockDevice();
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  const input = levels();
  const [first, second] = await Promise.all([cache.acquire(input), cache.acquire(input)]);
  assert.equal(mock.counters.creates, input.length * 2);
  assert.equal(mock.counters.writes, input.length * 2);
  assert.equal(first.byteSize, 2 * (64 * 4) + 6 * 4 + 3 * 4);
  assert.equal(first.levels[1]!.objectSpaceErrorBound, 0.25);
  assert.deepEqual(first.levels.map(level => level.sourceLevelIndex), [0, 1]);
  assert.strictEqual(first.levels[0]!.geometryIdentity, input[0]!.geometryIdentity);
  assert.strictEqual(first.levels[1]!.geometryIdentity, input[1]!.geometryIdentity);
  assert.equal(first.levels[0]!.vertexBuffer, second.levels[0]!.vertexBuffer);
  assert.equal(cache.stats.residentBytes, first.byteSize);
  assert.equal(cache.stats.reservedBytes, 0);
  first.release();
  assert.equal(mock.buffers.some((buffer) => buffer.destroyed), false);
  second.release();
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  assert.equal(cache.usedBytes, 0);
});

test('snapshots geometry identity once and rejects inconsistent packed positions before GPU allocation', async () => {
  const mock = mockDevice();
  const input = levels();
  const correct = input[0]!.geometryIdentity!;
  const badPositions = correct.positions.slice();
  badPositions[0] = 1;
  const wrong = { ...correct, positions: badPositions };
  let reads = 0;
  const level = { ...input[0]!, get geometryIdentity() { return ++reads <= 2 ? wrong : correct; } };
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  await assert.rejects(cache.acquire([level, input[1]!]), /repacked POSITION differs/);
  assert.equal(reads, 1);
  assert.equal(mock.counters.creates, 0);
  assert.equal(cache.stats.usedBytes, 0);
  cache.dispose();
});

test('rejects packed position substitution against the prepared identity before GPU allocation', async () => {
  const mock = mockDevice();
  const corrupted = levels().map((level, index) => {
    if (index !== 0) return level;
    const vertices = level.vertices.slice();
    vertices[0] = 0.125;
    return Object.freeze({ ...level, vertices });
  });
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  await assert.rejects(cache.acquire(corrupted), /repacked POSITION differs from its prepared geometry identity/);
  assert.equal(mock.counters.creates, 0);
  assert.equal(cache.stats.usedBytes, 0);
  cache.dispose();
});

test('rejects reordered source-level provenance before any GPU allocation', async () => {
  const mock = mockDevice();
  const levelsWithBadOrder = levels().map(level => Object.freeze({
    ...level,
    sourceLevelIndex: level.sourceLevelIndex === 0 ? 1 : 0,
  }));
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  await assert.rejects(cache.acquire(levelsWithBadOrder), /malformed geometry or unordered metadata/);
  assert.equal(mock.counters.creates, 0);
  assert.equal(cache.stats.usedBytes, 0);
  cache.dispose();
});

test('keeps original source indices when uploading only reduced levels', async () => {
  const mock = mockDevice();
  const input = levels().slice(1);
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  const handle = await cache.acquire(input);
  assert.deepEqual(handle.levels.map(level => level.sourceLevelIndex), [1]);
  assert.strictEqual(handle.levels[0]!.geometryIdentity, input[0]!.geometryIdentity);
  handle.release();
  cache.dispose();
});

test('rejects over-budget primitive before allocation and accepts exact total budget', async () => {
  const mock = mockDevice();
  const input = levels();
  const bytes = 2 * (64 * 4) + 6 * 4 + 3 * 4;
  const tooSmall = new ViewerAttributeAwareLodSceneCache(mock.device, { maxTotalBytes: bytes - 1 });
  await assert.rejects(tooSmall.acquire(input), ViewerAttributeAwareLodSceneCacheError);
  assert.equal(mock.counters.creates, 0);
  tooSmall.dispose();

  const exact = new ViewerAttributeAwareLodSceneCache(mock.device, { maxTotalBytes: bytes });
  const handle = await exact.acquire(input);
  assert.equal(handle.byteSize, bytes);
  assert.equal(exact.stats.usedBytes, bytes);
  handle.release();
  exact.dispose();
});

test('rejects over-budget levels before allocating typed-array snapshots', async () => {
  const mock = mockDevice();
  const nativeFloat32Array = globalThis.Float32Array;
  let snapshotCopies = 0;
  globalThis.Float32Array = new Proxy(nativeFloat32Array, {
    construct(target, args, newTarget) {
      if (args[0] instanceof nativeFloat32Array) snapshotCopies += 1;
      return Reflect.construct(target, args, newTarget);
    },
  }) as Float32ArrayConstructor;
  try {
    const cache = new ViewerAttributeAwareLodSceneCache(mock.device, { maxBytesPerPrimitive: 1 });
    await assert.rejects(cache.acquire(levels()), /per-primitive scene cache budget/);
    assert.equal(snapshotCopies, 0);
    assert.equal(cache.stats.usedBytes, 0);
    assert.equal(mock.counters.creates, 0);
    cache.dispose();
  } finally {
    globalThis.Float32Array = nativeFloat32Array;
  }
});

test('reserves total scene budget synchronously across different concurrent keys', async () => {
  const mock = mockDevice();
  mock.delayPops = true;
  const inputA = levels(), inputB = levels();
  const bytes = 2 * (64 * 4) + 6 * 4 + 3 * 4;
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device, { maxTotalBytes: bytes });
  const pendingA = cache.acquire(inputA);
  assert.equal(cache.stats.reservedBytes, bytes);
  await assert.rejects(cache.acquire(inputB), /total scene cache budget/);
  assert.equal(mock.counters.creates, 4);
  assert.equal(cache.stats.reservedBytes, bytes);
  assert.equal(mock.openScopes, 0);
  mock.resolvePops();
  const handle = await pendingA;
  handle.release();
  assert.equal(cache.stats.usedBytes, 0);
  cache.dispose();
});

test('rolls back partial create, write, and asynchronous validation failures', async () => {
  for (const mode of ['create', 'write', 'scope'] as const) {
    const mock = mockDevice();
    const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
    const input = levels();
    if (mode === 'create') mock.failCreateAt = 3;
    if (mode === 'write') mock.failWriteAt = 3;
    if (mode === 'scope') mock.scopeError = { message: 'scope validation failed' } as GPUError;
    await assert.rejects(cache.acquire(input), ViewerAttributeAwareLodSceneCacheError);
    assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
    assert.equal(cache.stats.residentBytes, 0);
    assert.equal(cache.stats.reservedBytes, 0);
    assert.equal(mock.counters.pushed, mock.counters.popped);
    cache.dispose();
  }
});

test('dispose during delayed scopes rejects stale acquire and rolls back reservation', async () => {
  const mock = mockDevice();
  mock.delayPops = true;
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  const pending = cache.acquire(levels());
  assert.equal(cache.stats.reservedBytes > 0, true);
  assert.equal(mock.openScopes, 0);
  cache.dispose();
  mock.resolvePops();
  await assert.rejects(pending, ViewerAttributeAwareLodSceneCacheError);
  assert.equal(cache.stats.reservedBytes, 0);
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
});

test('device loss while upload is pending destroys partial buffers and releases reservation', async () => {
  const mock = mockDevice();
  mock.delayPops = true;
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  const pending = cache.acquire(levels());
  mock.lose();
  await Promise.resolve();
  mock.resolvePops();
  await assert.rejects(pending, ViewerAttributeAwareLodSceneCacheError);
  assert.equal(cache.stats.reservedBytes, 0);
  assert.equal(cache.stats.residentBytes, 0);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyed), true);
  await assert.rejects(cache.acquire(levels()), /GPUDevice was lost/);
});

test('checks device maxBufferSize and per-primitive cap before allocating', async () => {
  const mock = mockDevice();
  mock.maxBufferSize = 32;
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  await assert.rejects(cache.acquire(levels()), /maxBufferSize/);
  assert.equal(mock.counters.creates, 0);
  cache.dispose();
  mock.maxBufferSize = 16 * 1024 * 1024;

  const cacheByBudget = new ViewerAttributeAwareLodSceneCache(mock.device, { maxBytesPerPrimitive: 1 });
  await assert.rejects(cacheByBudget.acquire(levels()), /per-primitive scene cache budget/);
  assert.equal(mock.counters.creates, 0);
  cacheByBudget.dispose();
});

test('last release frees scene budget and reacquire creates fresh buffers', async () => {
  const mock = mockDevice();
  const input = levels();
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  const first = await cache.acquire(input);
  const oldBuffers = [...mock.buffers];
  first.release();
  const second = await cache.acquire(input);
  assert.equal(mock.counters.creates, oldBuffers.length * 2);
  assert.equal(oldBuffers.every((buffer) => buffer.destroyed), true);
  second.release();
  cache.dispose();
});
