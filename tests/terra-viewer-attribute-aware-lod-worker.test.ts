import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ViewerAttributeAwareLodWorkerCancelledError,
  ViewerAttributeAwareLodWorkerClient,
  ViewerAttributeAwareLodWorkerDisposedError,
  ViewerAttributeAwareLodWorkerError,
  ViewerAttributeAwareLodWorkerQueueError,
  ViewerAttributeAwareLodWorkerBudgetError,
  ViewerAttributeAwareLodWorkerWorkBudgetExceededError,
  DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_WORKER_SCENE_BUDGET_BYTES,
  estimateViewerAttributeAwareLodWorkerReservationBytes,
  type ViewerAttributeAwareLodWorkerLike,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import {
  getAuthenticPreparedAttributeAwareLodLevels,
  prepareAttributeAwareLods,
} from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { repackAttributeAwareMultiUvLodSet } from '../src/terra/geometry/attribute-aware-multi-uv-lod.ts';
import type { AttributeAwareMeshInput } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

type WorkerRequest = {
  readonly type: 'prepare';
  readonly id: number;
  readonly positions: ArrayBuffer;
  readonly indices: ArrayBuffer;
  readonly attributes: Readonly<Record<string, ArrayBuffer>>;
  readonly targetTriangleCounts: readonly number[];
};

class MockWorker implements ViewerAttributeAwareLodWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: { readonly message?: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  terminated = false;
  lastTransfer: Transferable[] = [];
  lastRequest: WorkerRequest | undefined;
  savedMessageHandler: ((event: { readonly data: unknown }) => void) | null = null;
  constructor(readonly behavior: (worker: MockWorker, request: WorkerRequest) => void) {}
  postMessage(message: unknown, transfer?: Transferable[]): void {
    this.lastRequest = message as WorkerRequest;
    this.lastTransfer = transfer ?? [];
    this.savedMessageHandler = this.onmessage;
    this.behavior(this, this.lastRequest);
  }
  terminate(): void { this.terminated = true; }
  send(data: unknown): void { this.onmessage?.({ data }); }
  sendStale(data: unknown): void { this.savedMessageHandler?.({ data }); }
}

function inputFixture(): AttributeAwareMeshInput {
  return createAttributeAwareLodFixture(8).input;
}

function mockResult(request: WorkerRequest): unknown {
  const attributes: Record<string, Float32Array> = {};
  for (const [name, buffer] of Object.entries(request.attributes)) attributes[name] = new Float32Array(buffer);
  const input: AttributeAwareMeshInput = {
    positions: new Float32Array(request.positions),
    indices: new Uint32Array(request.indices),
    attributes,
  };
  const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: request.targetTriangleCounts });
  const repacked = repackAttributeAwareLodSetForViewer(prepared);
  return structuredClone({ type: 'result', id: request.id, prepared, repacked });
}

function delayed(): (worker: MockWorker, request: WorkerRequest) => void {
  return (worker, request) => {
    setTimeout(() => {
      if (!worker.terminated) worker.send(mockResult(request));
    }, 0);
  };
}

test('worker UV1-only levels retain sidecars without inventing UV0', async () => {
  const original = inputFixture();
  const input = { ...original, attributes: { NORMAL: original.attributes.NORMAL!, TEXCOORD_1: original.attributes.TEXCOORD_0! } };
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => new MockWorker((worker, request) => {
      const attributes = Object.fromEntries(Object.entries(request.attributes).map(([name, buffer]) => [name, new Float32Array(buffer)]));
      const prepared = prepareAttributeAwareLods({ positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices), attributes },
        { targetTriangleCounts: request.targetTriangleCounts });
      const repacked = repackAttributeAwareMultiUvLodSet(prepared).map(({ levelIndex, geometry, texcoord1Stream }) =>
        ({ ...geometry, sourceLevelIndex: levelIndex, texcoord1Stream }));
      queueMicrotask(() => worker.send(structuredClone({ type: 'result', id: request.id, prepared, repacked })));
    }),
  });
  try {
    const result = await client.prepare(input, { targetTriangleCounts: [60, 40] });
    assert.ok(result.prepared.levels.length > 1);
    for (let i = 0; i < result.prepared.levels.length; i++) {
      const prepared = result.prepared.levels[i]!, packed = result.repacked[i]!;
      assert.equal(prepared.attributes.TEXCOORD_0, undefined);
      assert.deepEqual(packed.texcoord1Stream, prepared.attributes.TEXCOORD_1);
      for (let vertex = 0; vertex < packed.vertexCount; vertex++) {
        assert.equal(packed.vertices[vertex * 16 + 6], 0);
        assert.equal(packed.vertices[vertex * 16 + 7], 0);
      }
    }
    result.release();
  } finally { client.dispose(); }
});

test('worker preparation matches synchronous CPU levels and repacks while preserving source arrays', async () => {
  const input = inputFixture();
  const sourcePositions = input.positions.slice(), sourceIndices = input.indices.slice();
  const sourceAttributes = Object.fromEntries(Object.entries(input.attributes).map(([name, values]) => [name, values.slice()]));
  const workers: MockWorker[] = [];
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => {
      const worker = new MockWorker(delayed());
      workers.push(worker);
      return worker;
    },
  });
  const result = await client.prepare(input, { targetTriangleCounts: [60, 40] });
  const expected = prepareAttributeAwareLods(input, { targetTriangleCounts: [60, 40] });
  const expectedRepacked = repackAttributeAwareLodSetForViewer(expected);
  assert.deepEqual(result.prepared.levels.map((level) => level.triangleCount), expected.levels.map((level) => level.triangleCount));
  assert.deepEqual(result.prepared.levels.map((level) => level.objectSpaceErrorBound), expected.levels.map((level) => level.objectSpaceErrorBound));
  assert.deepEqual(result.prepared.diagnostics, expected.diagnostics);
  assert.deepEqual(result.repacked.map((level) => Array.from(level.vertices)), expectedRepacked.map((level) => Array.from(level.vertices)));
  assert.deepEqual(result.repacked.map((level) => Array.from(level.indices)), expectedRepacked.map((level) => Array.from(level.indices)));
  assert.deepEqual(result.repacked.map(level => level.sourceLevelIndex), expectedRepacked.map(level => level.sourceLevelIndex));
  assert.strictEqual(getAuthenticPreparedAttributeAwareLodLevels(result.prepared), result.prepared.levels,
    'the receiver registers the validated structured-clone result for provenance checks');
  assert.ok(Object.isFrozen(result.prepared) && Object.isFrozen(result.prepared.levels));
  assert.equal(workers.length, 1);
  assert.equal(workers[0]!.lastRequest!.positions === input.positions.buffer, false, 'worker receives a copy, never source ownership');
  assert.equal(workers[0]!.lastTransfer.length, 2 + Object.keys(input.attributes).length,
    'positions, indices, and every supported attribute are transferred as bounded copies');
  assert.deepEqual(input.positions, sourcePositions);
  assert.deepEqual(input.indices, sourceIndices);
  for (const [name, values] of Object.entries(sourceAttributes)) assert.deepEqual(input.attributes[name], values);
  client.dispose();
});

test('future worker response fails the active request and drains the queued request', async () => {
  const workers: MockWorker[] = [];
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => {
      const worker = new MockWorker(workers.length === 0
        ? (instance, request) => setTimeout(() => instance.send({ type: 'error', id: request.id + 1, message: 'wrong ID' }), 0)
        : delayed());
      workers.push(worker);
      return worker;
    },
  });
  const first = client.prepare(inputFixture(), { targetTriangleCounts: [60] });
  const queued = client.prepare(inputFixture(), { targetTriangleCounts: [60] });
  await assert.rejects(first, /malformed response/);
  const result = await queued;
  assert.equal(workers.length, 2);
  assert.equal(workers[0]!.terminated, true);
  assert.equal(client.reservedBytes, 0);
  result.release();
  assert.equal(client.retainedBytes, 0);
  client.dispose();
});

test('active cancellation terminates CPU work, ignores a stale reply, and runs next queued request on a fresh worker', async () => {
  const workers: MockWorker[] = [];
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => {
      const worker = new MockWorker((instance, request) => {
        if (workers.length > 1) setTimeout(() => instance.send(mockResult(request)), 0);
      });
      workers.push(worker);
      return worker;
    },
    maxQueuedRequests: 2,
  });
  const abortController = new AbortController();
  const first = client.prepare(inputFixture(), { targetTriangleCounts: [60] }, abortController.signal);
  const firstRejected = assert.rejects(first, ViewerAttributeAwareLodWorkerCancelledError);
  const secondInput = inputFixture();
  const queuedSnapshot = secondInput.positions.slice();
  const second = client.prepare(secondInput, { targetTriangleCounts: [50] });
  secondInput.positions[0] = secondInput.positions[0]! + 123;
  const firstWorker = workers[0]!;
  const oldHandler = firstWorker.savedMessageHandler;
  abortController.abort();
  await firstRejected;
  assert.equal(firstWorker.terminated, true);
  assert.equal(workers.length, 2, 'cancelling a running synchronous task replaces its worker');

  const staleRequest = firstWorker.lastRequest!;
  const staleResult = mockResult(staleRequest);
  oldHandler?.({ data: staleResult });
  const result = await second;
  assert.ok(result.prepared.levels.length > 1);
  assert.deepEqual(result.prepared.levels[0]!.positions, queuedSnapshot,
    'queued work uses the immutable request-time snapshot despite caller mutation');
  assert.equal(workers[1]!.terminated, false);
  assert.ok(client.retainedBytes > 0);
  result.release();
  assert.equal(client.retainedBytes, 0);
  client.dispose();
});

test('queued cancellation removes just that request and disposal rejects active plus queued work', async () => {
  const workers: MockWorker[] = [];
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => {
      const worker = new MockWorker(() => {});
      workers.push(worker);
      return worker;
    },
    maxQueuedRequests: 2,
  });
  const running = client.prepare(inputFixture(), { targetTriangleCounts: [60] });
  const queuedAbort = new AbortController();
  const queued = client.prepare(inputFixture(), { targetTriangleCounts: [50] }, queuedAbort.signal);
  const queuedRejected = assert.rejects(queued, ViewerAttributeAwareLodWorkerCancelledError);
  queuedAbort.abort();
  await queuedRejected;
  assert.equal(workers.length, 1, 'queued cancellation does not start a second worker');
  const runningRejected = assert.rejects(running, ViewerAttributeAwareLodWorkerDisposedError);
  client.dispose();
  await runningRejected;
  assert.equal(workers[0]!.terminated, true);
});

test('worker unavailable/failure rejects to explicit source-geometry fallback without mutating input', async () => {
  const input = inputFixture();
  const originalPositions = input.positions.slice(), originalIndices = input.indices.slice();
  const unavailable = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => { throw new Error('module workers unavailable'); },
  });
  await assert.rejects(
    unavailable.prepare(input, { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /source geometry/.test(error.message),
  );
  assert.deepEqual(input.positions, originalPositions);
  assert.deepEqual(input.indices, originalIndices);
  unavailable.dispose();

  const worker = new MockWorker((instance, request) => setTimeout(() => instance.send({
    type: 'error',
    id: request.id,
    message: 'simplifier rejected malformed data',
  }), 0));
  const failed = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => worker });
  await assert.rejects(failed.prepare(input, { targetTriangleCounts: [60] }), ViewerAttributeAwareLodWorkerError);
  assert.equal(worker.terminated, false, 'a request-level simplification error does not poison the worker');
  assert.deepEqual(input.positions, originalPositions);
  assert.deepEqual(input.indices, originalIndices);
  failed.dispose();
});

test('worker rejects reordered repack source indices before resolving', async () => {
  const malformed = new MockWorker((instance, request) => setTimeout(() => {
    const result = mockResult(request) as any;
    result.repacked[1].sourceLevelIndex = 0;
    instance.send(result);
  }, 0));
  const client = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => malformed });
  await assert.rejects(
    client.prepare(inputFixture(), { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /inconsistent repacked geometry metadata/.test(error.message),
  );
  assert.equal(malformed.terminated, true);
  client.dispose();
});

test('late duplicate response from a reused worker cannot reject its newer request', async () => {
  let posts = 0;
  const worker = new MockWorker((instance, request) => {
    posts += 1;
    if (posts === 1) {
      setTimeout(() => {
        const firstResponse = mockResult(request);
        instance.send(firstResponse);
        setTimeout(() => instance.sendStale(firstResponse), 0);
      }, 0);
    } else {
      setTimeout(() => instance.send(mockResult(request)), 8);
    }
  });
  const client = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => worker, maxQueuedRequests: 1 });
  const first = client.prepare(inputFixture(), { targetTriangleCounts: [60] });
  const second = client.prepare(inputFixture(), { targetTriangleCounts: [50] });
  const [a, b] = await Promise.all([first, second]);
  assert.ok(a.prepared.levels.length > 1);
  assert.ok(b.prepared.levels.length > 1);
  assert.equal(posts, 2);
  assert.equal(worker.terminated, false);
  client.dispose();
});

test('rejects malformed worker geometry and non-finite packed data before resolve', async () => {
  const malformed = new MockWorker((instance, request) => setTimeout(() => {
    const result = mockResult(request) as any;
    result.prepared.levels[0].positions = new Float32Array();
    result.prepared.levels[0].indices = new Uint32Array();
    result.prepared.levels[0].triangleCount = 0;
    result.repacked[0].vertices[0] = Number.NaN;
    instance.send(result);
  }, 0));
  const malformedClient = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => malformed });
  await assert.rejects(
    malformedClient.prepare(inputFixture(), { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /invalid level size/.test(error.message),
  );
  assert.equal(malformed.terminated, true);
  malformedClient.dispose();

  const nonFinite = new MockWorker((instance, request) => setTimeout(() => {
    const result = mockResult(request) as any;
    result.repacked[0].vertices[0] = Number.NaN;
    instance.send(result);
  }, 0));
  const nonFiniteClient = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => nonFinite });
  await assert.rejects(
    nonFiniteClient.prepare(inputFixture(), { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /non-finite/.test(error.message),
  );
  assert.equal(nonFinite.terminated, true);
  nonFiniteClient.dispose();

  const mismatched = new MockWorker((instance, request) => setTimeout(() => {
    const result = mockResult(request) as any;
    result.repacked[0].vertices[3] += 0.125;
    instance.send(result);
  }, 0));
  const mismatchedClient = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => mismatched });
  await assert.rejects(
    mismatchedClient.prepare(inputFixture(), { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /NORMAL differs/.test(error.message),
  );
  assert.equal(mismatched.terminated, true);
  assert.equal(mismatchedClient.reservedBytes, 0);
  mismatchedClient.dispose();

  const oversizedBacking = new MockWorker((instance, request) => setTimeout(() => {
    const result = mockResult(request) as any;
    const original = result.repacked[0].vertices as Float32Array;
    const oversized = new Float32Array(new ArrayBuffer(original.byteLength * 2), 0, original.length);
    oversized.set(original);
    result.repacked = [{ ...result.repacked[0], vertices: oversized }, ...result.repacked.slice(1)];
    instance.send(result);
  }, 0));
  const oversizedClient = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => oversizedBacking });
  await assert.rejects(
    oversizedClient.prepare(inputFixture(), { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /complete backing buffers/.test(error.message),
  );
  assert.equal(oversizedBacking.terminated, true);
  assert.equal(oversizedClient.reservedBytes, 0);
  assert.equal(oversizedClient.retainedBytes, 0);
  oversizedClient.dispose();
});

test('rejects arbitrary and accessor attribute records before worker creation', async () => {
  const input = inputFixture();
  let factoryCalls = 0;
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => {
      factoryCalls += 1;
      return new MockWorker(delayed());
    },
  });
  const arbitraryAttributes = Object.fromEntries(
    Array.from({ length: 10_000 }, (_, index) => ['UNSUPPORTED_' + index, new Float32Array(0)]),
  ) as unknown as AttributeAwareMeshInput['attributes'];
  await assert.rejects(
    client.prepare({ ...input, attributes: arbitraryAttributes }, { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /unsupported or excessive/.test(error.message),
  );
  assert.equal(factoryCalls, 0, 'unsupported keys are rejected during bounded preflight');

  const accessorAttributes: Record<string, Float32Array> = {};
  Object.defineProperty(accessorAttributes, 'NORMAL', {
    enumerable: true,
    get() { throw new Error('attribute getter must not execute'); },
  });
  await assert.rejects(
    client.prepare({ ...input, attributes: accessorAttributes }, { targetTriangleCounts: [60] }),
    (error: unknown) => error instanceof ViewerAttributeAwareLodWorkerError && /plain data properties/.test(error.message),
  );
  assert.equal(factoryCalls, 0);
  assert.equal(client.reservedBytes, 0);
  client.dispose();
});

test('scene budget is reserved before a reentrant source snapshot and rolled back if snapshot throws', async () => {
  const input = inputFixture();
  const options = { targetTriangleCounts: [60] };
  const reservation = estimateViewerAttributeAwareLodWorkerReservationBytes(input, options);
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => new MockWorker(delayed()),
    maxRetainedBytes: reservation,
  });
  let nested: Promise<unknown> | undefined;
  const originalSlice = input.positions.slice.bind(input.positions);
  input.positions.slice = (() => {
    nested = client.prepare(inputFixture(), options);
    return originalSlice();
  }) as typeof input.positions.slice;

  const resultPromise = client.prepare(input, options);
  assert.equal(client.reservedBytes, reservation, 'reservation is acquired before snapshot invokes typed-array methods');
  await assert.rejects(nested!, ViewerAttributeAwareLodWorkerBudgetError);
  const result = await resultPromise;
  result.release();
  assert.equal(client.reservedBytes, 0);
  assert.equal(client.retainedBytes, 0);
  client.dispose();

  const throwingInput = inputFixture();
  const failedClient = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => new MockWorker(() => {}),
    maxRetainedBytes: reservation,
  });
  throwingInput.positions.slice = (() => { throw new Error('snapshot failed'); }) as typeof throwingInput.positions.slice;
  await assert.rejects(failedClient.prepare(throwingInput, options), /snapshot failed/);
  assert.equal(failedClient.reservedBytes, 0, 'snapshot failure returns its reservation');
  failedClient.dispose();
});

test('scene CPU budget reserves worst-case bytes, tracks exact leases, and frees accounting on release', async () => {
  const input = inputFixture();
  const originalPositions = input.positions.slice();
  const options = { targetTriangleCounts: [60] };
  const reservation = estimateViewerAttributeAwareLodWorkerReservationBytes(input, options);
  let factoryCalls = 0;
  const worker = new MockWorker(delayed());
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => { factoryCalls += 1; return worker; },
    maxRetainedBytes: reservation,
  });
  assert.equal(client.maxRetainedBytes, reservation);
  assert.equal(client.retainedBytes, 0);
  assert.equal(client.reservedBytes, 0);

  const result = await client.prepare(input, options);
  assert.ok(result.byteSize > 0 && result.byteSize <= reservation);
  assert.equal(client.reservedBytes, 0, 'successful completion commits reservation to resident output bytes');
  assert.equal(client.retainedBytes, result.byteSize);
  assert.deepEqual(input.positions, originalPositions);

  await assert.rejects(client.prepare(input, options), ViewerAttributeAwareLodWorkerBudgetError);
  assert.equal(factoryCalls, 1, 'over-budget work is rejected before worker dispatch');
  assert.equal(client.retainedBytes, result.byteSize);

  result.release();
  result.release();
  assert.equal(client.retainedBytes, 0, 'lease release is idempotent');
  const reacquired = await client.prepare(input, options);
  assert.equal(client.retainedBytes, reacquired.byteSize);
  reacquired.release();
  assert.equal(client.retainedBytes, 0);
  assert.equal(client.reservedBytes, 0);
  assert.equal(DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_WORKER_SCENE_BUDGET_BYTES, 64 * 1024 * 1024);
  const retainedUntilDispose = await client.prepare(input, options);
  assert.ok(client.retainedBytes > 0);
  client.dispose();
  assert.equal(client.retainedBytes, 0, 'disposing the scene client returns logical accounting for all outstanding leases');
  retainedUntilDispose.release();
  assert.equal(client.retainedBytes, 0);
});

test('failed worker startup rolls back aggregate reservation so source fallback and retry remain available', async () => {
  const input = inputFixture();
  const options = { targetTriangleCounts: [60] };
  const budget = estimateViewerAttributeAwareLodWorkerReservationBytes(input, options);
  let factoryCalls = 0;
  const client = new ViewerAttributeAwareLodWorkerClient({
    maxRetainedBytes: budget,
    workerFactory: () => {
      factoryCalls += 1;
      if (factoryCalls === 1) throw new Error('startup failed');
      return new MockWorker(delayed());
    },
  });
  await assert.rejects(client.prepare(input, options), ViewerAttributeAwareLodWorkerError);
  assert.equal(client.reservedBytes, 0);
  assert.equal(client.retainedBytes, 0);
  const retry = await client.prepare(input, options);
  assert.ok(retry.prepared.levels.length > 1);
  retry.release();
  assert.equal(client.reservedBytes, 0);
  assert.equal(client.retainedBytes, 0);
  client.dispose();
});

test('concurrent queued jobs reserve the aggregate scene budget before dispatch', async () => {
  const input = inputFixture();
  const options = { targetTriangleCounts: [60] };
  const reservation = estimateViewerAttributeAwareLodWorkerReservationBytes(input, options);
  let factoryCalls = 0;
  const client = new ViewerAttributeAwareLodWorkerClient({
    maxRetainedBytes: reservation * 2 - 1,
    maxQueuedRequests: 1,
    workerFactory: () => {
      factoryCalls += 1;
      return new MockWorker(() => {});
    },
  });
  const first = client.prepare(input, options);
  const firstRejected = assert.rejects(first, ViewerAttributeAwareLodWorkerDisposedError);
  assert.equal(client.reservedBytes, reservation);
  await assert.rejects(client.prepare(input, options), ViewerAttributeAwareLodWorkerBudgetError);
  assert.equal(factoryCalls, 1, 'reservation race rejects the second job before worker dispatch');
  client.dispose();
  await firstRejected;
  assert.equal(client.reservedBytes, 0);
  assert.equal(client.retainedBytes, 0);
});

test('worker queue has a fixed bound and aborted signals reject before copying or dispatch', async () => {
  const workers: MockWorker[] = [];
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => {
      const worker = new MockWorker(() => {});
      workers.push(worker);
      return worker;
    },
    maxQueuedRequests: 0,
  });
  const running = client.prepare(inputFixture(), { targetTriangleCounts: [60] });
  await assert.rejects(
    client.prepare(inputFixture(), { targetTriangleCounts: [50] }),
    ViewerAttributeAwareLodWorkerQueueError,
  );
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(
    client.prepare(inputFixture(), { targetTriangleCounts: [40] }, controller.signal),
    ViewerAttributeAwareLodWorkerCancelledError,
  );
  assert.equal(workers.length, 1);
  const stopped = assert.rejects(running, ViewerAttributeAwareLodWorkerDisposedError);
  client.dispose();
  await stopped;
});

test('typed work exhaustion crosses the worker protocol without accepting partial levels', async () => {
  const client = new ViewerAttributeAwareLodWorkerClient({ workerFactory: () => new MockWorker((worker, request) => {
    queueMicrotask(() => worker.send({ type: 'error', id: request.id, code: 'work-budget-exceeded', message: 'work limit' }));
  }) });
  await assert.rejects(client.prepare(inputFixture(), { targetTriangleCounts: [40] }), ViewerAttributeAwareLodWorkerWorkBudgetExceededError);
  client.dispose();
});
