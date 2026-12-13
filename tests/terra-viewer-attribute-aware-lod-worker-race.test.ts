import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ViewerAttributeAwareLodWorkerClient,
  ViewerAttributeAwareLodWorkerError,
  type ViewerAttributeAwareLodWorkerLike,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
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

type MessageHandler = ((event: { readonly data: unknown }) => void) | null;

class DeferredMockWorker implements ViewerAttributeAwareLodWorkerLike {
  onmessage: MessageHandler = null;
  onerror: ((event: { readonly message?: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  terminated = false;
  readonly requests: WorkerRequest[] = [];
  readonly handlers: MessageHandler[] = [];

  constructor(
    readonly respond: (worker: DeferredMockWorker, request: WorkerRequest, requestIndex: number) => void,
  ) {}

  postMessage(message: unknown): void {
    const request = message as WorkerRequest;
    this.requests.push(request);
    this.handlers.push(this.onmessage);
    this.respond(this, request, this.requests.length - 1);
  }

  terminate(): void {
    this.terminated = true;
  }

  send(data: unknown): void {
    this.onmessage?.({ data });
  }

  sendThroughOldHandler(requestIndex: number, data: unknown): void {
    this.handlers[requestIndex]?.({ data });
  }
}

function fixtureInput(): AttributeAwareMeshInput {
  return createAttributeAwareLodFixture(8).input;
}

function cpuResult(request: WorkerRequest): unknown {
  const attributes: Record<string, Float32Array> = {};
  for (const [semantic, buffer] of Object.entries(request.attributes)) {
    attributes[semantic] = new Float32Array(buffer);
  }
  const input: AttributeAwareMeshInput = {
    positions: new Float32Array(request.positions),
    indices: new Uint32Array(request.indices),
    attributes,
  };
  const prepared = prepareAttributeAwareLods(input, {
    targetTriangleCounts: request.targetTriangleCounts,
  });
  return {
    type: 'result',
    id: request.id,
    prepared,
    repacked: repackAttributeAwareLodSetForViewer(prepared),
  };
}

test('a late duplicate callback from the reused worker is ignored while its next request is active', async () => {
  const worker = new DeferredMockWorker((instance, request, requestIndex) => {
    if (requestIndex === 0) {
      setTimeout(() => {
        const firstResponse = cpuResult(request);
        instance.send(firstResponse);
        // Invoke the callback captured for request 0 only after request 1 has
        // been posted to the same Worker object.
        setTimeout(() => instance.sendThroughOldHandler(0, firstResponse), 0);
      }, 0);
    } else {
      setTimeout(() => instance.send(cpuResult(request)), 12);
    }
  });
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => worker,
    maxQueuedRequests: 1,
  });

  const first = client.prepare(fixtureInput(), { targetTriangleCounts: [60] });
  const second = client.prepare(fixtureInput(), { targetTriangleCounts: [50] });
  const [firstResult, secondResult] = await Promise.all([first, second]);

  assert.equal(worker.requests.length, 2);
  assert.ok(firstResult.prepared.levels.length > 1);
  assert.ok(secondResult.prepared.levels.length > 1);
  assert.equal(worker.terminated, false);
  assert.ok(client.retainedBytes > 0);
  firstResult.release();
  secondResult.release();
  assert.equal(client.retainedBytes, 0);
  client.dispose();
});

test('a malformed response rejects its request but cannot interrupt the next queued job', async () => {
  const workers: DeferredMockWorker[] = [];
  const client = new ViewerAttributeAwareLodWorkerClient({
    workerFactory: () => {
      const workerIndex = workers.length;
      const worker = new DeferredMockWorker((instance, request) => {
        if (workerIndex === 0) {
          setTimeout(() => {
            instance.send({
              type: 'result',
              id: request.id,
              prepared: { status: 'prepared', sourceTriangleCount: 100, levels: [], diagnostics: [] },
              repacked: [],
            });
            // A delayed valid reply from the failed worker must not affect the
            // new worker now processing the queued request.
            setTimeout(() => instance.sendThroughOldHandler(0, cpuResult(request)), 0);
          }, 0);
        } else {
          setTimeout(() => instance.send(cpuResult(request)), 12);
        }
      });
      workers.push(worker);
      return worker;
    },
    maxQueuedRequests: 1,
  });

  const first = client.prepare(fixtureInput(), { targetTriangleCounts: [60] });
  const firstRejected = assert.rejects(first, ViewerAttributeAwareLodWorkerError);
  const second = client.prepare(fixtureInput(), { targetTriangleCounts: [50] });
  await firstRejected;
  const secondResult = await second;

  assert.equal(workers.length, 2, 'invalid response replaces the failed worker before dispatching queued work');
  assert.equal(workers[0]!.terminated, true);
  assert.equal(workers[1]!.terminated, false);
  assert.ok(secondResult.prepared.levels.length > 1);
  assert.ok(client.retainedBytes > 0);
  secondResult.release();
  assert.equal(client.retainedBytes, 0);
  client.dispose();
});
