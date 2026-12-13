import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraEnvironmentGenerationWorker,
  type TerraEnvironmentGenerationWorkerLike,
  type TerraEnvironmentGenerationRequest,
} from '../src/terra/lighting/environment/environment-generation-worker.ts';

class ControlledWorker implements TerraEnvironmentGenerationWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: { readonly message?: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  request?: TerraEnvironmentGenerationRequest;
  transfer?: Transferable[];
  terminateCount = 0;

  postMessage(message: unknown, transfer?: Transferable[]): void {
    this.request = message as TerraEnvironmentGenerationRequest;
    this.transfer = transfer;
  }

  terminate(): void {
    this.terminateCount += 1;
  }
}

function makeHdrHeader(): Uint8Array {
  return new TextEncoder().encode(
    '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n',
  );
}

function makeRequest(signal?: AbortSignal) {
  return {
    hdr: makeHdrHeader(),
    yawRadians: 0.37,
    prefilter: { faceSize: 4, sampleCount: 2, mipCount: 3 },
    lut: { width: 2, height: 2, sampleCount: 2 },
    signal,
  };
}

function makeClient() {
  const workers: ControlledWorker[] = [];
  const client = createTerraEnvironmentGenerationWorker({
    workerFactory: () => {
      const worker = new ControlledWorker();
      workers.push(worker);
      return worker;
    },
  });
  return { client, workers };
}

function assertDetached(worker: ControlledWorker): void {
  assert.equal(worker.terminateCount, 1);
  assert.equal(worker.onmessage, null);
  assert.equal(worker.onerror, null);
  assert.equal(worker.onmessageerror, null);
}

test('AbortSignal abort terminates the active worker, detaches handlers, and ignores a late response', async () => {
  const { client, workers } = makeClient();
  const controller = new AbortController();
  const pending = client.prepare(makeRequest(controller.signal));
  const worker = workers[0]!;
  const generation = worker.request!.generation;
  const lateMessage = worker.onmessage!;

  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assertDetached(worker);
  assert.equal(client.isCurrent(generation), false);

  // A callback already captured by the event loop must not revive the cancelled job.
  lateMessage({ data: { type: 'error', requestId: generation, generation, message: 'late worker result' } });
  await Promise.resolve();
  assert.equal(worker.terminateCount, 1);
  client.dispose();
});

test('cancel rejects once and makes captured late success callbacks stale', async () => {
  const { client, workers } = makeClient();
  const pending = client.prepare(makeRequest());
  const worker = workers[0]!;
  const generation = worker.request!.generation;
  const lateMessage = worker.onmessage!;
  let commits = 0;
  let discards = 0;

  client.cancel();
  await assert.rejects(pending, { name: 'AbortError' });
  assertDetached(worker);
  assert.equal(client.isCurrent(generation), false);
  assert.equal(client.commitIfCurrent(generation, { id: 1 }, () => { commits += 1; }, () => { discards += 1; }), false);
  assert.equal(commits, 0);
  assert.equal(discards, 1);

  lateMessage({ data: { type: 'result', requestId: generation, generation } });
  await Promise.resolve();
  assert.equal(worker.terminateCount, 1);
  client.dispose();
});

test('dispose terminates active work, ignores late messages, and rejects subsequent prepare calls', async () => {
  const { client, workers } = makeClient();
  const pending = client.prepare(makeRequest());
  const worker = workers[0]!;
  const generation = worker.request!.generation;
  const lateError = worker.onerror!;

  client.dispose();
  await assert.rejects(pending, { name: 'AbortError' });
  assertDetached(worker);
  assert.equal(client.isCurrent(generation), false);

  lateError({ message: 'late worker error' });
  await assert.rejects(client.prepare(makeRequest()), { name: 'TerraEnvironmentGenerationDisposedError' });
  client.dispose();
  assert.equal(worker.terminateCount, 1);
  assert.equal(workers.length, 1);
});
