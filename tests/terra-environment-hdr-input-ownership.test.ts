import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  runTerraEnvironmentGenerationRequest,
  type TerraEnvironmentGenerationRequest,
  type TerraEnvironmentGenerationResult,
} from '../src/terra/lighting/environment/environment-generation-core.ts';
import {
  createTerraEnvironmentGenerationWorker,
  type TerraEnvironmentGenerationWorkerLike,
} from '../src/terra/lighting/environment/environment-generation-worker.ts';

function makeHdr(): Uint8Array {
  const header = new TextEncoder().encode(
    '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n',
  );
  const rowBytes = 4 + 4 * (1 + 8);
  const bytes = new Uint8Array(header.byteLength + 4 * rowBytes);
  bytes.set(header);
  let cursor = header.byteLength;
  for (let row = 0; row < 4; row += 1) {
    bytes.set([2, 2, 0, 8], cursor);
    cursor += 4;
    for (let channel = 0; channel < 4; channel += 1) {
      bytes[cursor++] = 8;
      for (let column = 0; column < 8; column += 1) {
        bytes[cursor++] = [24, 32, 48, 130][channel]!;
      }
    }
  }
  return bytes;
}

class TransferWorker implements TerraEnvironmentGenerationWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: { readonly message?: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  request?: TerraEnvironmentGenerationRequest;
  ownedTransfer?: ArrayBuffer;
  terminated = false;

  postMessage(message: unknown, transfer?: Transferable[]): void {
    assert.equal(transfer?.length, 1, 'one owned encoded input buffer is transferred');
    const transferBuffer = transfer![0] as ArrayBuffer;
    const posted = structuredClone(message, { transfer: [transferBuffer] }) as TerraEnvironmentGenerationRequest;
    this.ownedTransfer = transferBuffer;
    this.request = posted;
    assert.equal(transferBuffer.byteLength, 0, 'the mock applies browser structured-clone transfer semantics');
  }

  terminate(): void { this.terminated = true; }

  respondWithCoreResult(): void {
    assert.ok(this.request);
    const result = runTerraEnvironmentGenerationRequest(this.request);
    this.onmessage?.({ data: result });
  }

  fail(message: string): void {
    this.onerror?.({ message });
  }
}

test('transfers never detach the caller HDR; worker errors keep the last committed environment and source remains reusable', async () => {
  const sourceBacking = new Uint8Array(23 + 256 + 19);
  sourceBacking.fill(0xa7);
  const hdr = makeHdr();
  sourceBacking.set(hdr, 23);
  const source = sourceBacking.subarray(23, 23 + hdr.byteLength);
  const originalBytes = Array.from(sourceBacking);
  const workers: TransferWorker[] = [];
  const client = createTerraEnvironmentGenerationWorker({
    workerFactory: () => {
      const worker = new TransferWorker();
      workers.push(worker);
      return worker;
    },
  });

  let visibleEnvironment: TerraEnvironmentGenerationResult | { readonly kind: 'procedural' } = {
    kind: 'procedural',
  };
  const install = async (): Promise<void> => {
    const candidate = await client.prepare({ hdr: source, yawRadians: 0.2 });
    client.commitIfCurrent(
      candidate.generation,
      candidate,
      (ready) => { visibleEnvironment = ready; },
      () => {},
    );
  };

  const firstInstall = install();
  const firstWorker = workers[0]!;
  assert.notEqual(firstWorker.ownedTransfer, source.buffer);
  assert.equal(firstWorker.request!.encodedHdr.byteLength, source.byteLength);
  assert.deepEqual(Array.from(sourceBacking), originalBytes);
  firstWorker.respondWithCoreResult();
  await firstInstall;
  const previouslyCommitted = visibleEnvironment;
  assert.notEqual(previouslyCommitted, null);
  assert.deepEqual(Array.from(sourceBacking), originalBytes);

  const failedInstall = install();
  const failedWorker = workers[1]!;
  assert.notEqual(failedWorker.ownedTransfer, source.buffer);
  assert.deepEqual(Array.from(sourceBacking), originalBytes);
  failedWorker.fail('synthetic worker failure');
  await assert.rejects(failedInstall, /synthetic worker failure/);
  assert.equal(visibleEnvironment, previouslyCommitted, 'failed preparation never publishes a partial replacement');
  assert.deepEqual(Array.from(sourceBacking), originalBytes, 'failed transfer leaves the source reusable');

  client.cancel();
  const afterReset = visibleEnvironment;
  assert.equal(afterReset, previouslyCommitted, 'cancelling candidate work does not implicitly replace committed state');
  assert.deepEqual(Array.from(sourceBacking), originalBytes);

  const retryInstall = install();
  const retryWorker = workers[2]!;
  retryWorker.respondWithCoreResult();
  await retryInstall;
  assert.notEqual(visibleEnvironment, previouslyCommitted, 'the same retained source can be loaded again after failure/cancel');
  assert.deepEqual(Array.from(sourceBacking), originalBytes);
  assert.equal(firstWorker.terminated, true);
  assert.equal(failedWorker.terminated, true);
  assert.equal(retryWorker.terminated, true);
  client.dispose();
});

test('viewer invalidates a previous HDR candidate before size/read/yaw failure paths', () => {
  const viewer = readFileSync(new URL('./support/terra/viewer/glb-viewer.ts', import.meta.url), 'utf8');
  assert.match(viewer, /createViewerDiffuseEnvironmentController\(\{/);
  assert.match(viewer, /cancelViewerSpecularRequest, prepareViewerSpecularEnvironment/);
  const source = readFileSync(new URL('../src/terra/viewer/effects/viewer-diffuse-environment-controller.ts', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
  const start = source.indexOf('async function loadLocalDiffuseHdr(file: File): Promise<void> {');
  assert.notEqual(start, -1, 'private HDR loader remains present');
  const end = source.indexOf('\n}\n', start);
  assert.notEqual(end, -1, 'HDR loader body is complete');
  const body = source.slice(start, end);
  const cancel = body.indexOf('cancelViewerSpecularRequest();');
  const sizeCheck = body.indexOf('if (file.size > ctx.MAX_VIEWER_HDR_INPUT_BYTES)');
  const asyncRead = body.indexOf('await file.arrayBuffer()');
  const apply = body.indexOf('applyLocalDiffuseHdr(bytes, file.name, requestId);');
  assert.ok(cancel >= 0 && sizeCheck > cancel && asyncRead > cancel && apply > cancel,
    'a new selection must invalidate prior worker and queued work before oversize, read failure, or later yaw validation');
});
