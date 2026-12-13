import assert from "node:assert/strict";
import test from "node:test";
import {
  MAX_SPECULAR_IBL_JOB_BYTES,
  MAX_SPECULAR_IBL_WORK_UNITS,
  SpecularIblWorkerBudgetError,
  SpecularIblWorkerBusyError,
  SpecularIblWorkerCancelledError,
  SpecularIblWorkerDisposedError,
  createTerraSpecularIblPrecomputer,
  estimateSpecularIblWorkerJob,
  runSpecularIblWorkerRequest,
  type SpecularIblWorkerRequest,
  type SpecularIblWorkerSuccess,
  type TerraSpecularIblWorkerLike,
} from "../src/terra/lighting/environment/specular-ibl-worker.ts";

class MockWorker implements TerraSpecularIblWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: { readonly message?: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  message: SpecularIblWorkerRequest | undefined;
  transfer: Transferable[] = [];
  terminated = false;
  throwOnPost = false;
  postMessage(message: unknown, transfer: Transferable[] = []): void {
    if (this.throwOnPost) throw new Error("post failed");
    this.message = message as SpecularIblWorkerRequest;
    this.transfer = transfer;
  }
  terminate(): void { this.terminated = true; }
  respond(): SpecularIblWorkerSuccess {
    assert.ok(this.message);
    const result = runSpecularIblWorkerRequest(this.message);
    this.onmessage?.({ data: result });
    return result;
  }
  send(data: unknown): void { this.onmessage?.({ data }); }
}
function environment(rgb = new Float32Array([1, 2, 3])) {
  return { width: 1, height: 1, rgb };
}
const tinyPrefilter = { faceSize: 2, sampleCount: 1, mipCount: 2 };
const tinyLut = { width: 2, height: 2, sampleCount: 1 };

test("worker work estimate includes prefilter and LUT under one conservative cap", () => {
  const estimate = estimateSpecularIblWorkerJob(1, 1, tinyPrefilter, tinyLut);
  assert.equal(estimate.prefilterTexelCount, 30);
  assert.equal(estimate.sampleWorkUnits, 34);
  assert.equal(estimate.cpuArrayBytes, 1 * 12 + 30 * 12 + 2 * 2 * 8);

  assert.throws(
    () => estimateSpecularIblWorkerJob(1024, 1024,
      { faceSize: 128, sampleCount: 4096 },
      { width: 512, height: 512, sampleCount: 4096 }),
    SpecularIblWorkerBudgetError,
  );
  assert.ok(MAX_SPECULAR_IBL_WORK_UNITS > 0 && MAX_SPECULAR_IBL_JOB_BYTES > 0);
});

test("worker rejects non-finite or negative linear RGB without scanning it on caller thread", () => {
  const badRgb = new Float32Array([Number.NaN, -1, 1]);
  assert.throws(() => runSpecularIblWorkerRequest({
    type: "precompute",
    id: 1,
    environmentWidth: 1,
    environmentHeight: 1,
    environmentRgb: badRgb.buffer,
    options: {
      faceSize: 2,
      prefilterSamples: 1,
      mipCount: 2,
      lutWidth: 2,
      lutHeight: 2,
      lutSamples: 1,
    },
  }), /finite and non-negative/);
  const outOfHalfRange = new Float32Array([65505, 0, 0]);
  assert.throws(() => runSpecularIblWorkerRequest({
    type: "precompute",
    id: 2,
    environmentWidth: 1,
    environmentHeight: 1,
    environmentRgb: outOfHalfRange.buffer,
    options: {
      faceSize: 2,
      prefilterSamples: 1,
      mipCount: 2,
      lutWidth: 2,
      lutHeight: 2,
      lutSamples: 1,
    },
  }), /exceeds rgba16float finite range/);
});

test("preflight validation and aggregate budget reject before worker creation or input clone", async () => {
  let creations = 0;
  const client = createTerraSpecularIblPrecomputer({
    workerFactory: () => { creations += 1; return new MockWorker(); },
  });
  await assert.rejects(client.precompute({
    environment: { width: 1, height: 1, rgb: new Float32Array([0, 1]) },
    prefilter: tinyPrefilter,
    lut: tinyLut,
  }), /exact-size Float32 RGB/);
  await assert.rejects(client.precompute({
    environment: {
      width: 1024,
      height: 1024,
      rgb: new Float32Array(1024 * 1024 * 3),
    },
    prefilter: { faceSize: 128, sampleCount: 4096 },
    lut: { width: 512, height: 512, sampleCount: 4096 },
  }), SpecularIblWorkerBudgetError);
  assert.equal(creations, 0);
  client.dispose();
});

test("copies then transfers bounded input; validates and returns worker result", async () => {
  const worker = new MockWorker();
  const original = environment();
  Object.defineProperty(original.rgb, "slice", { value: () => original.rgb });
  const callerBuffer = original.rgb.buffer;
  const client = createTerraSpecularIblPrecomputer({ workerFactory: () => worker });
  const promise = client.precompute({
    environment: original,
    prefilter: tinyPrefilter,
    lut: tinyLut,
  });
  assert.ok(worker.message);
  assert.notEqual(worker.message.environmentRgb, callerBuffer);
  assert.equal(callerBuffer.byteLength, 12, "caller-owned source buffer must not be detached");
  assert.deepEqual([...new Float32Array(worker.message.environmentRgb)], [1, 2, 3]);
  assert.deepEqual(worker.transfer, [worker.message.environmentRgb]);
  const rawResult = worker.respond();
  const result = await promise;
  assert.equal(result.sampleWorkUnits, 34);
  assert.equal(result.cpuArrayBytes, 1 * 12 + 30 * 12 + 4 * 8);
  assert.equal(result.prefilter.texelCount, 30);
  assert.equal(result.lut.ab.length, 8);
  assert.equal(rawResult.id, 1);
  assert.equal(worker.terminated, true);
  client.dispose();
});

test("only one job is active; abort terminates and stale reply cannot settle a later job", async () => {
  const workers: MockWorker[] = [];
  const client = createTerraSpecularIblPrecomputer({
    workerFactory: () => {
      const worker = new MockWorker();
      workers.push(worker);
      return worker;
    },
  });
  const abort = new AbortController();
  const first = client.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut, signal: abort.signal,
  });
  const oldMessageHandler = workers[0]!.onmessage;
  await assert.rejects(client.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  }), SpecularIblWorkerBusyError);
  abort.abort();
  await assert.rejects(first, SpecularIblWorkerCancelledError);
  assert.equal(workers[0]!.terminated, true);

  const second = client.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  });
  const stale = runSpecularIblWorkerRequest(workers[0]!.message!);
  oldMessageHandler?.({ data: stale });
  let secondSettled = false;
  void second.then(() => { secondSettled = true; });
  await Promise.resolve();
  assert.equal(secondSettled, false);
  workers[1]!.respond();
  assert.equal((await second).prefilter.texelCount, 30);
  client.dispose();
});

test("dispose is idempotent, cancels inflight work and rejects future requests", async () => {
  const worker = new MockWorker();
  const client = createTerraSpecularIblPrecomputer({ workerFactory: () => worker });
  const pending = client.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  });
  client.dispose();
  client.dispose();
  await assert.rejects(pending, SpecularIblWorkerCancelledError);
  await assert.rejects(client.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  }), SpecularIblWorkerDisposedError);
  assert.equal(worker.terminated, true);
  assert.equal(worker.onmessage, null);
});

test("pre-abort and worker protocol failures settle exactly once", async () => {
  let creations = 0;
  const alreadyAborted = new AbortController();
  alreadyAborted.abort();
  const client = createTerraSpecularIblPrecomputer({
    workerFactory: () => { creations += 1; return new MockWorker(); },
  });
  await assert.rejects(client.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut, signal: alreadyAborted.signal,
  }), SpecularIblWorkerCancelledError);
  assert.equal(creations, 0);

  const failed = new MockWorker();
  const failClient = createTerraSpecularIblPrecomputer({ workerFactory: () => failed });
  const pending = failClient.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  });
  failed.onmessage?.({ data: { type: "error", id: failed.message!.id, message: "worker calculation failed" } });
  await assert.rejects(pending, /worker calculation failed/);
  failed.onerror?.({ message: "late duplicate error" });
  assert.equal(failed.terminated, true);
  failClient.dispose();
  client.dispose();
});

test("rejects non-finite prefilter and out-of-range LUT values from worker", async () => {
  const faceWorker = new MockWorker();
  const faceClient = createTerraSpecularIblPrecomputer({ workerFactory: () => faceWorker });
  const facePending = faceClient.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  });
  const badFace = runSpecularIblWorkerRequest(faceWorker.message!);
  badFace.prefilter.levels[0]!.faces[0]![0] = Number.NaN;
  faceWorker.send(badFace);
  await assert.rejects(facePending, /non-finite, negative, or outside rgba16float range/);
  assert.equal(faceWorker.terminated, true);
  faceClient.dispose();

  const brightWorker = new MockWorker();
  const brightClient = createTerraSpecularIblPrecomputer({ workerFactory: () => brightWorker });
  const brightPending = brightClient.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  });
  const tooBright = runSpecularIblWorkerRequest(brightWorker.message!);
  tooBright.prefilter.levels[0]!.faces[0]![0] = 65505;
  brightWorker.send(tooBright);
  await assert.rejects(brightPending, /outside rgba16float range/);
  brightClient.dispose();

  const lutWorker = new MockWorker();
  const lutClient = createTerraSpecularIblPrecomputer({ workerFactory: () => lutWorker });
  const lutPending = lutClient.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  });
  const badLut = runSpecularIblWorkerRequest(lutWorker.message!);
  badLut.lut.ab[0] = -1;
  lutWorker.send(badLut);
  await assert.rejects(lutPending, /invalid coefficient/);
  assert.equal(lutWorker.terminated, true);
  lutClient.dispose();
});

test("postMessage exceptions and malformed outputs release the worker", async () => {
  const throwing = new MockWorker();
  throwing.throwOnPost = true;
  const a = createTerraSpecularIblPrecomputer({ workerFactory: () => throwing });
  await assert.rejects(a.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  }), /Could not dispatch/);
  assert.equal(throwing.terminated, true);
  a.dispose();

  const malformed = new MockWorker();
  const b = createTerraSpecularIblPrecomputer({ workerFactory: () => malformed });
  const pending = b.precompute({
    environment: environment(), prefilter: tinyPrefilter, lut: tinyLut,
  });
  malformed.send({ type: "result", id: malformed.message!.id, prefilter: {}, lut: {} });
  await assert.rejects(pending, /metadata|Malformed|invalid/i);
  assert.equal(malformed.terminated, true);
  b.dispose();
});
