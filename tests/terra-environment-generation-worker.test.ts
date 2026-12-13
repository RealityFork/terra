import assert from 'node:assert/strict';
import test from 'node:test';
import { projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { convertRadianceStandardRgbToLinearSrgb } from '../src/terra/lighting/environment/radiance-color.ts';
import { decodeTerraRgbe } from '../src/terra/lighting/environment/rgbe.ts';
import { prefilterSpecularEnvironment } from '../src/terra/lighting/environment/specular-ibl.ts';
import {
  MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES,
  MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS,
  MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES,
  TerraEnvironmentGenerationError,
  estimateTerraEnvironmentGeneration,
  inspectTerraEnvironmentRgbeDimensions,
  normalizeTerraEnvironmentYawRadians,
} from '../src/terra/lighting/environment/environment-generation-contract.ts';
import {
  createTerraEnvironmentGenerationWorker,
  type TerraEnvironmentGenerationWorkerLike,
} from '../src/terra/lighting/environment/environment-generation-worker.ts';
import {
  runTerraEnvironmentGenerationRequest,
  type TerraEnvironmentGenerationRequest,
  type TerraEnvironmentGenerationResult,
} from '../src/terra/lighting/environment/environment-generation-core.ts';

function rgbEHeader(width: number, height: number): Uint8Array {
  return new TextEncoder().encode(
    '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ' + height + ' +X ' + width + '\n',
  );
}

function makeHdr(
  width = 8,
  height = 4,
  pixel: readonly [number, number, number, number] = [0, 255, 0, 128],
  rightPixel?: readonly [number, number, number, number],
): Uint8Array {
  const header = rgbEHeader(width, height);
  const stride = 4 + 4 * (1 + width);
  const bytes = new Uint8Array(header.byteLength + height * stride);
  bytes.set(header);
  let cursor = header.byteLength;
  for (let row = 0; row < height; row += 1) {
    bytes.set([2, 2, (width >>> 8) & 0xff, width & 0xff], cursor);
    cursor += 4;
    for (let channel = 0; channel < 4; channel += 1) {
      bytes[cursor++] = width;
      for (let column = 0; column < width; column += 1) {
        const sample = rightPixel && column >= width / 2 ? rightPixel : pixel;
        bytes[cursor++] = sample[channel]!;
      }
    }
  }
  return bytes;
}

function generationRequest(
  encoded: Uint8Array,
  generation = 1,
  yawRadians = 0,
): TerraEnvironmentGenerationRequest {
  const dimensions = inspectTerraEnvironmentRgbeDimensions(encoded);
  const estimate = estimateTerraEnvironmentGeneration(encoded.byteLength, dimensions.width, dimensions.height, {
    yawRadians,
    prefilter: { faceSize: 4, sampleCount: 4, mipCount: 3 },
    lut: { width: 2, height: 2, sampleCount: 4 },
  });
  const owned = encoded.slice();
  return {
    type: 'generate',
    requestId: generation,
    generation,
    width: estimate.width,
    height: estimate.height,
    yawRadians,
    encodedHdr: owned.buffer,
    profile: estimate.profile,
  };
}

function assertDeepFloatEqual(actual: Float32Array, expected: Float32Array): void {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    assert.ok(Math.abs(actual[i]! - expected[i]!) <= 1e-6, 'float mismatch at ' + i);
  }
}

test('one decoded Radiance image supplies yawed linear-sRGB SH and raw Radiance-RGB specular cube', () => {
  const hdr = makeHdr();
  const decoded = decodeTerraRgbe(hdr, {
    maxInputBytes: 1024,
    maxDimension: 32767,
    maxPixels: 512 * 1024,
    maxOutputBytes: 512 * 1024 * 12,
  });
  const request = generationRequest(hdr, 7, Math.PI / 2);
  const result = runTerraEnvironmentGenerationRequest(request);

  assert.equal(result.generation, 7);
  assert.equal(result.requestId, 7);
  assert.equal(result.width, 8);
  assert.equal(result.height, 4);
  const canonicalYaw = normalizeTerraEnvironmentYawRadians(request.yawRadians);
  assert.equal(result.yawRadians, canonicalYaw, 'result metadata matches the shared f32-canonical yaw');
  assert.equal(result.sourceColorSpace, 'Radiance-standard-RGB');
  assert.equal(result.specularColorSpace, 'Radiance-standard-RGB');
  assert.equal(result.diffuseColorSpace, 'linear-sRGB');
  assert.equal(result.colorTransformId, 'radiance-standard-rgb-to-linear-srgb-preserve-xyz-no-adaptation-v1');

  const rawYawedSh = projectDiffuseEnvironmentSH(decoded.pixels, decoded.width, decoded.height, {
    yawRadians: canonicalYaw,
  });
  const expectedSh = Float32Array.from(convertRadianceStandardRgbToLinearSrgb(rawYawedSh.coefficients));
  assertDeepFloatEqual(result.diffuseCoefficients, expectedSh);
  assert.ok(result.diffuseCoefficients[0]! < 0, 'valid Radiance green keeps its negative linear-sRGB red coefficient');

  const rawCube = prefilterSpecularEnvironment(
    { width: decoded.width, height: decoded.height, rgb: decoded.pixels },
    { faceSize: 4, sampleCount: 4, mipCount: 3 },
  );
  assert.equal(result.specular.prefilter.texelCount, rawCube.texelCount);
  for (let mip = 0; mip < rawCube.levels.length; mip += 1) {
    for (let face = 0; face < 6; face += 1) {
      assertDeepFloatEqual(result.specular.prefilter.levels[mip]!.faces[face]!, rawCube.levels[mip]!.faces[face]!);
    }
  }
  assert.ok(result.specular.prefilter.levels[0]!.faces[0]![1]! > 0.9);
});

test('yaw is generation metadata: SH follows it while the source cubemap stays yaw-neutral', () => {
  const hdr = makeHdr(8, 4, [0, 64, 0, 128], [0, 255, 0, 128]);
  const zero = runTerraEnvironmentGenerationRequest(generationRequest(hdr, 1, 0));
  const quarterTurn = runTerraEnvironmentGenerationRequest(generationRequest(hdr, 2, Math.PI / 2));
  assert.notDeepEqual(Array.from(zero.diffuseCoefficients), Array.from(quarterTurn.diffuseCoefficients));
  assert.equal(quarterTurn.yawRadians, normalizeTerraEnvironmentYawRadians(Math.PI / 2));
  for (let mip = 0; mip < zero.specular.prefilter.levels.length; mip += 1) {
    for (let face = 0; face < 6; face += 1) {
      assert.deepEqual(
        Array.from(quarterTurn.specular.prefilter.levels[mip]!.faces[face]!),
        Array.from(zero.specular.prefilter.levels[mip]!.faces[face]!),
      );
    }
  }
});

test('preflight bounds header dimensions, canonical yaw, work, and total arrays', () => {
  const hdr = makeHdr();
  for (const yaw of [Math.PI, -Math.PI, 2 * Math.PI + 0.25, 10_000_000.3, 1e12, Number.MAX_VALUE]) {
    const canonical = normalizeTerraEnvironmentYawRadians(yaw);
    assert.ok(Number.isFinite(canonical));
    assert.ok(Math.abs(canonical) <= Math.fround(Math.PI));
    assert.equal(Math.fround(canonical), canonical);
    assert.equal(normalizeTerraEnvironmentYawRadians(canonical), canonical, 'canonical yaw must be idempotent');
  }
  assert.throws(() => normalizeTerraEnvironmentYawRadians(Infinity), TerraEnvironmentGenerationError);
  assert.deepEqual(inspectTerraEnvironmentRgbeDimensions(hdr), { width: 8, height: 4 });
  const estimate = estimateTerraEnvironmentGeneration(hdr.byteLength, 8, 4, {
    yawRadians: 0,
    prefilter: { faceSize: 4, sampleCount: 4, mipCount: 3 },
    lut: { width: 2, height: 2, sampleCount: 4 },
  });
  assert.equal(estimate.encodedTransferBytes, hdr.byteLength);
  assert.equal(estimate.decodedRadianceBytes, 8 * 4 * 3 * 4);
  assert.equal(estimate.diffuseCoefficientBytes, 540);
  assert.ok(estimate.peakTypedArrayBytes <= MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES);
  assert.ok(estimate.operationWorkUnits <= MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS);
  assert.throws(
    () => estimateTerraEnvironmentGeneration(hdr.byteLength, 8, 4, {
      yawRadians: 0,
      prefilter: { faceSize: 128, sampleCount: 4096, mipCount: 8 },
      lut: { width: 512, height: 512, sampleCount: 4096 },
    }),
    TerraEnvironmentGenerationError,
  );
  assert.throws(
    () => inspectTerraEnvironmentRgbeDimensions(new Uint8Array(16 * 1024 * 1024 + 1)),
    TerraEnvironmentGenerationError,
  );
});

class ControlledWorker implements TerraEnvironmentGenerationWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: ((event: { readonly message?: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  request?: TerraEnvironmentGenerationRequest;
  transfer?: Transferable[];
  terminated = false;
  postMessage(message: unknown, transfer?: Transferable[]): void {
    this.request = message as TerraEnvironmentGenerationRequest;
    this.transfer = transfer;
  }
  terminate(): void { this.terminated = true; }
  respond(result: TerraEnvironmentGenerationResult): void {
    this.onmessage?.({ data: result });
  }
}

test('large raw yaw is canonicalized once for worker request, SH projection, and result metadata', async () => {
  const workers: ControlledWorker[] = [];
  const client = createTerraEnvironmentGenerationWorker({
    workerFactory: () => {
      const worker = new ControlledWorker();
      workers.push(worker);
      return worker;
    },
  });
  const rawYaw = 1e12;
  const canonicalYaw = normalizeTerraEnvironmentYawRadians(rawYaw);
  const promise = client.prepare({
    hdr: makeHdr(),
    yawRadians: rawYaw,
    prefilter: { faceSize: 4, sampleCount: 4, mipCount: 3 },
    lut: { width: 2, height: 2, sampleCount: 4 },
  });
  const worker = workers[0]!;
  assert.equal(worker.request!.yawRadians, canonicalYaw);
  const response = runTerraEnvironmentGenerationRequest(worker.request!);
  worker.respond(response);
  const result = await promise;
  assert.equal(result.yawRadians, canonicalYaw);
  const decoded = decodeTerraRgbe(makeHdr(), {
    maxInputBytes: 1024, maxDimension: 32767, maxPixels: 512 * 1024, maxOutputBytes: 512 * 1024 * 12,
  });
  const expected = Float32Array.from(convertRadianceStandardRgbToLinearSrgb(
    projectDiffuseEnvironmentSH(decoded.pixels, decoded.width, decoded.height, { yawRadians: canonicalYaw }).coefficients,
  ));
  assertDeepFloatEqual(result.diffuseCoefficients, expected);
  client.dispose();
});

test('worker client copies exact subarray bytes and refuses stale-generation commits', async () => {
  const hdr = makeHdr();
  const backing = new Uint8Array(hdr.byteLength + 13);
  backing.fill(0xa5);
  backing.set(hdr, 5);
  const sourceView = backing.subarray(5, 5 + hdr.byteLength);
  const sourceBefore = Array.from(backing);
  const workers: ControlledWorker[] = [];
  const client = createTerraEnvironmentGenerationWorker({
    workerFactory: () => {
      const worker = new ControlledWorker();
      workers.push(worker);
      return worker;
    },
  });
  const request = {
    hdr: sourceView,
    yawRadians: 0,
    prefilter: { faceSize: 4, sampleCount: 4, mipCount: 3 },
    lut: { width: 2, height: 2, sampleCount: 4 },
  };
  const firstPromise = client.prepare(request);
  const firstWorker = workers[0]!;
  assert.ok(firstWorker.request);
  assert.ok(firstWorker.transfer?.length === 1);
  assert.notEqual(firstWorker.request!.encodedHdr, sourceView.buffer);
  assert.equal(firstWorker.request!.encodedHdr.byteLength, sourceView.byteLength);
  assert.deepEqual(Array.from(backing), sourceBefore);
  const firstCallback = firstWorker.onmessage!;
  const firstResult = runTerraEnvironmentGenerationRequest(firstWorker.request!);

  const secondPromise = client.prepare(request);
  const secondWorker = workers[1]!;
  assert.equal(firstWorker.terminated, true);
  assert.equal(firstWorker.onmessage, null);
  firstCallback({ data: firstResult });
  await assert.rejects(firstPromise, { name: 'AbortError' });
  assert.equal(client.isCurrent(firstWorker.request!.generation), false);

  const secondResult = runTerraEnvironmentGenerationRequest(secondWorker.request!);
  secondWorker.respond(secondResult);
  const current = await secondPromise;
  let committed = 0;
  let discarded = 0;
  const commit = (candidate: TerraEnvironmentGenerationResult) => {
    assert.equal(candidate.generation, current.generation);
    committed += 1;
  };
  const discard = () => { discarded += 1; };
  assert.equal(client.commitIfCurrent(firstResult.generation, firstResult, commit, discard), false);
  assert.equal(committed, 0);
  assert.equal(discarded, 1);
  assert.equal(client.commitIfCurrent(current.generation, current, commit, discard), true);
  assert.equal(committed, 1);
  const commitFailure = new Error('candidate bind group failed');
  assert.throws(
    () => client.commitIfCurrent(current.generation, current, () => { throw commitFailure; }, discard),
    (error) => error === commitFailure,
  );
  assert.equal(discarded, 2, 'a failed atomic commit releases its candidate');
  assert.equal(backing.byteLength, sourceBefore.length);

  client.dispose();
});

test('AbortSignal abort terminates the active worker and invalidates its generation', async () => {
  const workers: ControlledWorker[] = [];
  const client = createTerraEnvironmentGenerationWorker({
    workerFactory: () => {
      const worker = new ControlledWorker();
      workers.push(worker);
      return worker;
    },
  });
  const controller = new AbortController();
  const promise = client.prepare({ hdr: makeHdr(), yawRadians: 0, signal: controller.signal });
  const worker = workers[0]!;
  const generation = worker.request!.generation;
  controller.abort();
  await assert.rejects(promise, { name: 'AbortError' });
  assert.equal(worker.terminated, true);
  assert.equal(worker.onmessage, null);
  assert.equal(worker.onerror, null);
  assert.equal(worker.onmessageerror, null);
  assert.equal(client.isCurrent(generation), false);
  client.dispose();
});

test('explicit cancel and dispose each terminate and reject active work exactly once', async () => {
  for (const action of ['cancel', 'dispose'] as const) {
    const workers: ControlledWorker[] = [];
    const client = createTerraEnvironmentGenerationWorker({
      workerFactory: () => {
        const worker = new ControlledWorker();
        workers.push(worker);
        return worker;
      },
    });
    const promise = client.prepare({ hdr: makeHdr(), yawRadians: 0 });
    const worker = workers[0]!;
    const generation = worker.request!.generation;
    client[action]();
    await assert.rejects(promise, { name: 'AbortError' });
    assert.equal(worker.terminated, true);
    assert.equal(worker.onmessage, null);
    assert.equal(client.isCurrent(generation), false);
    if (action === 'dispose') {
      await assert.rejects(client.prepare({ hdr: makeHdr(), yawRadians: 0 }), /disposed/);
    }
  }
});

test('worker absence fails closed and preflight errors happen before worker creation', async () => {
  const hdr = makeHdr();
  let factoryCalls = 0;
  const unavailable = createTerraEnvironmentGenerationWorker({
    workerFactory: () => {
      factoryCalls += 1;
      throw new Error('worker unavailable');
    },
  });
  const originalLength = hdr.byteLength;
  await assert.rejects(
    unavailable.prepare({ hdr, yawRadians: 0 }),
    /no synchronous fallback is used/,
  );
  assert.equal(factoryCalls, 1);
  assert.equal(hdr.byteLength, originalLength);
  unavailable.dispose();

  const preflightClient = createTerraEnvironmentGenerationWorker({
    workerFactory: () => {
      factoryCalls += 1;
      throw new Error('must not be reached');
    },
  });
  const oversized = new Uint8Array(MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES + 1);
  await assert.rejects(preflightClient.prepare({ hdr: oversized, yawRadians: 0 }), TerraEnvironmentGenerationError);
  assert.equal(factoryCalls, 1, 'oversized encoded input rejects before worker setup or input copy');
  preflightClient.dispose();
});
