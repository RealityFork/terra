import {
  solveTerraDiffusePatchGiCpu,
  solveTerraDiffusePatchGiCpuSampled,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createTerraPatchDiffuseGiSampledGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import { createTerraTemporalGpuPass } from '../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';
import {
  createTerraPatchGiCpuTemporalAccumulator,
  createTerraPatchGiTemporalSignature,
} from '../src/terra/gi/patch/patch-gi-temporal.ts';

function makePatches(): TerraDiffusePatch[] {
  const result: TerraDiffusePatch[] = [];
  for (let index = 0; index < 8; index += 1) {
    const x = index * 1.1;
    result.push({
      center: [x, 0, 0], area: 0.75 + index * 0.025, normal: [0, 1, 0],
      albedo: [0.78, 0.64, 0.52], radiance: [0, 0, 0],
    });
  }
  for (let index = 0; index < 8; index += 1) {
    const x = index * 1.1;
    result.push({
      center: [x + 0.2, 2, 0], area: 0.9 + index * 0.03, normal: [0, -1, 0],
      albedo: [0.66, 0.81, 0.9], radiance: [1.5 + index * 0.12, 0.8 + index * 0.08, 0.4 + index * 0.04],
    });
  }
  return result;
}

function wallAtX(x: number): TerraGiTriangle[] {
  return [
    { a: [x, -1, -2], b: [x, 3, -2], c: [x, 3, 2] },
    { a: [x, -1, -2], b: [x, 3, 2], c: [x, -1, 2] },
  ];
}

function bytesOf(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

async function readMapped(buffer: GPUBuffer): Promise<Float32Array> {
  await buffer.mapAsync(GPUMapMode.READ);
  const values = new Float32Array(buffer.getMappedRange().slice(0));
  buffer.unmap();
  return values;
}

function relativeRms(actual: ArrayLike<number>, expected: ArrayLike<number>): number {
  let error = 0;
  let magnitude = 0;
  for (let index = 0; index < expected.length; index += 1) {
    const delta = actual[index]! - expected[index]!;
    error += delta * delta;
    magnitude += expected[index]! * expected[index]!;
  }
  return Math.sqrt(error / Math.max(magnitude, 1e-24));
}

function rgbFromRgba(values: Float32Array, patchCount: number): Float32Array {
  const result = new Float32Array(patchCount * 3);
  for (let patch = 0; patch < patchCount; patch += 1) {
    result.set(values.subarray(patch * 4, patch * 4 + 3), patch * 3);
  }
  return result;
}

export async function runTerraPatchGiSampledGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const uncaptured: string[] = [];
  const onError = (event: Event) => uncaptured.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  const owned: GPUBuffer[] = [];
  let sampledPass: Awaited<ReturnType<typeof createTerraPatchDiffuseGiSampledGpuPass>> | undefined;
  let temporalPass: Awaited<ReturnType<typeof createTerraTemporalGpuPass>> | undefined;

  const makeBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
    const buffer = device.createBuffer({ label, size, usage });
    owned.push(buffer);
    return buffer;
  };

  try {
    const patches = makePatches();
    const patchCount = patches.length;
    const samplesPerReceiver = 8;
    const seedCount = 512;
    sampledPass = await createTerraPatchDiffuseGiSampledGpuPass(device, patchCount, 8);
    const resultBytes = patchCount * 16;
    const aggregate = makeBuffer(
      'sampled GI multi-seed output aggregate',
      seedCount * resultBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    );
    const aggregateReadback = makeBuffer(
      'sampled GI aggregate readback',
      seedCount * resultBytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const singleton = sampledPass.encode([patches[0]!], [], { samplesPerReceiver: 64, seed: 9 });
    const singletonCopy = device.createCommandEncoder({ label: 'read one-patch zero-source result' });
    singletonCopy.copyBufferToBuffer(singleton, 0, aggregateReadback, 0, 16);
    device.queue.submit([singletonCopy.finish()]);
    const singletonValues = await readMapped(aggregateReadback);
    if (singletonValues[0] !== 0 || singletonValues[1] !== 0 ||
        singletonValues[2] !== 0 || singletonValues[3] !== 1) {
      throw new Error('one-patch GPU scene must have zero non-self bounce and finite alpha');
    }
    const cpuTotal = new Float64Array(patchCount * 3);

    for (let seedIndex = 0; seedIndex < seedCount; seedIndex += 1) {
      const seed = (0x6d2b79f5 + Math.imul(seedIndex, 0x9e3779b9)) >>> 0;
      const output = sampledPass.encode(patches, [], { samplesPerReceiver, seed });
      const exactSeedCpu = solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver, seed });
      for (let index = 0; index < cpuTotal.length; index += 1) cpuTotal[index] += exactSeedCpu.radiance[index]!;
      const copy = device.createCommandEncoder({ label: 'collect sampled GI GPU output' });
      copy.copyBufferToBuffer(output, 0, aggregate, seedIndex * resultBytes, resultBytes);
      device.queue.submit([copy.finish()]);
    }

    const copyAll = device.createCommandEncoder({ label: 'read sampled GI multi-seed aggregate' });
    copyAll.copyBufferToBuffer(aggregate, 0, aggregateReadback, 0, seedCount * resultBytes);
    device.queue.submit([copyAll.finish()]);
    const gpuSamples = await readMapped(aggregateReadback);
    const gpuMean = new Float64Array(patchCount * 3);
    const cpuSampleMean = new Float64Array(patchCount * 3);
    for (let seedIndex = 0; seedIndex < seedCount; seedIndex += 1) {
      for (let patch = 0; patch < patchCount; patch += 1) {
        for (let channel = 0; channel < 3; channel += 1) {
          gpuMean[patch * 3 + channel] += gpuSamples[seedIndex * patchCount * 4 + patch * 4 + channel]!;
        }
      }
    }
    for (let index = 0; index < cpuTotal.length; index += 1) cpuSampleMean[index] = cpuTotal[index]! / seedCount;
    for (let index = 0; index < gpuMean.length; index += 1) gpuMean[index] /= seedCount;
    const exact = solveTerraDiffusePatchGiCpu(patches);
    const gpuVsExact = relativeRms(gpuMean, exact);
    const cpuVsExact = relativeRms(cpuSampleMean, exact);
    const gpuVsCpu = relativeRms(gpuMean, cpuSampleMean);
    if (gpuVsExact > 0.12 || gpuVsCpu > 0.12) {
      throw new Error(
        'multi-seed means disagree: GPU/exact=' + gpuVsExact + ', CPU/exact=' + cpuVsExact + ', GPU/CPU=' + gpuVsCpu,
      );
    }

    const depth = makeBuffer('sampled GI current depth', patchCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const normals = makeBuffer('sampled GI current normals', resultBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const history = makeBuffer('sampled GI history', resultBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const uv = makeBuffer('sampled GI identity reprojection', patchCount * 8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const frameReadback = makeBuffer('sampled GI temporal frame readback', resultBytes * 2, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    device.queue.writeBuffer(depth, 0, bytesOf(new Float32Array(patchCount)));
    const normalFloats = new Float32Array(patchCount * 4);
    const uvFloats = new Float32Array(patchCount * 2);
    for (let patch = 0; patch < patchCount; patch += 1) {
      normalFloats.set([0, 1, 0, 0], patch * 4);
      uvFloats.set([(patch + 0.5) / patchCount, 0.5], patch * 2);
    }
    device.queue.writeBuffer(normals, 0, bytesOf(normalFloats));
    device.queue.writeBuffer(uv, 0, bytesOf(uvFloats));
    temporalPass = await createTerraTemporalGpuPass(device, {
      width: patchCount,
      height: 1,
      historyWidth: patchCount,
      historyHeight: 1,
      buffers: {
        currentRadiance: sampledPass.outputBuffer,
        currentDepth: depth,
        currentNormals: normals,
        historyRadiance: history,
        historyDepth: depth,
        historyNormals: normals,
        historyUv: uv,
      },
      options: {
        historyWeight: 0.5,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      },
      historyValid: false,
    });
    const cpuHistory = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.5, maxPatches: patchCount });
    let priorSignature: Float32Array | undefined;
    const temporalRows: string[] = [];

    const runTemporal = async (
      label: string,
      framePatches: TerraDiffusePatch[],
      blockers: TerraGiTriangle[],
      seed: number,
    ): Promise<{ usedHistory: boolean; current: Float32Array; filtered: Float32Array }> => {
      const signature = createTerraPatchGiTemporalSignature({
        patches: framePatches,
        blockers,
        sourceValues: [0, 0, 0, 0],
      });
      const historyValid = priorSignature !== undefined &&
        priorSignature.length === signature.length &&
        priorSignature.every((value, index) => value === signature[index]);
      sampledPass!.encode(framePatches, blockers, { samplesPerReceiver: 4, seed });
      const currentCopy = device.createCommandEncoder({ label: 'sampled GI current and temporal output readback' });
      temporalPass!.update({
        historyWeight: 0.5,
        depthThreshold: 0,
        normalDotThreshold: 0.999,
        neighborhoodClampExpansion: 1e4,
      }, historyValid);
      temporalPass!.encode(currentCopy);
      currentCopy.copyBufferToBuffer(sampledPass!.outputBuffer, 0, frameReadback, 0, resultBytes);
      currentCopy.copyBufferToBuffer(temporalPass!.outputBuffer, 0, history, 0, resultBytes);
      currentCopy.copyBufferToBuffer(temporalPass!.outputBuffer, 0, frameReadback, resultBytes, resultBytes);
      device.queue.submit([currentCopy.finish()]);
      const mapped = await readMapped(frameReadback);
      const current = rgbFromRgba(mapped.slice(0, patchCount * 4), patchCount);
      const filtered = rgbFromRgba(mapped.slice(patchCount * 4), patchCount);
      const cpu = cpuHistory.accumulate(current, signature);
      const cpuVsGpu = relativeRms(filtered, cpu.radiance);
      if (cpu.usedHistory !== historyValid) throw new Error(label + ': CPU history acceptance differs');
      if (cpuVsGpu > 2e-4) throw new Error(label + ': CPU/GPU temporal result mismatch, relative RMS=' + cpuVsGpu);
      if (!historyValid && relativeRms(filtered, current) > 2e-5) {
        throw new Error(label + ': stale temporal value survived invalidation');
      }
      temporalRows.push(label + ': history=' + (historyValid ? 'accepted' : 'reset') +
        ', temporal/CPU relative RMS=' + cpuVsGpu.toExponential(2));
      priorSignature = signature;
      return { usedHistory: historyValid, current, filtered };
    };

    const initialPatches = makePatches();
    const first = await runTemporal('first stochastic frame', initialPatches, [], 101);
    const stable = await runTemporal('new seed, unchanged lights and geometry', initialPatches, [], 202);
    const movedWall = await runTemporal('moved blocker', initialPatches, wallAtX(3.7), 303);
    const changedLight = makePatches();
    changedLight[15] = { ...changedLight[15]!, radiance: [4.2, 2.7, 1.3] };
    const movedLight = await runTemporal('changed emitter radiance', changedLight, wallAtX(3.7), 404);
    if (first.usedHistory || !stable.usedHistory || movedWall.usedHistory || movedLight.usedHistory) {
      throw new Error('history must only persist across changed seeds with unchanged lights and geometry');
    }
    if (relativeRms(movedWall.filtered, movedWall.current) > 2e-5 ||
        relativeRms(movedLight.filtered, movedLight.current) > 2e-5) {
      throw new Error('changed blocker or light retained history');
    }
    if (uncaptured.length) throw new Error('uncaptured WebGPU validation errors: ' + uncaptured.join('; '));
    return [
      'PASS: sampled GPU patch solver and temporal accumulation fixture.',
      'Samples per receiver: ' + samplesPerReceiver + '; seeds: ' + seedCount + '; hard limits: 64 per receiver, 8192 total.',
      'Mean relative RMS: GPU vs full CPU=' + gpuVsExact.toFixed(4) +
        ', CPU sampled vs full CPU=' + cpuVsExact.toFixed(4) + ', GPU vs CPU sampled=' + gpuVsCpu.toFixed(4),
      ...temporalRows,
      'The temporal test retains history when only seed changes, and resets on blocker geometry or emitter radiance change.',
      'This fixture checks statistics for one deterministic sample set; it does not claim noise reduction or performance.',
    ].join('\n');
  } finally {
    device.removeEventListener('uncapturederror', onError);
    temporalPass?.dispose();
    sampledPass?.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* device loss cleanup */ } }
    try { device.destroy(); } catch { /* cleanup */ }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runTerraPatchGiSampledGpuFixture().then((message) => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});
