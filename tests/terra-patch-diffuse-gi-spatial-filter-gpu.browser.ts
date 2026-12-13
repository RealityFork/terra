import {
  filterTerraPatchGiSpatialCpu,
  type TerraPatchGiSpatialFilterOptions,
} from '../src/terra/gi/patch/patch-diffuse-gi-spatial-filter.ts';
import { createTerraPatchGiSpatialGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-spatial-filter-gpu.ts';
import { createTerraPatchDiffuseGiSampledGpuPass } from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import type { TerraDiffusePatch, TerraGiTriangle } from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const filterOptions: TerraPatchGiSpatialFilterOptions = { radius: 0.76, minNormalDot: 0.9 };

function grid(): TerraDiffusePatch[] {
  const patches: TerraDiffusePatch[] = [];
  for (let side = 0; side < 2; side += 1) {
    for (let row = 0; row < 6; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        const x = side === 0 ? -0.75 + column * 0.25 : 0.25 + column * 0.25;
        patches.push({
          center: [x, row * 0.25, 0],
          area: 0.2,
          normal: [0, 0, 1],
          albedo: [1, 1, 1],
          radiance: [0, 0, 0],
        });
      }
    }
  }
  return patches;
}

function wallTriangles(): TerraGiTriangle[] {
  return [
    { a: [0, -2, -1], b: [0, 2, -1], c: [0, 2, 1] },
    { a: [0, -2, -1], b: [0, 2, 1], c: [0, -2, 1] },
  ];
}

function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state ^ (state >>> 15), 1 | state) + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function rgba(radiance: Float32Array, valid?: Uint8Array): Float32Array {
  const patchCount = radiance.length / 3;
  const packed = new Float32Array(patchCount * 4);
  for (let patch = 0; patch < patchCount; patch += 1) {
    if (valid?.[patch] === 0) continue;
    packed.set([
      radiance[patch * 3]!,
      radiance[patch * 3 + 1]!,
      radiance[patch * 3 + 2]!,
      1,
    ], patch * 4);
  }
  return packed;
}

function extractRgb(rgbaValues: Float32Array, patchCount: number): Float32Array {
  const result = new Float32Array(patchCount * 3);
  for (let patch = 0; patch < patchCount; patch += 1) {
    result.set(rgbaValues.subarray(patch * 4, patch * 4 + 3), patch * 3);
  }
  return result;
}

function relativeRms(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let error = 0;
  let norm = 0;
  for (let index = 0; index < b.length; index += 1) {
    const delta = a[index]! - b[index]!;
    error += delta * delta;
    norm += b[index]! * b[index]!;
  }
  return Math.sqrt(error / Math.max(norm, 1e-24));
}

async function readMapped(buffer: GPUBuffer): Promise<Float32Array> {
  await buffer.mapAsync(GPUMapMode.READ);
  const values = new Float32Array(buffer.getMappedRange().slice(0));
  buffer.unmap();
  return values;
}

export async function runTerraPatchGiSpatialGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const uncaptured: string[] = [];
  const onError = (event: Event) => uncaptured.push((event as GPUUncapturedErrorEvent).error.message);
  device.addEventListener('uncapturederror', onError);
  const owned: GPUBuffer[] = [];
  let spatial: Awaited<ReturnType<typeof createTerraPatchGiSpatialGpuPass>> | undefined;
  let sampled: Awaited<ReturnType<typeof createTerraPatchDiffuseGiSampledGpuPass>> | undefined;
  let sampledSpatial: Awaited<ReturnType<typeof createTerraPatchGiSpatialGpuPass>> | undefined;
  const makeBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
    const buffer = device.createBuffer({ label, size, usage });
    owned.push(buffer);
    return buffer;
  };
  const writeFloat32 = (buffer: GPUBuffer, values: Float32Array): void => {
    const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
    bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    device.queue.writeBuffer(buffer, 0, bytes);
  };

  try {
    const patches = grid();
    const blockers = wallTriangles();
    const count = patches.length;
    const bytesPerFrame = count * 16;
    const input = makeBuffer(
      'spatial filter synthetic sampled input',
      bytesPerFrame,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    spatial = await createTerraPatchGiSpatialGpuPass(device, count, blockers.length, input);
    const seedCount = 48;
    const aggregate = makeBuffer(
      'spatial filter multi-seed output',
      seedCount * bytesPerFrame,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    );
    const aggregateReadback = makeBuffer(
      'spatial filter multi-seed readback',
      seedCount * bytesPerFrame,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const cpuExpected: Float64Array[] = [];
    let inputErrorSquared = 0;
    let outputErrorSquared = 0;

    for (let seed = 1; seed <= seedCount; seed += 1) {
      const next = random(seed);
      const rgb = new Float32Array(count * 3);
      for (let index = 0; index < count; index += 1) {
        const base = index < 18 ? 1 : 4;
        const value = base + (next() - 0.5) * 0.8;
        rgb.set([value, value * 0.8, value * 0.6], index * 3);
      }
      const packedInput = rgba(rgb);
      writeFloat32(input, packedInput);
      const output = spatial.encode(patches, blockers, filterOptions);
      const copy = device.createCommandEncoder({ label: 'collect filtered noisy patch output' });
      copy.copyBufferToBuffer(output, 0, aggregate, (seed - 1) * bytesPerFrame, bytesPerFrame);
      device.queue.submit([copy.finish()]);
      const expected = filterTerraPatchGiSpatialCpu(patches, rgb, filterOptions, blockers);
      cpuExpected.push(Float64Array.from(expected));
      for (let index = 0; index < rgb.length; index += 1) {
        const base = index < 54 ? 1 : 4;
        const channelBase = base * [1, 0.8, 0.6][index % 3]!;
        const before = rgb[index]! - channelBase;
        const after = expected[index]! - channelBase;
        inputErrorSquared += before * before;
        outputErrorSquared += after * after;
      }
    }

    const aggregateCopy = device.createCommandEncoder({ label: 'read filtered noisy patch outputs' });
    aggregateCopy.copyBufferToBuffer(aggregate, 0, aggregateReadback, 0, seedCount * bytesPerFrame);
    device.queue.submit([aggregateCopy.finish()]);
    const gpuAggregate = await readMapped(aggregateReadback);
    const cpuVarianceRatio = outputErrorSquared / inputErrorSquared;
    if (cpuVarianceRatio >= 0.4) {
      throw new Error('CPU oracle did not reduce within-side noise enough: ratio=' + cpuVarianceRatio);
    }
    let maxGpuCpuError = 0;
    for (let seed = 0; seed < seedCount; seed += 1) {
      const offset = seed * count * 4;
      const actual = extractRgb(gpuAggregate.subarray(offset, offset + count * 4), count);
      const expected = cpuExpected[seed]!;
      const delta = relativeRms(actual, expected);
      maxGpuCpuError = Math.max(maxGpuCpuError, delta);
      if (delta > 2e-5) {
        throw new Error('GPU/CPU spatial output mismatch at seed ' + seed + ': relative RMS=' + delta);
      }
    }
    const gpuOutputErrorSquared = gpuAggregate.reduce((sum, value, index) => {
      const patchIndex = Math.floor((index % (count * 4)) / 4);
      const channel = index % 4;
      if (channel === 3) return sum;
      const base = patchIndex < 18 ? 1 : 4;
      const expected = base * [1, 0.8, 0.6][channel]!;
      const difference = value - expected;
      return sum + difference * difference;
    }, 0);
    const gpuVarianceRatio = gpuOutputErrorSquared / inputErrorSquared;
    if (gpuVarianceRatio >= 0.4) {
      throw new Error('GPU filter failed the measured within-side variance check: ratio=' + gpuVarianceRatio);
    }

    const boundaryInput = new Float32Array(count * 3);
    for (let index = 0; index < count; index += 1) {
      const value = index < 18 ? 1 : 20;
      boundaryInput.set([value, value, value], index * 3);
    }
    writeFloat32(input, rgba(boundaryInput));
    const blocked = spatial.encode(patches, blockers, filterOptions);
    const wallReadback = makeBuffer('spatial wall/no-wall readback', bytesPerFrame * 2, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const wallCopy = device.createCommandEncoder({ label: 'compare filter blocker boundary behavior' });
    wallCopy.copyBufferToBuffer(blocked, 0, wallReadback, 0, bytesPerFrame);
    device.queue.submit([wallCopy.finish()]);
    const withoutBlocker = spatial.encode(patches, [], filterOptions);
    const noWallCopy = device.createCommandEncoder({ label: 'compare no-wall filter result' });
    noWallCopy.copyBufferToBuffer(withoutBlocker, 0, wallReadback, bytesPerFrame, bytesPerFrame);
    device.queue.submit([noWallCopy.finish()]);
    const boundaryReadback = await readMapped(wallReadback);
    const withWallRgb = extractRgb(boundaryReadback.subarray(0, count * 4), count);
    const noWallRgb = extractRgb(boundaryReadback.subarray(count * 4), count);
    const wallCpu = filterTerraPatchGiSpatialCpu(patches, boundaryInput, filterOptions, blockers);
    const noWallCpu = filterTerraPatchGiSpatialCpu(patches, boundaryInput, filterOptions, []);
    const wallError = relativeRms(withWallRgb, wallCpu);
    const noWallError = relativeRms(noWallRgb, noWallCpu);
    if (wallError > 2e-5 || noWallError > 2e-5) {
      throw new Error('GPU/CPU blocker boundary comparison failed: wall=' + wallError + ', no-wall=' + noWallError);
    }
    if (!(noWallRgb[2 * 3]! > withWallRgb[2 * 3]! + 1)) {
      throw new Error('fixture failed to demonstrate cross-boundary radiance without its blocker');
    }

    const tinyBarrierPatches: TerraDiffusePatch[] = [
      { center: [-2e-5, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0] },
      { center: [2e-5, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0] },
    ];
    const tinyBarrier: TerraGiTriangle[] = [
      { a: [0, -1, -1], b: [0, 1, -1], c: [0, 1, 1] },
      { a: [0, -1, -1], b: [0, 1, 1], c: [0, -1, 1] },
    ];
    const tinyValues = new Float32Array([1, 1, 1, 100, 100, 100]);
    writeFloat32(input, rgba(tinyValues));
    const tinyBlocked = spatial.encode(tinyBarrierPatches, tinyBarrier, { radius: 1e-3, minNormalDot: 0.9 });
    const tinyUnblocked = spatial.encode(tinyBarrierPatches, [], { radius: 1e-3, minNormalDot: 0.9 });
    const tinyReadback = makeBuffer(
      'micro-distance barrier regression readback',
      2 * 16 * 2,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const tinyCopy = device.createCommandEncoder({ label: 'read micro-distance barrier regression' });
    tinyCopy.copyBufferToBuffer(tinyBlocked, 0, tinyReadback, 0, 2 * 16);
    tinyCopy.copyBufferToBuffer(tinyUnblocked, 0, tinyReadback, 2 * 16, 2 * 16);
    device.queue.submit([tinyCopy.finish()]);
    const tinyOutput = await readMapped(tinyReadback);
    const tinyWallCpu = filterTerraPatchGiSpatialCpu(
      tinyBarrierPatches, tinyValues, { radius: 1e-3, minNormalDot: 0.9 }, tinyBarrier,
    );
    const tinyNoWallCpu = filterTerraPatchGiSpatialCpu(
      tinyBarrierPatches, tinyValues, { radius: 1e-3, minNormalDot: 0.9 },
    );
    const tinyWallGpu = extractRgb(tinyOutput.subarray(0, 2 * 4), 2);
    const tinyNoWallGpu = extractRgb(tinyOutput.subarray(2 * 4, 4 * 4), 2);
    const tinyWallError = relativeRms(tinyWallGpu, tinyWallCpu);
    const tinyNoWallError = relativeRms(tinyNoWallGpu, tinyNoWallCpu);
    if (tinyWallError > 2e-5 || tinyNoWallError > 2e-5) {
      throw new Error('micro-distance GPU/CPU blocker mismatch: wall=' + tinyWallError + ', no-wall=' + tinyNoWallError);
    }
    if (tinyWallGpu[0] !== 1 || !(tinyNoWallGpu[0]! > 40)) {
      throw new Error('micro-distance wall should block while no-wall result visibly mixes');
    }

    const emitterPatches: TerraDiffusePatch[] = [
      { center: [0, 0, 0], area: 1, normal: [0, 1, 0], albedo: [0.8, 0.8, 0.8], radiance: [0, 0, 0] },
      { center: [0, 1, 0], area: 1, normal: [0, -1, 0], albedo: [1, 1, 1], radiance: [4, 2, 1] },
      { center: [0.4, 0, 0], area: 1, normal: [0, 1, 0], albedo: [0.7, 0.6, 0.5], radiance: [0, 0, 0] },
    ];
    sampled = await createTerraPatchDiffuseGiSampledGpuPass(device, emitterPatches.length, 0);
    sampled.encode(emitterPatches, [], { samplesPerReceiver: 2, seed: 123 });
    sampledSpatial = await createTerraPatchGiSpatialGpuPass(
      device, emitterPatches.length, 0, sampled.outputBuffer,
    );
    const sampledReadback = makeBuffer(
      'sampled GI spatial composition readback',
      emitterPatches.length * 16 * 2,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    );
    const filteredSampled = sampledSpatial.encode(
      emitterPatches, [], { radius: 1.5, minNormalDot: 0.8 },
    );
    const sampleCopy = device.createCommandEncoder({ label: 'read sampled and denoised sampled GI outputs' });
    sampleCopy.copyBufferToBuffer(sampled.outputBuffer, 0, sampledReadback, 0, emitterPatches.length * 16);
    sampleCopy.copyBufferToBuffer(filteredSampled, 0, sampledReadback, emitterPatches.length * 16, emitterPatches.length * 16);
    device.queue.submit([sampleCopy.finish()]);
    const sampleValues = await readMapped(sampledReadback);
    const rawCpuRgb = extractRgb(sampleValues.subarray(0, emitterPatches.length * 4), emitterPatches.length);
    const expectedFiltered = filterTerraPatchGiSpatialCpu(
      emitterPatches, rawCpuRgb, { radius: 1.5, minNormalDot: 0.8 },
    );
    const actualFiltered = extractRgb(
      sampleValues.subarray(emitterPatches.length * 4), emitterPatches.length,
    );
    const sampledCompositionError = relativeRms(actualFiltered, expectedFiltered);
    if (sampledCompositionError > 2e-5) {
      throw new Error('sampled GI → spatial GPU composition mismatch: relative RMS=' + sampledCompositionError);
    }
    if (uncaptured.length) throw new Error('uncaptured WebGPU errors: ' + uncaptured.join('; '));
    return [
      'PASS: blocker-aware spatial patch filter GPU fixture.',
      'Seeded smooth-region trials: ' + seedCount + '; CPU filtered/raw squared-error ratio=' + cpuVarianceRatio.toFixed(4) +
        '; GPU filtered/raw ratio=' + gpuVarianceRatio.toFixed(4),
      'GPU/CPU max relative RMS=' + maxGpuCpuError.toExponential(2) +
        '; wall boundary GPU/CPU=' + wallError.toExponential(2) +
        '; no-wall GPU/CPU=' + noWallError.toExponential(2),
      'Sampled GI output → spatial GPU pass → CPU spatial oracle relative RMS=' + sampledCompositionError.toExponential(2),
      'Zero channels remain zero; missing records are represented by alpha=0 and remain zero. No viewer integration, quality claim or performance claim.',
    ].join('\n');
  } finally {
    device.removeEventListener('uncapturederror', onError);
    sampledSpatial?.dispose();
    sampled?.dispose();
    spatial?.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* device loss cleanup */ } }
    try { device.destroy(); } catch { /* cleanup */ }
  }
}

const status = document.querySelector<HTMLElement>('#status');
if (!status) throw new Error('Missing #status');
void runTerraPatchGiSpatialGpuFixture().then((message) => {
  status.textContent = message;
  status.dataset.state = 'pass';
}).catch((error: unknown) => {
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
  status.dataset.state = 'fail';
});
