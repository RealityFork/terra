import {
  accumulateTerraTemporalRadiance,
  type TerraTemporalRadianceFrame,
} from '../src/terra/gi/temporal/gi-temporal-accumulation.ts';
import {
  createTerraTemporalGpuPass,
  type TerraTemporalGpuBuffers,
} from '../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';
import {
  makeTemporalQualityInitialHistory,
  makeTemporalQualityMovingEdge,
  makeTemporalQualityNoisyFrame,
  TEMPORAL_QUALITY_FRAMES,
  TEMPORAL_QUALITY_HEIGHT,
  TEMPORAL_QUALITY_OPTIONS,
  TEMPORAL_QUALITY_WIDTH,
} from './terra-gi-temporal-quality-fixtures.ts';

const STORAGE = 0x80;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const FLOAT_TOLERANCE = 3e-5;

function createBuffer(device: GPUDevice, label: string, size: number, usage: number): GPUBuffer {
  return device.createBuffer({ label, size, usage });
}
function createInputs(device: GPUDevice): TerraTemporalGpuBuffers {
  const pixels = TEMPORAL_QUALITY_WIDTH * TEMPORAL_QUALITY_HEIGHT;
  return {
    currentRadiance: createBuffer(device, 'quality current RGBA', pixels * 16, STORAGE | COPY_DST),
    currentDepth: createBuffer(device, 'quality current depth', pixels * 4, STORAGE | COPY_DST),
    currentNormals: createBuffer(device, 'quality current padded normal', pixels * 16, STORAGE | COPY_DST),
    historyRadiance: createBuffer(device, 'quality history RGBA', pixels * 16, STORAGE | COPY_DST),
    historyDepth: createBuffer(device, 'quality history depth', pixels * 4, STORAGE | COPY_DST),
    historyNormals: createBuffer(device, 'quality history padded normal', pixels * 16, STORAGE | COPY_DST),
    historyUv: createBuffer(device, 'quality history UV', pixels * 8, STORAGE | COPY_DST),
  };
}
function packedNormals(frame: TerraTemporalRadianceFrame): Float32Array {
  const pixels = frame.width * frame.height;
  const packed = new Float32Array(pixels * 4);
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    packed.set([
      frame.normals[pixel * 3]!,
      frame.normals[pixel * 3 + 1]!,
      frame.normals[pixel * 3 + 2]!,
      0,
    ], pixel * 4);
  }
  return packed;
}
function write(device: GPUDevice, target: GPUBuffer, values: Float32Array): void {
  const copy = new Uint8Array(values.byteLength);
  copy.set(new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength));
  device.queue.writeBuffer(target, 0, copy);
}
function uploadFrame(device: GPUDevice, radiance: GPUBuffer, depth: GPUBuffer, normals: GPUBuffer, frame: TerraTemporalRadianceFrame): void {
  write(device, radiance, frame.radiance);
  write(device, depth, frame.depth);
  write(device, normals, packedNormals(frame));
}
function makeIdentityUv(): Float32Array {
  const values = new Float32Array(TEMPORAL_QUALITY_WIDTH * TEMPORAL_QUALITY_HEIGHT * 2);
  for (let y = 0; y < TEMPORAL_QUALITY_HEIGHT; y += 1) {
    for (let x = 0; x < TEMPORAL_QUALITY_WIDTH; x += 1) {
      const pixel = y * TEMPORAL_QUALITY_WIDTH + x;
      values[pixel * 2] = (x + 0.5) / TEMPORAL_QUALITY_WIDTH;
      values[pixel * 2 + 1] = (y + 0.5) / TEMPORAL_QUALITY_HEIGHT;
    }
  }
  return values;
}
async function readOutput(device: GPUDevice, output: GPUBuffer, byteLength: number): Promise<Float32Array> {
  const readback = createBuffer(device, 'quality fixture setup readback only', byteLength, COPY_DST | MAP_READ);
  try {
    const encoder = device.createCommandEncoder({ label: 'temporal quality setup readback' });
    encoder.copyBufferToBuffer(output, 0, readback, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Float32Array(readback.getMappedRange().slice(0));
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}
function compare(actual: Float32Array, expected: Float32Array, label: string): number {
  if (actual.length !== expected.length) throw new Error(label + ': output length mismatch');
  let maxError = 0;
  for (let index = 0; index < actual.length; index += 1) {
    const error = Math.abs(actual[index]! - expected[index]!);
    maxError = Math.max(maxError, error);
    const tolerance = FLOAT_TOLERANCE * Math.max(1, Math.abs(expected[index]!));
    if (!Number.isFinite(actual[index]) || error > tolerance) {
      throw new Error(label + ' component ' + index + ': GPU=' + actual[index] +
        ', CPU=' + expected[index] + ', error=' + error + ', tolerance=' + tolerance);
    }
  }
  return maxError;
}
function variance(values: readonly number[]): number {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
}

export async function runTerraTemporalQualityGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const inputBuffers = createInputs(device);
  const owned = Object.values(inputBuffers);
  const pixels = TEMPORAL_QUALITY_WIDTH * TEMPORAL_QUALITY_HEIGHT;
  const identityUv = makeIdentityUv();
  let pass: Awaited<ReturnType<typeof createTerraTemporalGpuPass>> | undefined;
  try {
    write(device, inputBuffers.historyUv, identityUv);
    pass = await createTerraTemporalGpuPass(device, {
      width: TEMPORAL_QUALITY_WIDTH,
      height: TEMPORAL_QUALITY_HEIGHT,
      historyWidth: TEMPORAL_QUALITY_WIDTH,
      historyHeight: TEMPORAL_QUALITY_HEIGHT,
      buffers: inputBuffers,
      options: TEMPORAL_QUALITY_OPTIONS,
      historyValid: true,
    });
    const currentRed: number[] = [];
    const gpuRed: number[] = [];
    let history = makeTemporalQualityInitialHistory();
    let maxGpuCpuDelta = 0;
    const dispatch = async (
      current: TerraTemporalRadianceFrame,
      previous: TerraTemporalRadianceFrame,
      label: string,
    ): Promise<Float32Array> => {
      uploadFrame(device, inputBuffers.currentRadiance, inputBuffers.currentDepth, inputBuffers.currentNormals, current);
      uploadFrame(device, inputBuffers.historyRadiance, inputBuffers.historyDepth, inputBuffers.historyNormals, previous);
      pass!.update(TEMPORAL_QUALITY_OPTIONS, true);
      const encoder = device.createCommandEncoder({ label: label + ' temporal dispatch' });
      pass!.encode(encoder);
      device.queue.submit([encoder.finish()]);
      const gpu = await readOutput(device, pass!.outputBuffer, pixels * 16);
      const cpu = accumulateTerraTemporalRadiance({ current, history: previous }, TEMPORAL_QUALITY_OPTIONS).radiance;
      maxGpuCpuDelta = Math.max(maxGpuCpuDelta, compare(gpu, cpu, label));
      return gpu;
    };

    for (let frameIndex = 0; frameIndex < TEMPORAL_QUALITY_FRAMES; frameIndex += 1) {
      const current = makeTemporalQualityNoisyFrame(frameIndex);
      const gpu = await dispatch(current, history, 'noisy constant signal frame ' + frameIndex);
      for (let pixel = 0; pixel < pixels; pixel += 1) {
        currentRed.push(current.radiance[pixel * 4]!);
        gpuRed.push(gpu[pixel * 4]!);
      }
      history = {
        ...current,
        radiance: accumulateTerraTemporalRadiance({ current, history }, TEMPORAL_QUALITY_OPTIONS).radiance,
      };
    }
    const rawVariance = variance(currentRed);
    const accumulatedVariance = variance(gpuRed);
    if (!(rawVariance > 0.05) || !(accumulatedVariance < rawVariance * 0.2)) {
      throw new Error('variance reduction invariant failed: raw=' + rawVariance + ', accumulated=' + accumulatedVariance);
    }

    const edge = makeTemporalQualityMovingEdge();
    const gpuEdge = await dispatch(edge.current, edge.history, 'moving depth edge');
    const cpuEdge = accumulateTerraTemporalRadiance({
      current: edge.current,
      history: edge.history,
    }, TEMPORAL_QUALITY_OPTIONS);
    for (let y = 0; y < TEMPORAL_QUALITY_HEIGHT; y += 1) {
      for (let x = 0; x < TEMPORAL_QUALITY_WIDTH; x += 1) {
        const pixel = y * TEMPORAL_QUALITY_WIDTH + x;
        if (x === 2 || x === 3) {
          if (cpuEdge.acceptedHistory[pixel] !== 0 ||
              gpuEdge[pixel * 4] !== edge.current.radiance[pixel * 4]) {
            throw new Error('moving-edge disocclusion smeared at pixel ' + pixel);
          }
        } else if (cpuEdge.acceptedHistory[pixel] !== 1) {
          throw new Error('compatible history unexpectedly rejected at pixel ' + pixel);
        }
      }
    }
    return 'PASS: ' + TEMPORAL_QUALITY_FRAMES + ' deterministic noisy frames; raw red variance=' +
      rawVariance.toFixed(5) + ', GPU accumulated red variance=' + accumulatedVariance.toFixed(5) +
      '; max GPU/CPU delta=' + maxGpuCpuDelta.toExponential(3) +
      '; moving depth edge rejects all disoccluded pixels. CPU oracle history is uploaded each step; fixture setup readbacks only, not GPU-resident feedback or production denoiser quality.';
  } finally {
    try { pass?.dispose(); } finally {
      for (const buffer of owned) buffer.destroy();
      try { device.destroy(); } catch { /* device loss cleanup */ }
    }
  }
}
