import {
  accumulateTerraTemporalRadiance,
  type TerraTemporalRadianceFrame,
} from '../src/terra/gi/temporal/gi-temporal-accumulation.ts';
import {
  createTerraTemporalHistoryGpu,
  type TerraTemporalHistoryCurrentBuffers,
} from '../src/terra/gi/temporal/gi-temporal-history-gpu.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const OPTIONS = Object.freeze({
  historyWeight: 0.82,
  depthThreshold: 0.03,
  normalDotThreshold: 0.9,
  neighborhoodClampExpansion: 1,
});
const WIDTH = 7;
const HEIGHT = 5;
const FRAME_COUNT = 9;
const TOLERANCE = 4e-5;

function createInputs(device: GPUDevice, width: number, height: number): TerraTemporalHistoryCurrentBuffers {
  const pixels = width * height;
  return {
    currentRadiance: device.createBuffer({
      label: 'history fixture current RGBA',
      size: pixels * 16,
      usage: STORAGE | COPY_DST,
    }),
    currentDepth: device.createBuffer({
      label: 'history fixture current depth',
      size: pixels * 4,
      usage: STORAGE | COPY_SRC | COPY_DST,
    }),
    currentNormals: device.createBuffer({
      label: 'history fixture current padded normals',
      size: pixels * 16,
      usage: STORAGE | COPY_SRC | COPY_DST,
    }),
    historyUv: device.createBuffer({
      label: 'history fixture caller motion UV',
      size: pixels * 8,
      usage: STORAGE | COPY_DST,
    }),
  };
}

function makeIdentityUv(width: number, height: number): Float32Array {
  const uv = new Float32Array(width * height * 2);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pixel = y * width + x;
      uv[pixel * 2] = (x + 0.5) / width;
      uv[pixel * 2 + 1] = (y + 0.5) / height;
    }
  }
  return uv;
}

function makeFrame(frameIndex: number, width: number, height: number): TerraTemporalRadianceFrame {
  const pixels = width * height;
  const radiance = new Float32Array(pixels * 4);
  const depth = new Float32Array(pixels);
  const normals = new Float32Array(pixels * 3);
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    const value = 3 + (((frameIndex * 23 + pixel * 17) % 19) - 9) * 0.035;
    radiance[pixel * 4] = value;
    radiance[pixel * 4 + 1] = value * 0.8;
    radiance[pixel * 4 + 2] = value * 0.55;
    radiance[pixel * 4 + 3] = 1;
    depth[pixel] = frameIndex === 6 && pixel === 0 ? 0.82 : 0.5;
    normals[pixel * 3 + 2] = 1;
  }
  return { width, height, radiance, depth, normals };
}

function writeFloats(device: GPUDevice, target: GPUBuffer, values: Float32Array): void {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  device.queue.writeBuffer(target, 0, bytes);
}

function uploadFrame(device: GPUDevice, inputs: TerraTemporalHistoryCurrentBuffers, frame: TerraTemporalRadianceFrame): void {
  const paddedNormals = new Float32Array(frame.width * frame.height * 4);
  for (let pixel = 0; pixel < frame.width * frame.height; pixel += 1) {
    paddedNormals.set([
      frame.normals[pixel * 3]!,
      frame.normals[pixel * 3 + 1]!,
      frame.normals[pixel * 3 + 2]!,
      0,
    ], pixel * 4);
  }
  writeFloats(device, inputs.currentRadiance, frame.radiance);
  writeFloats(device, inputs.currentDepth, frame.depth);
  writeFloats(device, inputs.currentNormals, paddedNormals);
}

async function readFinalOutput(device: GPUDevice, source: GPUBuffer, byteLength: number): Promise<Float32Array> {
  const readback = device.createBuffer({
    label: 'single final test-only temporal history readback',
    size: byteLength,
    usage: COPY_DST | MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'single final history fixture readback' });
    encoder.copyBufferToBuffer(source, 0, readback, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Float32Array(readback.getMappedRange().slice(0));
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}

function compare(actual: Float32Array, expected: Float32Array): number {
  if (actual.length !== expected.length) throw new Error('final output length mismatch');
  let maximum = 0;
  for (let index = 0; index < actual.length; index += 1) {
    const delta = Math.abs(actual[index]! - expected[index]!);
    maximum = Math.max(maximum, delta);
    if (!Number.isFinite(actual[index]!) || delta > TOLERANCE * Math.max(1, Math.abs(expected[index]!))) {
      throw new Error('final GPU/CPU mismatch at component ' + index + ': GPU=' + actual[index] +
        ', CPU=' + expected[index] + ', delta=' + delta);
    }
  }
  return maximum;
}

export async function runTerraTemporalHistoryBrowserFixture(
  reportProgress: (phase: string) => void = () => {},
): Promise<string> {
  reportProgress('Requesting a WebGPU adapter…');
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter is available');
  reportProgress('Requesting a WebGPU device…');
  const device = await adapter.requestDevice();
  const ownedInputs: GPUBuffer[] = [];
  const initialInputs = createInputs(device, WIDTH, HEIGHT);
  ownedInputs.push(...Object.values(initialInputs));
  writeFloats(device, initialInputs.historyUv, makeIdentityUv(WIDTH, HEIGHT));
  let helper: Awaited<ReturnType<typeof createTerraTemporalHistoryGpu>> | undefined;
  let lastOutput: GPUBuffer | undefined;
  let history: TerraTemporalRadianceFrame | undefined;
  let cpuFinal: TerraTemporalRadianceFrame | undefined;
  try {
    reportProgress('Creating ping-pong history resources and passes…');
    helper = await createTerraTemporalHistoryGpu(device, {
      width: WIDTH,
      height: HEIGHT,
      buffers: initialInputs,
      options: OPTIONS,
    });
    for (let frameIndex = 0; frameIndex < FRAME_COUNT; frameIndex += 1) {
      const current = makeFrame(frameIndex, WIDTH, HEIGHT);
      if (frameIndex === 4) {
        helper.reset();
        history = undefined;
      }
      uploadFrame(device, initialInputs, current);
      lastOutput = helper.submitFrame();
      reportProgress('Submitted frame ' + (frameIndex + 1) + ' of ' + FRAME_COUNT);
      const cpu = accumulateTerraTemporalRadiance({ current, history }, OPTIONS);
      history = { ...current, radiance: cpu.radiance };
      cpuFinal = history;
    }

    reportProgress('Mapping one final setup readback…');
    const gpuFinal = await readFinalOutput(device, lastOutput!, WIDTH * HEIGHT * 16);
    const expected = cpuFinal!.radiance;
    const maximumError = compare(gpuFinal, expected);

    const resizedInputs = createInputs(device, 4, 3);
    ownedInputs.push(...Object.values(resizedInputs));
    writeFloats(device, resizedInputs.historyUv, makeIdentityUv(4, 3));
    reportProgress('Recreating history resources for resize…');
    await helper.resize({ width: 4, height: 3, buffers: resizedInputs, options: OPTIONS });
    if (helper.width !== 4 || helper.height !== 3 || helper.historyValid) {
      throw new Error('resize must replace extent and reset GPU history validity');
    }
    return 'PASS: ' + FRAME_COUNT + ' queue-ordered frames, reset at frame 4, one final setup readback; ' +
      'final CPU/GPU max delta=' + maximumError.toExponential(3) +
      '; resize recreated buffers and reset history. No per-frame history upload/readback.';
  } finally {
    try {
      await helper?.dispose();
    } finally {
      for (const buffer of ownedInputs) { try { buffer.destroy(); } catch { /* device loss cleanup */ } }
      try { device.destroy(); } catch { /* device loss cleanup */ }
    }
  }
}
