import {
  computeTerraMotionVectorsCpu,
  createTerraMotionVectorGpuPass,
} from '../src/terra/postprocess/motion-vectors.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

const current = new Float32Array([
  0.2, 0.1, 0.5, 1,
  0.2, 0.1, 0.5, 1,
  0.2, 0.1, 1.2, 1,
]);
const previous = new Float32Array([
  0.1, 0.1, 0.5, 1,
  1.2, 0.1, 0.5, 1,
  0.1, 0.1, 0.5, 1,
]);

function assertClose(actual: number, expected: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > 2e-6) {
    throw new Error(label + ' expected ' + expected + ', got ' + actual);
  }
}

export async function runTerraMotionVectorGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  let pass: Awaited<ReturnType<typeof createTerraMotionVectorGpuPass>> | undefined;
  try {
    const currentBuffer = device.createBuffer({
      label: 'motion fixture current deformed positions',
      size: current.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const previousBuffer = device.createBuffer({
      label: 'motion fixture previous deformed positions',
      size: previous.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const readback = device.createBuffer({
      label: 'motion fixture setup-only readback',
      size: current.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(currentBuffer, previousBuffer, readback);
    device.queue.writeBuffer(currentBuffer, 0, current);
    device.queue.writeBuffer(previousBuffer, 0, previous);

    pass = await createTerraMotionVectorGpuPass(device, currentBuffer, previousBuffer, 3, 1024);
    const cpu = computeTerraMotionVectorsCpu(current, identity, previous, identity);
    pass.submitFrame(identity, identity);
    let result = await readOutput(device, pass, readback);
    compare(result, cpu.values, 'history-on');
    if (cpu.validCount !== 1 || result[2] !== 1 || result[6] !== 0 || result[10] !== 0) {
      throw new Error('invalid clips must fail open per vertex; output=' + Array.from(result).join(','));
    }

    pass.submitFrame(identity);
    result = await readOutput(device, pass, readback);
    if (Array.from(result).some((value) => value !== 0)) {
      throw new Error('missing history must return zero motion and invalid flags');
    }
    await device.queue.onSubmittedWorkDone();
    return 'PASS: GPU vectors match CPU for already-deformed current/previous positions; invalid clip and absent history produce zero motion with historyValid=0. Readback is fixture-only.';
  } finally {
    pass?.dispose();
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* best effort */ } }
    device.destroy();
  }
}

async function readOutput(
  device: GPUDevice,
  pass: Awaited<ReturnType<typeof createTerraMotionVectorGpuPass>>,
  staging: GPUBuffer,
): Promise<Float32Array> {
  const encoder = device.createCommandEncoder({ label: 'motion fixture output readback' });
  encoder.copyBufferToBuffer(pass.outputBuffer, 0, staging, 0, pass.outputBytes);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  try {
    return new Float32Array(staging.getMappedRange().slice(0));
  } finally {
    staging.unmap();
  }
}

function compare(actual: Float32Array, expected: Float32Array, label: string): void {
  if (actual.length !== expected.length) throw new Error(label + ' output length mismatch');
  for (let index = 0; index < actual.length; index += 1) {
    assertClose(actual[index]!, expected[index]!, label + ' component ' + index);
  }
}
