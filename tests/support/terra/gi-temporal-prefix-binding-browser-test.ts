import { accumulateTerraTemporalRadiance, type TerraTemporalRadianceFrame } from '../../../src/terra/gi/temporal/gi-temporal-accumulation.ts';
import { createTerraTemporalGpuPass, type TerraTemporalGpuBuffers } from '../../../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';

const READBACK_BYTES = 4 * 16;
const REQUIRED_PREFIX_BYTES = 4 * 16;
const BACKING_SIZE_EXTRA_BYTES = 256;
const TOLERANCE = 3e-5;

function zeroFrame(): TerraTemporalRadianceFrame {
  return {
    width: 2,
    height: 2,
    radiance: new Float32Array(READBACK_BYTES / 4),
    depth: new Float32Array(4),
    normals: new Float32Array(12),
  };
}
async function readOutput(device: GPUDevice, output: GPUBuffer): Promise<Float32Array> {
  const readback = device.createBuffer({
    label: 'prefix binding fixture readback',
    size: READBACK_BYTES,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'prefix binding output readback' });
    encoder.copyBufferToBuffer(output, 0, readback, 0, READBACK_BYTES);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    return new Float32Array(readback.getMappedRange().slice(0));
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
  }
}
function showSkip(status: HTMLElement, details: HTMLElement, message: string): void {
  status.textContent = 'SKIP: ' + message;
  details.textContent = 'Capability limitation; no implementation result was measured.';
}

async function main(): Promise<void> {
  const status = document.querySelector<HTMLElement>('#prefix-status');
  const details = document.querySelector<HTMLElement>('#prefix-details');
  if (!status || !details) throw new Error('Temporal prefix fixture UI is missing.');

  let device: GPUDevice | undefined;
  let pass: Awaited<ReturnType<typeof createTerraTemporalGpuPass>> | undefined;
  let sharedInput: GPUBuffer | undefined;
  try {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter is available.');
    device = await adapter.requestDevice();

    const bindingLimit = device.limits.maxStorageBufferBindingSize;
    const backingBytes = Math.ceil((bindingLimit + BACKING_SIZE_EXTRA_BYTES) / 4) * 4;
    if (backingBytes <= bindingLimit) {
      showSkip(status, details, 'could not form an aligned backing range larger than maxStorageBufferBindingSize.');
      return;
    }
    if (backingBytes > device.limits.maxBufferSize) {
      showSkip(
        status,
        details,
        'maxBufferSize (' + device.limits.maxBufferSize +
          ' bytes) is below maxStorageBufferBindingSize plus the oversized-buffer margin (' +
          backingBytes + ' bytes).',
      );
      return;
    }

    let validationError: GPUError | null = null;
    let outOfMemoryError: GPUError | null = null;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    sharedInput = device.createBuffer({
      label: 'oversized shared temporal STORAGE input',
      size: backingBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const validationResult = device.popErrorScope();
    const memoryResult = device.popErrorScope();
    [validationError, outOfMemoryError] = await Promise.all([validationResult, memoryResult]);
    if (validationError || outOfMemoryError) {
      try { sharedInput.destroy(); } catch { /* discard failed fixture allocation */ }
      sharedInput = undefined;
      showSkip(
        status,
        details,
        'device could not allocate the oversized shared STORAGE buffer' +
          (outOfMemoryError ? ': ' + outOfMemoryError.message : '') +
          (validationError ? ': ' + validationError.message : ''),
      );
      return;
    }

    // The whole shared allocation is larger than the binding limit. Its first
    // 64 bytes cover every required input prefix for this 2x2 fixture.
    device.queue.writeBuffer(sharedInput, 0, new Uint8Array(REQUIRED_PREFIX_BYTES));
    const buffers: TerraTemporalGpuBuffers = {
      currentRadiance: sharedInput,
      currentDepth: sharedInput,
      currentNormals: sharedInput,
      historyRadiance: sharedInput,
      historyDepth: sharedInput,
      historyNormals: sharedInput,
      historyUv: sharedInput,
    };

    const current = zeroFrame();
    const history = zeroFrame();
    const uv = new Float32Array(8);
    const options = {
      historyWeight: 0.6,
      depthThreshold: 0,
      normalDotThreshold: 0.8,
      neighborhoodClampExpansion: 0,
    };
    pass = await createTerraTemporalGpuPass(device, {
      width: 2,
      height: 2,
      historyWidth: 2,
      historyHeight: 2,
      buffers,
      options,
      historyValid: true,
    });

    const encoder = device.createCommandEncoder({ label: 'temporal oversized-buffer prefix parity' });
    pass.encode(encoder);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    const actual = await readOutput(device, pass.outputBuffer);
    const expected = accumulateTerraTemporalRadiance({
      current,
      history,
      historyUv: uv,
    }, options).radiance;
    let maxError = 0;
    for (let index = 0; index < expected.length; index += 1) {
      const error = Math.abs(actual[index]! - expected[index]!);
      maxError = Math.max(maxError, error);
      if (!Number.isFinite(actual[index]!) || error > TOLERANCE * Math.max(1, Math.abs(expected[index]!))) {
        throw new Error(
          'Output mismatch at component ' + index +
            ': GPU=' + actual[index] +
            ', CPU=' + expected[index] +
            ', absError=' + error,
        );
      }
    }

    status.textContent = 'PASS: one oversized STORAGE allocation bound through required prefixes; output matches CPU reference.';
    details.textContent =
      'Device maxStorageBufferBindingSize: ' + bindingLimit + ' bytes\n' +
      'Shared caller backing buffer size: ' + backingBytes + ' bytes\n' +
      'Required prefix sizes: current radiance/normals 64 B; history radiance/normals 64 B; ' +
        'current/history depth 16 B; history UV 32 B\n' +
      'GPU/CPU max absolute error: ' + maxError.toExponential(3) + '\n' +
      'The shared zero prefix is semantically valid for this test; zero normals reject history and output remains current radiance.\n' +
      'Readback is fixture-only; this is not a production temporal-history integration test.';
  } catch (error) {
    status.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
    console.error(error);
  } finally {
    try { pass?.dispose(); } catch (error) { console.error(error); }
    try { sharedInput?.destroy(); } catch (error) { console.error(error); }
    try { device?.destroy(); } catch { /* cleanup after device loss */ }
  }
}
void main();
