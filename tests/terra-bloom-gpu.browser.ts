import { terraBloomCpu, type TerraBloomOptions } from '../src/terra/postprocess/bloom.ts';
import { createTerraBloomGpuResources, type TerraBloomGpuResources } from '../src/terra/postprocess/bloom-gpu.ts';

function compare(actual: Float32Array, expected: Float32Array, label: string, epsilon = 3e-4): void {
  if (actual.length !== expected.length) throw new Error(label + ' length mismatch');
  for (let i = 0; i < actual.length; i += 1) {
    if (!Number.isFinite(actual[i]!) || Math.abs(actual[i]! - expected[i]!) > epsilon) {
      throw new Error(`${label}[${i}] GPU=${actual[i]} CPU=${expected[i]}`);
    }
  }
}

async function readBuffer(device: GPUDevice, source: GPUBuffer, byteLength: number): Promise<Float32Array> {
  const staging = device.createBuffer({
    label: 'Terra bloom browser fixture readback',
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, staging, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return new Float32Array(staging.getMappedRange().slice(0));
  } finally {
    if (staging.mapState === 'mapped') staging.unmap();
    staging.destroy();
  }
}

function makeHdrFixture(width: number, height: number, pulse: number): Float32Array<ArrayBuffer> {
  const rgba = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    const index = (y * width + x) * 4;
    const bright = x === 0 && y === 0;
    rgba[index] = bright ? pulse : 0.2 + x * 0.02;
    rgba[index + 1] = bright ? pulse * 0.6 : 0.12;
    rgba[index + 2] = bright ? pulse * 0.3 : 0.08;
    rgba[index + 3] = 1;
  }
  return rgba;
}

/** Standalone browser fixture: invokes the reusable helper twice on one resource set. */
export async function runTerraBloomGpuHelperFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const width = 8, height = 8;
  const initialOptions: TerraBloomOptions = { threshold: 1, knee: 0.4, radius: 2, intensity: 0.75 };
  let input: GPUBuffer | undefined;
  let bloom: TerraBloomGpuResources | undefined;
  try {
    input = device.createBuffer({
      label: 'Terra bloom fixture linear RGBA32F source',
      size: width * height * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    bloom = await createTerraBloomGpuResources(device, {
      width, height,
      inputFormat: 'rgba32float',
      outputFormat: 'rgba32float',
      inputBuffer: input,
      options: initialOptions,
    });

    const firstSource = makeHdrFixture(width, height, 6);
    device.queue.writeBuffer(input, 0, firstSource);
    const firstEncoder = device.createCommandEncoder({ label: 'Terra bloom first reusable encode' });
    bloom.encode(firstEncoder);
    device.queue.submit([firstEncoder.finish()]);
    const firstExpected = terraBloomCpu(firstSource, width, height, initialOptions);
    compare(await readBuffer(device, bloom.glowBuffer, bloom.glowByteLength), firstExpected.glow, 'first glow');
    compare(await readBuffer(device, bloom.outputBuffer, bloom.outputByteLength), firstExpected.composite, 'first composite');

    const zeroOptions = { ...initialOptions, intensity: 0 };
    const secondSource = makeHdrFixture(width, height, 9);
    device.queue.writeBuffer(input, 0, secondSource);
    bloom.updateOptions(zeroOptions);
    const secondEncoder = device.createCommandEncoder({ label: 'Terra bloom repeated zero-intensity encode' });
    bloom.encode(secondEncoder);
    device.queue.submit([secondEncoder.finish()]);
    const secondExpected = terraBloomCpu(secondSource, width, height, zeroOptions);
    compare(await readBuffer(device, bloom.glowBuffer, bloom.glowByteLength), secondExpected.glow, 'repeated glow');
    compare(await readBuffer(device, bloom.outputBuffer, bloom.outputByteLength), secondExpected.composite, 'zero-intensity composite');
    if (secondExpected.glow[0] === 0) throw new Error('zero intensity fixture must still produce measurable glow');

    return 'PASS: reusable bloom helper matched the CPU reference for two sequential HDR encodes, including a zero-intensity composite.';
  } finally {
    bloom?.dispose();
    input?.destroy();
    device.destroy();
  }
}
