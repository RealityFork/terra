import {
  createTerraAdaptiveExposure,
  terraAdaptiveExposureCpu,
} from '../src/terra/postprocess/adaptive-exposure.ts';

declare global {
  interface Window { runTerraAdaptiveExposureFixture(): Promise<unknown>; }
}

function halfBits(value: number): number {
  const bits = new Uint32Array(new Float32Array([value]).buffer)[0]!;
  const sign = (bits >>> 16) & 0x8000;
  let exponent = ((bits >>> 23) & 0xff) - 112;
  let mantissa = bits & 0x7fffff;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    mantissa = (mantissa | 0x800000) >>> (1 - exponent);
    return sign | ((mantissa + 0x1000) >>> 13);
  }
  if (exponent >= 31) return sign | 0x7c00;
  mantissa += 0x1000;
  if (mantissa & 0x800000) { mantissa = 0; exponent += 1; }
  if (exponent >= 31) return sign | 0x7c00;
  return sign | (exponent << 10) | (mantissa >>> 13);
}

async function readState(device: GPUDevice, state: GPUBuffer): Promise<Float32Array> {
  const readback = device.createBuffer({ size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(state, 0, readback, 0, 8);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    return values;
  } finally {
    readback.destroy();
  }
}

async function run(): Promise<unknown> {
  const status = document.querySelector<HTMLElement>('#status')!;
  const results = document.querySelector<HTMLElement>('#results')!;
  const adapter = await navigator.gpu?.requestAdapter();
  const device = await adapter?.requestDevice();
  if (!device) throw new Error('WebGPU adapter/device unavailable');

  const width = 32, height = 17;
  const source = device.createTexture({
    label: 'Adaptive exposure finite HDR fixture source',
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const config = {
    keyValue: 0.18, minExposure: 0.1, maxExposure: 8,
    brightenSpeed: 2, darkenSpeed: 1, logLuminanceFloor: 1e-4,
  };
  let exposure: Awaited<ReturnType<typeof createTerraAdaptiveExposure>> | undefined;
  const rows: unknown[] = [];
  let previous = 0;
  try {
    exposure = await createTerraAdaptiveExposure(device, width, height, source, config);
    const frames = [
      { luminance: 0.18, deltaSeconds: 0, cameraCut: true },
      { luminance: 0.09, deltaSeconds: 0.25, cameraCut: false },
      { luminance: 0.36, deltaSeconds: 0.25, cameraCut: false },
      { luminance: 0.36, deltaSeconds: 0, cameraCut: true },
    ];
    for (const [index, frame] of frames.entries()) {
      const values = new Uint16Array(width * height * 4);
      for (let pixel = 0; pixel < width * height; pixel += 1) {
        values[pixel * 4] = halfBits(frame.luminance);
        values[pixel * 4 + 1] = halfBits(frame.luminance);
        values[pixel * 4 + 2] = halfBits(frame.luminance);
        values[pixel * 4 + 3] = halfBits(1);
      }
      device.queue.writeTexture(
        { texture: source }, values,
        { bytesPerRow: width * 8, rowsPerImage: height },
        { width, height, depthOrArrayLayers: 1 },
      );
      const encoder = device.createCommandEncoder({ label: 'Adaptive exposure fixture frame ' + index });
      const token = exposure.beginFrame(encoder, frame);
      device.queue.submit([encoder.finish()]);
      token.markSubmitted();
      const actual = await readState(device, exposure.stateBuffer);
      const cpuSource = new Float32Array(width * height * 4);
      for (let pixel = 0; pixel < width * height; pixel += 1) {
        cpuSource[pixel * 4] = frame.luminance;
        cpuSource[pixel * 4 + 1] = frame.luminance;
        cpuSource[pixel * 4 + 2] = frame.luminance;
        cpuSource[pixel * 4 + 3] = 1;
      }
      const expected = terraAdaptiveExposureCpu(
        cpuSource, width, height, config, frame, previous,
      );
      const error = Math.abs(actual[1]! - expected.exposure);
      if (!Number.isFinite(actual[0]!) || !Number.isFinite(actual[1]!) || error > 0.002) {
        throw new Error('frame ' + index + ' exposure mismatch: GPU ' + actual[1] + ', CPU ' + expected.exposure + ', error ' + error);
      }
      rows.push({ frame: index, luminance: frame.luminance, gpuAverageLog: actual[0], cpuAverageLog: expected.averageLogLuminance, gpuExposure: actual[1], cpuExposure: expected.exposure, error });
      previous = actual[1]!;
    }
    status.dataset.state = 'pass';
    status.textContent = 'PASS · GPU luminance reduction and temporal exposure match CPU oracle';
    results.textContent = JSON.stringify({ plan: exposure.plan, rows }, null, 2);
    return rows;
  } finally {
    if (exposure) await exposure.disposeAfterSubmittedWork();
    source.destroy();
    device.destroy();
  }
}

window.runTerraAdaptiveExposureFixture = run;
void run().catch((error) => {
  const status = document.querySelector<HTMLElement>('#status')!;
  status.dataset.state = 'fail';
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
});
