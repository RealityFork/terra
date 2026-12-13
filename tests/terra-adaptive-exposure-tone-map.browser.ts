import { terraAdaptiveExposureCpu } from '../src/terra/postprocess/adaptive-exposure.ts';
import { createTerraAdaptiveToneMap } from '../src/terra/postprocess/adaptive-exposure-tone-map.ts';
import { terraToneMapSrgbChannel } from './support/terra/tone-map-test-oracle.ts';

declare global {
  interface Window { runTerraAdaptiveExposureToneMapFixture(): Promise<unknown>; }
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

async function run(): Promise<unknown> {
  const status = document.querySelector<HTMLElement>('#status')!;
  const results = document.querySelector<HTMLElement>('#results')!;
  const adapter = await navigator.gpu?.requestAdapter();
  const device = await adapter?.requestDevice();
  if (!device) throw new Error('WebGPU adapter/device unavailable');

  const width = 32, height = 17, rowBytes = 256, stateOffset = rowBytes * height;
  const source = device.createTexture({
    label: 'Adaptive tone-map HDR source',
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const output = device.createTexture({
    label: 'Adaptive tone-map linear unorm output',
    size: [width, height],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const config = {
    keyValue: 0.18, minExposure: 0.1, maxExposure: 8,
    brightenSpeed: 2, darkenSpeed: 1, logLuminanceFloor: 1e-4,
  };
  let mapper: Awaited<ReturnType<typeof createTerraAdaptiveToneMap>> | undefined;
  const rows: unknown[] = [];
  let previousExposure = 0;
  try {
    mapper = await createTerraAdaptiveToneMap(device, width, height, source, 'rgba8unorm', config);
    const frames = [
      { luminance: 0.18, deltaSeconds: 0, cameraCut: true },
      { luminance: 0.09, deltaSeconds: 0.25, cameraCut: false },
      { luminance: 0.36, deltaSeconds: 0.25, cameraCut: false },
      { luminance: 0.36, deltaSeconds: 0, cameraCut: true },
    ];
    for (const [index, frame] of frames.entries()) {
      const pixels = new Uint16Array(width * height * 4);
      for (let pixel = 0; pixel < width * height; pixel += 1) {
        pixels[pixel * 4] = halfBits(frame.luminance);
        pixels[pixel * 4 + 1] = halfBits(frame.luminance);
        pixels[pixel * 4 + 2] = halfBits(frame.luminance);
        pixels[pixel * 4 + 3] = halfBits(1);
      }
      device.queue.writeTexture(
        { texture: source }, pixels,
        { bytesPerRow: width * 8, rowsPerImage: height },
        { width, height, depthOrArrayLayers: 1 },
      );
      const readback = device.createBuffer({
        label: 'Adaptive tone-map fixture readback',
        size: stateOffset + 8,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      let mapped = false;
      try {
        const encoder = device.createCommandEncoder({ label: 'Adaptive exposure then tone-map frame ' + index });
        const token = mapper.encodeFrame(encoder, output, frame);
        encoder.copyTextureToBuffer(
          { texture: output },
          { buffer: readback, bytesPerRow: rowBytes, rowsPerImage: height },
          { width, height, depthOrArrayLayers: 1 },
        );
        encoder.copyBufferToBuffer(token.stateBuffer, 0, readback, stateOffset, 8);
        device.queue.submit([encoder.finish()]);
        token.markSubmitted();
        await readback.mapAsync(GPUMapMode.READ);
        mapped = true;
        const mappedRange = readback.getMappedRange();
        const bytes = new Uint8Array(mappedRange);
        const center = (Math.floor(height / 2) * rowBytes) + Math.floor(width / 2) * 4;
        const view = new DataView(mappedRange);
        const gpuAverageLog = view.getFloat32(stateOffset, true);
        const gpuExposure = view.getFloat32(stateOffset + 4, true);
        const cpuInput = new Float32Array(width * height * 4);
        for (let pixel = 0; pixel < width * height; pixel += 1) {
          cpuInput[pixel * 4] = frame.luminance;
          cpuInput[pixel * 4 + 1] = frame.luminance;
          cpuInput[pixel * 4 + 2] = frame.luminance;
          cpuInput[pixel * 4 + 3] = 1;
        }
        const expected = terraAdaptiveExposureCpu(cpuInput, width, height, config, frame, previousExposure);
        const expectedByte = Math.round(terraToneMapSrgbChannel(frame.luminance * expected.exposure) * 255);
        const pixelError = Math.max(
          Math.abs(bytes[center]! - expectedByte),
          Math.abs(bytes[center + 1]! - expectedByte),
          Math.abs(bytes[center + 2]! - expectedByte),
        );
        const exposureError = Math.abs(gpuExposure - expected.exposure);
        if (!Number.isFinite(gpuAverageLog) || !Number.isFinite(gpuExposure) ||
            pixelError > 1 || exposureError > 0.002) {
          throw new Error('frame ' + index + ' mismatch: GPU exposure ' + gpuExposure +
            ', CPU ' + expected.exposure + ', center pixel error ' + pixelError);
        }
        rows.push({
          frame: index, cameraCut: !!frame.cameraCut, luminance: frame.luminance,
          gpuExposure, cpuExposure: expected.exposure, centerByte: bytes[center],
          expectedByte, pixelError, exposureError,
        });
        previousExposure = gpuExposure;
        readback.unmap();
        mapped = false;
      } finally {
        if (mapped) { try { readback.unmap(); } catch {} }
        readback.destroy();
      }
    }
    status.dataset.state = 'pass';
    status.textContent = 'PASS · same-encoder exposure compute precedes Reinhard+sRGB tone map; camera-cut reset verified';
    results.textContent = JSON.stringify(rows, null, 2);
    return rows;
  } finally {
    if (mapper) await mapper.disposeAfterSubmittedWork();
    source.destroy();
    output.destroy();
    device.destroy();
  }
}

window.runTerraAdaptiveExposureToneMapFixture = run;
void run().catch((error) => {
  const status = document.querySelector<HTMLElement>('#status')!;
  status.dataset.state = 'fail';
  status.textContent = 'FAIL · ' + (error instanceof Error ? error.message : String(error));
});
