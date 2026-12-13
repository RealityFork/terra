import { createTerraTextureBloom, terraTextureBloomCpu, type TerraTextureBloomOptions } from '../../../src/terra/postprocess/bloom-texture.ts';

const status = document.querySelector<HTMLElement>('#status')!;
const results = document.querySelector<HTMLElement>('#results')!;

const floatToHalfBits = (value: number): number => {
  const f32 = new Float32Array([value]);
  const bits = new Uint32Array(f32.buffer)[0]!;
  const sign = (bits >>> 16) & 0x8000;
  let exponent = ((bits >>> 23) & 0xff) - 127 + 15;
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
};
const halfBitsToFloat = (half: number): number => {
  const sign = half & 0x8000 ? -1 : 1;
  const exponent = (half >>> 10) & 0x1f;
  const mantissa = half & 0x3ff;
  if (exponent === 0) return sign * (mantissa === 0 ? 0 : mantissa * 2 ** -24);
  if (exponent === 31) return mantissa === 0 ? sign * Infinity : NaN;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
};

function setStatus(value: string, state: 'running' | 'pass' | 'fail'): void {
  status.textContent = value;
  status.dataset.state = state;
}
function fixturePixels(width: number, height: number, kind: 'zero' | 'impulse' | 'edge' | 'saturated'): Float32Array {
  const pixels = new Float32Array(width * height * 4);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    pixels[pixel * 4 + 3] = ((pixel % 7) + 1) / 8;
    pixels[pixel * 4] = 0.1;
    pixels[pixel * 4 + 1] = 0.2;
    pixels[pixel * 4 + 2] = 0.05;
  }
  if (kind === 'impulse') {
    const center = (Math.floor(height / 2) * width + Math.floor(width / 2)) * 4;
    pixels[center] = 12; pixels[center + 1] = 6; pixels[center + 2] = 2;
    pixels[center + 3] = 0.37;
  }
  if (kind === 'edge') {
    const corner = (height * width - 1) * 4;
    pixels[corner] = 9; pixels[corner + 1] = 4; pixels[corner + 2] = 1;
    pixels[corner + 3] = 0.61;
  }
  if (kind === 'saturated') {
    const corner = (height * width - 1) * 4;
    pixels[corner] = 65504; pixels[corner + 1] = 65504; pixels[corner + 2] = 65504;
    pixels[corner + 3] = 0.61;
  }
  return pixels;
}
function quantizeInput(pixels: Float32Array): Float32Array {
  return Float32Array.from(pixels, (value) => halfBitsToFloat(floatToHalfBits(value)));
}
async function readTexture(device: GPUDevice, texture: GPUTexture, width: number, height: number): Promise<Float32Array> {
  const bytesPerPixel = 8;
  const bytesPerRow = Math.ceil(width * bytesPerPixel / 256) * 256;
  const readback = device.createBuffer({
    label: 'bloom fixture only: texture readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'bloom fixture only: readback copy' });
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: readback, bytesPerRow, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const raw = new Uint16Array(readback.getMappedRange());
    const output = new Float32Array(width * height * 4);
    const stride = bytesPerRow / 2;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width * 4; x += 1) output[y * width * 4 + x] = halfBitsToFloat(raw[y * stride + x]!);
    }
    readback.unmap();
    return output;
  } finally {
    readback.destroy();
  }
}

async function verifyCase(
  device: GPUDevice,
  name: string,
  width: number,
  height: number,
  kind: 'zero' | 'impulse' | 'edge' | 'saturated',
  options: TerraTextureBloomOptions,
): Promise<{ name: string; maxError: number; maxRelativeError: number }> {
  const original = fixturePixels(width, height, kind);
  const cpuInput = quantizeInput(original);
  const source = device.createTexture({
    label: 'bloom fixture rgba16float source',
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
  });
  const packed = new Uint16Array(original.length);
  for (let i = 0; i < original.length; i += 1) packed[i] = floatToHalfBits(original[i]!);
  device.queue.writeTexture(
    { texture: source },
    packed,
    { bytesPerRow: width * 8, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  let bloom: Awaited<ReturnType<typeof createTerraTextureBloom>> | undefined;
  try {
    bloom = await createTerraTextureBloom(device, width, height, source, options);
    const encoder = device.createCommandEncoder({ label: 'bloom browser fixture passes' });
    bloom.encode(encoder);
    device.queue.submit([encoder.finish()]);
    const actual = await readTexture(device, bloom.outputTexture, width, height);
    const expected = terraTextureBloomCpu(cpuInput, width, height, options).composite;
    let maxError = 0;
    let maxRelativeError = 0;
    if (kind === 'saturated') {
      const hotPixel = (height * width - 1) * 4;
      for (let channel = 0; channel < 3; channel += 1) {
        if (actual[hotPixel + channel] !== 65504) {
          throw new Error(`${name}: expected hot pixel RGB ${channel} to clamp at 65504, got ${actual[hotPixel + channel]}`);
        }
      }
    }
    for (let i = 0; i < expected.length; i += 1) {
      if (!Number.isFinite(actual[i]!)) throw new Error(`${name}: GPU output ${i} is non-finite: ${actual[i]}`);
      const error = Math.abs(actual[i]! - expected[i]!);
      maxError = Math.max(maxError, error);
      const relativeError = error / Math.max(Math.abs(expected[i]!), 0.06);
      if (i % 4 === 3) {
        if (error > 0.002) throw new Error(`${name}: alpha mismatch at ${i}: GPU ${actual[i]}, CPU ${expected[i]}, abs error ${error}`);
      } else {
        maxRelativeError = Math.max(maxRelativeError, relativeError);
        const tolerance = Math.max(0.06, Math.abs(expected[i]!) * 0.002);
        if (error > tolerance) {
          throw new Error(`${name}: RGB mismatch at ${i}: GPU ${actual[i]}, CPU ${expected[i]}, abs error ${error}, relative error ${relativeError}, tolerance ${tolerance}`);
        }
      }
    }
    return { name, maxError, maxRelativeError };
  } finally {
    bloom?.dispose();
    source.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const validationErrors: GPUError[] = [];
  device.addEventListener('uncapturederror', (event) => validationErrors.push((event as GPUUncapturedErrorEvent).error));
  setStatus('Running texture-backed HDR bloom comparisons…', 'running');
  try {
    const reports = [];
    reports.push(await verifyCase(device, 'zero-intensity 4x4', 4, 4, 'zero', { threshold: 1, knee: 0.5, radius: 2, intensity: 0 }));
    reports.push(await verifyCase(device, 'bright impulse 8x8', 8, 8, 'impulse', { threshold: 1, knee: 0.5, radius: 3, intensity: 0.8 }));
    reports.push(await verifyCase(device, 'odd edge impulse 5x3', 5, 3, 'edge', { threshold: 1, knee: 0.5, radius: 2, intensity: 0.9 }));
    reports.push(await verifyCase(device, 'finite rgba16float limit 3x3', 3, 3, 'saturated', { threshold: 100, knee: 50, radius: 2, intensity: 4 }));
    reports.push(await verifyCase(device, 'wide soft knee at rgba16float limit 4x4', 4, 4, 'zero', { threshold: 0, knee: 65504, radius: 2, intensity: 0.5 }));
    reports.push(await verifyCase(device, 'max rgba16float input with max knee 3x3', 3, 3, 'saturated', { threshold: 0, knee: 65504, radius: 2, intensity: 0.5 }));
    if (validationErrors.length) throw new Error(validationErrors.map((error) => error.message).join('\n'));
    results.textContent = JSON.stringify(reports, null, 2);
    setStatus('PASS · GPU output agrees with the independent CPU reference within rgba16float tolerance.', 'pass');
  } finally {
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  setStatus('FAIL · ' + (error instanceof Error ? error.message : String(error)), 'fail');
});
