import { edgeAaCpu, type EdgeAaColorSpace, type EdgeAaOptions } from '../../../src/terra/postprocess/edge-aa.ts';
import { createEdgeAaTexturePass } from '../../../src/terra/postprocess/edge-aa-texture.ts';

interface Fixture {
  readonly name: string;
  readonly width: number;
  readonly height: number;
  readonly colorSpace: EdgeAaColorSpace;
  readonly options?: EdgeAaOptions;
  readonly pixel: (x: number, y: number) => readonly [number, number, number, number];
}
function fixtures(): Fixture[] {
  return [
    {
      name: '17x9 sRGB diagonal with border and alpha cutout',
      width: 17, height: 9, colorSpace: 'srgb',
      pixel: (x, y) => {
        if (x === 8 && y === 4) return [0.95, 0.15, 0.08, 0.4];
        if (x === 16 || y === 8) return [1, 0.48, 0.04, 1];
        return x > y * 1.6 ? [0.96, 0.96, 0.96, 1] : [0.025, 0.03, 0.04, 1];
      },
    },
    {
      name: '7x5 linear flat field',
      width: 7, height: 5, colorSpace: 'linear',
      pixel: () => [0.24, 0.41, 0.67, 1],
    },
    {
      name: '5x3 linear step, strength zero',
      width: 5, height: 3, colorSpace: 'linear', options: { strength: 0 },
      pixel: (x) => x < 2 ? [0.02, 0.02, 0.02, 1] : [0.9, 0.8, 0.7, 1],
    },
  ];
}
function toBytes(fixture: Fixture): Uint8Array {
  const bytes = new Uint8Array(fixture.width * fixture.height * 4);
  for (let y = 0; y < fixture.height; y += 1) for (let x = 0; x < fixture.width; x += 1) {
    const pixel = fixture.pixel(x, y);
    const offset = (y * fixture.width + x) * 4;
    for (let c = 0; c < 4; c += 1) bytes[offset + c] = Math.round(Math.min(1, Math.max(0, pixel[c]!)) * 255);
  }
  return bytes;
}
function floatImage(fixture: Fixture, bytes: Uint8Array): Float32Array {
  const result = new Float32Array(bytes.length);
  for (let i = 0; i < bytes.length; i += 1) result[i] = bytes[i]! / 255;
  return result;
}
function uploadRows(width: number, height: number, bytes: Uint8Array): { data: Uint8Array; bytesPerRow: number } {
  const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
  const data = new Uint8Array(bytesPerRow * height);
  for (let y = 0; y < height; y += 1) data.set(bytes.subarray(y * width * 4, (y + 1) * width * 4), y * bytesPerRow);
  return { data, bytesPerRow };
}
function makeReadback(expected: Float32Array, width: number, height: number): { data: Uint8Array; bytesPerRow: number } {
  const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
  return { data: new Uint8Array(bytesPerRow * height), bytesPerRow };
}
function present(canvas: HTMLCanvasElement, bytes: Uint8Array, width: number, height: number): void {
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas is unavailable');
  const image = context.createImageData(width, height);
  image.data.set(bytes);
  context.putImageData(image, 0, 0);
}
export async function runEdgeAaTextureBrowserFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) => diagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  const results: string[] = [];
  try {
    for (const [index, fixture] of fixtures().entries()) {
      const sourceBytes = toBytes(fixture);
      const sourcePixels = floatImage(fixture, sourceBytes);
      const sourceTexture = device.createTexture({
        label: fixture.name + ' LDR source',
        size: { width: fixture.width, height: fixture.height, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const outputTexture = device.createTexture({
        label: fixture.name + ' render target',
        size: { width: fixture.width, height: fixture.height, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const paddedInput = uploadRows(fixture.width, fixture.height, sourceBytes);
      device.queue.writeTexture(
        { texture: sourceTexture },
        new Uint8Array(paddedInput.data.buffer as ArrayBuffer, paddedInput.data.byteOffset, paddedInput.data.byteLength),
        { offset: 0, bytesPerRow: paddedInput.bytesPerRow, rowsPerImage: fixture.height },
        { width: fixture.width, height: fixture.height, depthOrArrayLayers: 1 },
      );
      const pass = await createEdgeAaTexturePass(device, sourceTexture.createView(), {
        width: fixture.width, height: fixture.height, colorSpace: fixture.colorSpace,
        outputFormat: 'rgba8unorm', options: fixture.options,
      });
      const readback = makeReadback(sourcePixels, fixture.width, fixture.height);
      const readbackBuffer = device.createBuffer({
        label: fixture.name + ' fixture readback',
        size: readback.data.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const encoder = device.createCommandEncoder({ label: fixture.name + ' edge AA fixture' });
      pass.encode(encoder, outputTexture.createView());
      encoder.copyTextureToBuffer(
        { texture: outputTexture },
        { buffer: readbackBuffer, offset: 0, bytesPerRow: readback.bytesPerRow, rowsPerImage: fixture.height },
        { width: fixture.width, height: fixture.height, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await readbackBuffer.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(readbackBuffer.getMappedRange().slice(0));
      const cpu = edgeAaCpu({
        width: fixture.width, height: fixture.height, pixels: sourcePixels, colorSpace: fixture.colorSpace,
      }, fixture.options);
      let maxError = 0;
      for (let y = 0; y < fixture.height; y += 1) for (let x = 0; x < fixture.width; x += 1) {
        const indexInImage = (y * fixture.width + x) * 4;
        const outputIndex = y * readback.bytesPerRow + x * 4;
        for (let c = 0; c < 4; c += 1) {
          const expected = Math.round(cpu[indexInImage + c]! * 255);
          const actual = mapped[outputIndex + c]!;
          const delta = Math.abs(actual - expected);
          maxError = Math.max(maxError, delta);
          if (delta > 1) throw new Error(`${fixture.name}: byte mismatch at pixel ${x},${y} channel ${c}: GPU=${actual}, CPU=${expected}, delta=${delta}`);
        }
      }
      if (diagnostics.length) throw new Error('GPU diagnostic: ' + diagnostics.join('; '));
      const packedOutput = new Uint8Array(fixture.width * fixture.height * 4);
      for (let y = 0; y < fixture.height; y += 1) packedOutput.set(mapped.subarray(y * readback.bytesPerRow, y * readback.bytesPerRow + fixture.width * 4), y * fixture.width * 4);
      if (index === 0) {
        present(document.querySelector('#edge-aa-texture-source') as HTMLCanvasElement, sourceBytes, fixture.width, fixture.height);
        present(document.querySelector('#edge-aa-texture-output') as HTMLCanvasElement, packedOutput, fixture.width, fixture.height);
      }
      results.push(`PASS ${fixture.name}: max error ${maxError} byte(s)`);
      readbackBuffer.unmap();
      readbackBuffer.destroy();
      pass.dispose();
      outputTexture.destroy();
      sourceTexture.destroy();
    }
    return results.join('\\n') + '\\nPASS texture-backed rendering does not read pixels on CPU outside this fixture. It only establishes CPU/GPU parity for these small LDR cases.';
  } finally {
    device.destroy();
  }
}
