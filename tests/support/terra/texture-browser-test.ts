/**
 * Browser-only WebGPU readback check for Terra's ImageBitmap texture upload.
 *
 * The source is a 2x2 sRGB canvas filled with exact byte colors. createImageBitmap
 * keeps the canvas color space; copyExternalImageToTexture targets sRGB. Sampling
 * rgba8unorm-srgb therefore decodes RGB to linear before the rgba8unorm readback,
 * while sampling rgba8unorm returns the uploaded channel bytes unchanged.
 */
const output = document.querySelector<HTMLPreElement>('#results');
if (!output) throw new Error('Missing #results element');

function report(message: string): void {
  output!.textContent += `${message}\n`;
}

function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}

function srgbByteToLinearByte(channel: number): number {
  const encoded = channel / 255;
  const linear = encoded <= 0.04045
    ? encoded / 12.92
    : ((encoded + 0.055) / 1.055) ** 2.4;
  return Math.round(linear * 255);
}

function expectedSamples(source: Uint8ClampedArray, srgbTexture: boolean): number[] {
  const expected = Array.from(source);
  if (srgbTexture) {
    for (let pixel = 0; pixel < expected.length / 4; pixel += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        const index = pixel * 4 + channel;
        expected[index] = srgbByteToLinearByte(expected[index]);
      }
    }
  }
  return expected;
}

function shaderSource(): string {
  return `
    @group(0) @binding(0) var sourceTexture: texture_2d<f32>;

    @vertex
    fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
      var positions = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f(3.0, -1.0),
        vec2f(-1.0, 3.0)
      );
      return vec4f(positions[index], 0.0, 1.0);
    }

    @fragment
    fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
      return textureLoad(sourceTexture, vec2i(position.xy), 0);
    }
  `;
}

async function readTexture(device: GPUDevice, source: GPUTexture): Promise<Uint8Array> {
  const shader = device.createShaderModule({ code: shaderSource() });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vertexMain' },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const target = device.createTexture({
    size: { width: 2, height: 2, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: 256 * 2,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  try {
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: source.createView() }],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: target.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: target },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 2 },
      { width: 2, height: 2, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readback.getMappedRange());
    return new Uint8Array([
      ...mapped.slice(0, 8),
      ...mapped.slice(256, 264),
    ]);
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
    target.destroy();
  }
}

function assertPixels(actual: Uint8Array | Uint8ClampedArray, expected: ArrayLike<number>, label: string): void {
  assert(actual.length === expected.length, `${label}: expected ${expected.length} bytes, got ${actual.length}`);
  const mismatches: string[] = [];
  for (let index = 0; index < expected.length; index += 1) {
    if (Math.abs(actual[index] - expected[index]) > 1) {
      mismatches.push(`byte ${index}: expected ${expected[index]}, got ${actual[index]}`);
    }
  }
  assert(mismatches.length === 0, `${label}: ${mismatches.slice(0, 8).join('; ')}`);
}

async function run(): Promise<void> {
  if (!navigator.gpu) {
    report('SKIP: navigator.gpu is unavailable in this browser.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    report('SKIP: no WebGPU adapter is available.');
    return;
  }
  const device = await adapter.requestDevice();
  let srgbUpload: ReturnType<typeof import('../../../src/terra/materials/texture.ts').uploadImageBitmap> | undefined;
  let linearUpload: ReturnType<typeof import('../../../src/terra/materials/texture.ts').uploadImageBitmap> | undefined;
  let image: ImageBitmap | undefined;

  try {
    const canvas = document.createElement('canvas');
    canvas.width = 2;
    canvas.height = 2;
    const context = canvas.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true });
    if (!context) throw new Error('Could not create an sRGB 2D canvas context');

    const pixels = new Uint8ClampedArray([
      255, 0, 0, 255,     0, 255, 0, 255,
      0, 0, 255, 255,     128, 128, 128, 255,
    ]);
    const imageData = new ImageData(pixels, 2, 2, { colorSpace: 'srgb' });
    context.putImageData(imageData, 0, 0);
    const canvasBytes = context.getImageData(0, 0, 2, 2, { colorSpace: 'srgb' }).data;
    assertPixels(canvasBytes, pixels, 'sRGB canvas source');
    image = await createImageBitmap(canvas);

    let mipmapRejected = false;
    try {
      (await import('../../../src/terra/materials/texture.ts')).uploadImageBitmap(device, image, {
        sampler: { minFilter: 9987 },
      });
    } catch (error) {
      mipmapRejected = error instanceof RangeError &&
        /requires mipmaps/.test(error.message);
    }
    assert(mipmapRejected, 'glTF minFilter 9987 must reject mipmap sampling explicitly');
    report('PASS: mipmap minification is rejected with an explicit message.');

    const { uploadImageBitmap } = await import('../../../src/terra/materials/texture.ts');
    srgbUpload = uploadImageBitmap(device, image, {
      colorSpace: 'srgb',
      sampler: { magFilter: 9728, minFilter: 9729, wrapS: 33071, wrapT: 33071 },
    });
    linearUpload = uploadImageBitmap(device, image, {
      colorSpace: 'linear',
      sampler: { magFilter: 9728, minFilter: 9729, wrapS: 33071, wrapT: 33071 },
    });

    const srgbReadback = await readTexture(device, srgbUpload.texture);
    const linearReadback = await readTexture(device, linearUpload.texture);
    assertPixels(srgbReadback, expectedSamples(canvasBytes, true), 'rgba8unorm-srgb sampled values');
    assertPixels(linearReadback, expectedSamples(canvasBytes, false), 'rgba8unorm sampled values');

    report(`PASS: sRGB format sampled as linear light: [${Array.from(srgbReadback).join(', ')}]`);
    report(`PASS: linear format preserved source channel bytes: [${Array.from(linearReadback).join(', ')}]`);
    report('PASS: 2x2 positions match red/green on top and blue/gray on bottom (no vertical flip).');
  } finally {
    srgbUpload?.destroy();
    linearUpload?.destroy();
    image?.close();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  report(`FAIL: ${error instanceof Error ? error.stack ?? error.message : String(error)}`);
  document.documentElement.dataset.result = 'fail';
});
