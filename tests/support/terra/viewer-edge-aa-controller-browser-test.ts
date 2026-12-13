import { createViewerEdgeAaController } from '../../../src/terra/viewer/effects/viewer-edge-aa-controller.ts';
import { terraToneMapShader } from '../../../src/terra/postprocess/tone-map-shader.ts';

interface CaseResult {
  readonly name: string;
  readonly maxError: number;
  readonly changedPixels: number;
}
interface Image {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
}
function hdrPixels(width: number, height: number): Float32Array {
  const pixels = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    const i = (y * width + x) * 4;
    const high = x >= Math.floor(width * 0.55);
    const stripe = (x + 2 * y) % 5 === 0;
    pixels[i] = high ? (stripe ? 5.5 : 3.25) : 0.015 + (stripe ? 0.025 : 0);
    pixels[i + 1] = high ? 0.75 + (stripe ? 0.3 : 0) : 0.08;
    pixels[i + 2] = high ? 0.04 : 1.4 + (stripe ? 0.4 : 0);
    pixels[i + 3] = 1;
  }
  return pixels;
}
function srgbEncode(value: number): number {
  const c = Math.max(0, Math.min(1, value));
  return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}
function srgbDecode(value: number): number {
  return value <= 0.04045 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4);
}
function toneMapReference(input: Float32Array, width: number, height: number): Uint8Array {
  const result = new Uint8Array(width * height * 4);
  for (let p = 0; p < width * height; p += 1) {
    for (let c = 0; c < 3; c += 1) {
      const hdr = Math.max(0, input[p * 4 + c]!);
      result[p * 4 + c] = Math.round(srgbEncode(hdr / (1 + hdr)) * 255);
    }
    result[p * 4 + 3] = 255;
  }
  return result;
}
function clampCoordinate(value: number, limit: number): number {
  return Math.max(0, Math.min(limit - 1, value));
}
function luma(bytes: Uint8Array, p: number): number {
  return 0.2126 * srgbDecode(bytes[p]! / 255) +
    0.7152 * srgbDecode(bytes[p + 1]! / 255) +
    0.0722 * srgbDecode(bytes[p + 2]! / 255);
}
function aaReference(source: Uint8Array, width: number, height: number): Uint8Array {
  const result = new Uint8Array(source);
  const strength = 0.25, threshold = 0.045, alphaThreshold = 0.999;
  const at = (x: number, y: number) => (clampCoordinate(y, height) * width + clampCoordinate(x, width)) * 4;
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    const p = at(x, y), left = at(x - 1, y), right = at(x + 1, y);
    const up = at(x, y - 1), down = at(x, y + 1);
    if (source[p + 3]! / 255 < alphaThreshold) continue;
    if ([left, right, up, down].some(q => source[q + 3]! / 255 < alphaThreshold)) continue;
    const centerLuma = luma(source, p), leftLuma = luma(source, left);
    const rightLuma = luma(source, right), upLuma = luma(source, up), downLuma = luma(source, down);
    const gx = Math.abs(rightLuma - leftLuma), gy = Math.abs(downLuma - upLuma);
    const all = [centerLuma, leftLuma, rightLuma, upLuma, downLuma];
    const contrast = Math.max(...all) - Math.min(...all);
    if (contrast < threshold) continue;
    const a = gx >= gy ? up : left;
    const b = gx >= gy ? down : right;
    if (source[a + 3]! / 255 < alphaThreshold || source[b + 3]! / 255 < alphaThreshold) continue;
    const edgeFactor = Math.max(0, Math.min(1, (contrast - threshold) / Math.max(contrast, 1e-6)));
    for (let c = 0; c < 3; c += 1) {
      const centerLinear = srgbDecode(source[p + c]! / 255);
      const aLinear = srgbDecode(source[a + c]! / 255);
      const bLinear = srgbDecode(source[b + c]! / 255);
      const lo = Math.min(centerLinear, aLinear, bLinear);
      const hi = Math.max(centerLinear, aLinear, bLinear);
      const candidate = Math.max(lo, Math.min(hi, centerLinear + ((aLinear + bLinear) * 0.5 - centerLinear) * strength * edgeFactor));
      result[p + c] = Math.round(srgbEncode(candidate) * 255);
    }
  }
  return result;
}
function paddedFloatRows(width: number, height: number, pixels: Float32Array): { data: Uint8Array; bytesPerRow: number } {
  const bytesPerRow = Math.ceil(width * 16 / 256) * 256;
  const data = new Uint8Array(bytesPerRow * height);
  const packed = new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength);
  for (let y = 0; y < height; y += 1) data.set(packed.subarray(y * width * 16, (y + 1) * width * 16), y * bytesPerRow);
  return { data, bytesPerRow };
}
function rowBytes(width: number): number { return Math.ceil(width * 4 / 256) * 256; }
function createToneMapPipeline(device: GPUDevice): GPURenderPipeline {
  const module = device.createShaderModule({ label: 'viewer edge-AA integration tone-map shader', code: terraToneMapShader });
  const pipeline = device.createRenderPipeline({
    label: 'viewer edge-AA integration tone-map pipeline',
    layout: 'auto',
    vertex: { module, entryPoint: 'fullscreenVertex' },
    fragment: { module, entryPoint: 'toneMapFragment', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  return pipeline;
}
async function renderFrame(
  device: GPUDevice,
  controller: ReturnType<typeof createViewerEdgeAaController>,
  toneMapPipeline: GPURenderPipeline,
  width: number,
  height: number,
  sourceHdr: GPUTexture,
  inputPixels: Float32Array,
  expected: Uint8Array,
  name: string,
): Promise<CaseResult> {
  const output = device.createTexture({
    label: name + ' canvas-like output',
    size: { width, height, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    label: name + ' readback',
    size: rowBytes(width) * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const plan = controller.beginFrame(width, height, output.createView());
    const group = device.createBindGroup({
      label: name + ' HDR input binding',
      layout: toneMapPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: sourceHdr.createView() }],
    });
    const encoder = device.createCommandEncoder({ label: name + ' frame' });
    const toneMap = encoder.beginRenderPass({
      label: name + ' tone-map to selected target',
      colorAttachments: [{
        view: plan.toneMapTargetView,
        loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    toneMap.setPipeline(toneMapPipeline);
    toneMap.setBindGroup(0, group);
    toneMap.draw(3);
    toneMap.end();
    const applied = plan.encodeAfterToneMap(encoder);
    if (applied !== plan.appliesEdgeAa) throw new Error(name + ': frame plan result disagrees with appliesEdgeAa');
    encoder.copyTextureToBuffer(
      { texture: output },
      { buffer: readback, offset: 0, bytesPerRow: rowBytes(width), rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readback.getMappedRange());
    let maxError = 0, changedPixels = 0;
    const directExpected = toneMapReference(inputPixels, width, height);
    for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
      const pixel = y * width + x, actual = y * rowBytes(width) + x * 4, expectedAt = pixel * 4;
      let pixelChanged = false;
      for (let c = 0; c < 4; c += 1) {
        const delta = Math.abs(mapped[actual + c]! - expected[expectedAt + c]!);
        maxError = Math.max(maxError, delta);
        if (expected[expectedAt + c] !== directExpected[expectedAt + c]) pixelChanged = true;
        if (delta > 1) throw new Error(`${name}: GPU/CPU mismatch at ${x},${y} channel ${c}: GPU=${mapped[actual + c]}, CPU=${expected[expectedAt + c]}, delta=${delta}`);
      }
      if (pixelChanged) changedPixels += 1;
    }
    readback.unmap();
    return { name, maxError, changedPixels };
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
    output.destroy();
  }
}
function createHdrTexture(device: GPUDevice, width: number, height: number, pixels: Float32Array): GPUTexture {
  const texture = device.createTexture({
    label: 'viewer edge-AA fixture linear HDR input',
    size: { width, height, depthOrArrayLayers: 1 },
    format: 'rgba32float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const padded = paddedFloatRows(width, height, pixels);
  device.queue.writeTexture(
    { texture },
    new Uint8Array(padded.data.buffer as ArrayBuffer, padded.data.byteOffset, padded.data.byteLength),
    { bytesPerRow: padded.bytesPerRow, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  return texture;
}
function assertCloseToReference(result: CaseResult): void {
  if (result.maxError > 1) throw new Error(result.name + ': GPU output exceeded 1-byte oracle tolerance');
}
export async function runViewerEdgeAaControllerBrowserFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', event => diagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  let controller: ReturnType<typeof createViewerEdgeAaController> | undefined;
  let hdr: GPUTexture | undefined;
  const results: CaseResult[] = [];
  try {
    const format = 'rgba8unorm';
    const initial = hdrPixels(7, 5);
    hdr = createHdrTexture(device, 7, 5, initial);
    const toneMapPipeline = createToneMapPipeline(device);
    controller = createViewerEdgeAaController(device, {
      width: 7, height: 5, colorSpace: 'srgb', sourceFormat: format, outputFormat: format,
      options: { strength: 0.25, edgeThreshold: 0.045, alphaThreshold: 0.999 },
    });
    if (!await controller.setEnabled(true)) throw new Error('initial controller resources did not become ready');
    if (controller.status !== 'ready') throw new Error('controller did not report ready after initial allocation');
    const directInitial = toneMapReference(initial, 7, 5);
    const aaInitial = aaReference(directInitial, 7, 5);
    results.push(await renderFrame(device, controller, toneMapPipeline, 7, 5, hdr, initial, aaInitial, 'enabled initial 7x5'));
    if (results[0]!.changedPixels < 1) throw new Error('enabled AA result did not differ from direct tone-map output');

    if (await controller.setEnabled(false)) throw new Error('disabling unexpectedly reports a ready allocation');
    const disabledResult = await renderFrame(device, controller, toneMapPipeline, 7, 5, hdr, initial, directInitial, 'disabled 7x5');
    assertCloseToReference(disabledResult);
    results.push(disabledResult);
    if (!await controller.setEnabled(true)) throw new Error('re-enable before resize failed');

    const resizedPixels = hdrPixels(5, 3);
    hdr.destroy();
    hdr = createHdrTexture(device, 5, 3, resizedPixels);
    const pendingResize = controller.resize(5, 3);
    if (String(controller.status) !== 'preparing') throw new Error('controller did not report preparing during resize');
    const resizeFallback = await renderFrame(
      device, controller, toneMapPipeline, 5, 3, hdr, resizedPixels,
      toneMapReference(resizedPixels, 5, 3), 'resize pending direct fallback 5x3',
    );
    if (resizeFallback.changedPixels !== 0) throw new Error('resize fallback changed pixels instead of using direct tone mapping');
    results.push(resizeFallback);
    if (!await pendingResize) throw new Error('resized candidate was not committed');
    if (controller.status !== 'ready') throw new Error('controller did not report ready after resized candidate commit');
    if (await controller.setEnabled(false)) throw new Error('disabling after resize unexpectedly reports a ready allocation');
    const resizedDisabled = await renderFrame(device, controller, toneMapPipeline, 5, 3, hdr, resizedPixels,
      toneMapReference(resizedPixels, 5, 3), 'disabled after resize 5x3');
    if (resizedDisabled.changedPixels !== 0) throw new Error('disabled resized path did not preserve direct tone-map output');
    results.push(resizedDisabled);

    if (!await controller.setEnabled(true)) throw new Error('re-enabled resized resources were not ready');
    const resizedDirect = toneMapReference(resizedPixels, 5, 3);
    const resizedAa = aaReference(resizedDirect, 5, 3);
    const reenabled = await renderFrame(device, controller, toneMapPipeline, 5, 3, hdr, resizedPixels, resizedAa, 're-enabled 5x3');
    if (reenabled.changedPixels < 1) throw new Error('re-enabled resized AA result did not differ from direct tone-map output');
    results.push(reenabled);

    if (diagnostics.length) throw new Error('uncaptured GPU errors: ' + diagnostics.join('; '));
    return results.map(result => `PASS ${result.name}: max error ${result.maxError} byte(s), ${result.changedPixels} pixels differ from direct tone map`).join('\n') +
      '\nPASS production tone-map shader → controller intermediate → texture AA → canvas-like readback. CPU oracle is fixture-side; readback is test-only.';
  } finally {
    try { controller?.dispose(); } catch { /* Preserve the fixture result/failure. */ }
    hdr?.destroy();
    device.destroy();
  }
}
