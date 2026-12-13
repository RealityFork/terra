import {
  createEdgeAaTextureResources,
  type EdgeAaTextureResources,
} from '../../../src/terra/postprocess/edge-aa-texture-resources.ts';

function alignedBytesPerRow(width: number): number { return Math.ceil(width * 4 / 256) * 256; }
async function checkConstant(
  device: GPUDevice,
  resources: EdgeAaTextureResources,
  width: number,
  height: number,
  label: string,
): Promise<string> {
  if (!resources.isReadyFor(width, height) || !resources.sourceView) throw new Error(label + ': resource pair does not match requested size');
  const output = device.createTexture({
    label: label + ' output target',
    size: { width, height, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const rowBytes = alignedBytesPerRow(width);
  const readback = device.createBuffer({
    label: label + ' fixture readback',
    size: rowBytes * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label });
    const toneMap = encoder.beginRenderPass({
      label: label + ' synthetic tone-map producer',
      colorAttachments: [{
        view: resources.sourceView,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0.23, g: 0.42, b: 0.69, a: 0.73 },
      }],
    });
    toneMap.end();
    resources.encode(encoder, output.createView(), width, height);
    encoder.copyTextureToBuffer(
      { texture: output },
      { buffer: readback, offset: 0, bytesPerRow: rowBytes, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(readback.getMappedRange());
    const expected = [Math.round(0.23 * 255), Math.round(0.42 * 255), Math.round(0.69 * 255), Math.round(0.73 * 255)];
    let maxError = 0;
    for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
      const offset = y * rowBytes + x * 4;
      for (let channel = 0; channel < 4; channel += 1) {
        const delta = Math.abs(bytes[offset + channel]! - expected[channel]!);
        maxError = Math.max(maxError, delta);
        if (delta > 1) throw new Error(`${label}: pixel ${x},${y} channel ${channel}: expected ${expected[channel]}, got ${bytes[offset + channel]}`);
      }
    }
    readback.unmap();
    return `PASS ${label} ${width}×${height}, max error ${maxError} byte`;
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
    output.destroy();
  }
}
export async function runEdgeAaTextureResourcesBrowserFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) => diagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  let resources: EdgeAaTextureResources | undefined;
  try {
    resources = await createEdgeAaTextureResources(device, {
      width: 3, height: 3, colorSpace: 'linear', sourceFormat: 'rgba8unorm', outputFormat: 'rgba8unorm',
    });
    const first = await checkConstant(device, resources, 3, 3, 'initial resources');
    const changed = await resources.resize(5, 3);
    if (!changed || !resources.isReadyFor(5, 3)) throw new Error('transactional resize did not commit');
    const second = await checkConstant(device, resources, 5, 3, 'resized resources');
    if (diagnostics.length) throw new Error('GPU diagnostic: ' + diagnostics.join('; '));
    return first + '\\n' + second + '\\nPASS old intermediate/pass pair was replaced only after resized candidate setup. Readback is fixture-only.';
  } finally {
    resources?.dispose();
    device.destroy();
  }
}
