import { terraToneMapShader } from '../../../src/terra/postprocess/tone-map-shader.ts';
import { terraToneMapSrgbChannel } from './tone-map-test-oracle.ts';

const HDR_VALUES = [0.001, 0.0035, 0.18, 8] as const;
const WIDTH = HDR_VALUES.length;

function assertCloseByte(actual: number, expected: number, label: string): void {
  if (Math.abs(actual - expected) > 1) {
    throw new Error(label + ': GPU byte ' + actual + ' differs from CPU reference ' + expected);
  }
}

export async function runTerraToneMapGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const resources: GPUBuffer[] = [];
  let hdrTexture: GPUTexture | undefined;
  let outputTexture: GPUTexture | undefined;
  let mappedBuffer: GPUBuffer | undefined;
  const diagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) => {
    diagnostics.push((event as GPUUncapturedErrorEvent).error.message);
  });
  void device.lost.then((info) => diagnostics.push('device lost: ' + info.message));

  try {
    hdrTexture = device.createTexture({
      label: 'Tone-map HDR input values',
      size: [WIDTH, 1, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const hdrPixels = new Float32Array(WIDTH * 4);
    HDR_VALUES.forEach((value, index) => hdrPixels.set([value, value, value, 1], index * 4));
    device.queue.writeTexture(
      { texture: hdrTexture },
      hdrPixels,
      { bytesPerRow: WIDTH * 16, rowsPerImage: 1 },
      [WIDTH, 1, 1],
    );

    outputTexture = device.createTexture({
      label: 'Tone-map sRGB numeric output',
      size: [WIDTH, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      label: 'Tone-map output readback',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(readback);

    const module = device.createShaderModule({ label: 'Terra exact sRGB tone map', code: terraToneMapShader });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('; '));
    }
    device.pushErrorScope('validation');
    const pipeline = device.createRenderPipeline({
      label: 'Terra tone-map GPU regression pipeline',
      layout: 'auto',
      vertex: { module, entryPoint: 'fullscreenVertex' },
      fragment: { module, entryPoint: 'toneMapFragment', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Pipeline validation failed: ' + pipelineError.message);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: hdrTexture.createView() }],
    });

    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'Tone-map GPU fixture encoder' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: outputTexture.createView(),
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: outputTexture },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
      [WIDTH, 1, 1],
    );
    device.queue.submit([encoder.finish()]);
    const dispatchError = await device.popErrorScope();
    if (dispatchError) throw new Error('Render/readback validation failed: ' + dispatchError.message);

    await readback.mapAsync(GPUMapMode.READ);
    mappedBuffer = readback;
    const bytes = new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();
    mappedBuffer = undefined;
    if (diagnostics.length > 0) throw new Error('GPU runtime diagnostic: ' + diagnostics.join('; '));

    const lines: string[] = [];
    HDR_VALUES.forEach((hdrValue, index) => {
      const expected = Math.round(terraToneMapSrgbChannel(hdrValue) * 255);
      const actual = bytes[index * 4]!;
      assertCloseByte(actual, expected, 'HDR ' + hdrValue);
      assertCloseByte(bytes[index * 4 + 1]!, expected, 'green HDR ' + hdrValue);
      assertCloseByte(bytes[index * 4 + 2]!, expected, 'blue HDR ' + hdrValue);
      if (bytes[index * 4 + 3] !== 255) {
        throw new Error('Output alpha changed at pixel ' + index + ': ' + bytes[index * 4 + 3]);
      }
      lines.push('PASS HDR ' + hdrValue + ' → encoded byte ' + actual + ' (CPU ' + expected + ')');
    });
    if (bytes[0]! >= 6) {
      throw new Error('Dark output is too bright; the sRGB transfer may have been applied twice.');
    }
    if (bytes[8]! <= 100 || bytes[8]! >= 150) {
      throw new Error('Midrange output is inconsistent with one tone-map and one sRGB encode.');
    }
    return lines.join('\\n');
  } finally {
    if (mappedBuffer) {
      try { mappedBuffer.unmap(); } catch {}
    }
    for (const buffer of resources) {
      try { buffer.destroy(); } catch {}
    }
    try { hdrTexture?.destroy(); } catch {}
    try { outputTexture?.destroy(); } catch {}
    try { device.destroy(); } catch {}
  }
}
