import {
  buildViewerHiZDepthPyramid,
  createViewerHiZPyramid,
  type ViewerHiZDepthLevel,
} from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';

const DEPTH_FIXTURE_SHADER = `
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  var positions = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f(3.0, -1.0),
    vec2f(-1.0, 3.0),
  );
  return vec4f(positions[index], 0.5, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4f) -> @builtin(frag_depth) f32 {
  let x = u32(position.x);
  let y = u32(position.y);
  return f32((x * 13u + y * 7u) % 31u + 1u) / 32.0;
}
`;

function fixtureDepth(width: number, height: number): Float32Array {
  const values = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      values[y * width + x] = Math.fround(((x * 13 + y * 7) % 31 + 1) / 32);
    }
  }
  return values;
}

function equalDepths(actual: Float32Array, expected: Float32Array): number | undefined {
  if (actual.length !== expected.length) return 0;
  for (let index = 0; index < actual.length; index += 1) {
    if (Math.abs(actual[index]! - expected[index]!) > 1e-7) return index;
  }
  return undefined;
}

async function readbackLevels(
  device: GPUDevice,
  levels: readonly { width: number; height: number; byteLength: number; buffer: GPUBuffer }[],
): Promise<ViewerHiZDepthLevel[]> {
  const staging: GPUBuffer[] = [];
  try {
    for (let index = 0; index < levels.length; index += 1) {
      const level = levels[index]!;
      staging.push(device.createBuffer({
        label: `Hi-Z browser readback level ${index}`,
        size: level.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }));
    }
    const encoder = device.createCommandEncoder({ label: 'Hi-Z browser readback encoder' });
    for (let index = 0; index < levels.length; index += 1) {
      encoder.copyBufferToBuffer(levels[index]!.buffer, 0, staging[index]!, 0, levels[index]!.byteLength);
    }
    device.queue.submit([encoder.finish()]);
    await Promise.all(staging.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
    return levels.map((level, index) => ({
      width: level.width,
      height: level.height,
      data: new Float32Array(staging[index]!.getMappedRange().slice(0)),
    }));
  } finally {
    for (const buffer of staging) {
      try { buffer.unmap(); } catch { /* Mapping may not have completed after validation/loss. */ }
      buffer.destroy();
    }
  }
}

async function runCase(device: GPUDevice, width: number, height: number): Promise<string> {
  const depthTexture = device.createTexture({
    label: `Hi-Z fixture depth ${width}x${height}`,
    size: { width, height },
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  let pyramid: Awaited<ReturnType<typeof createViewerHiZPyramid>> | undefined;
  try {
    const module = device.createShaderModule({ label: 'Hi-Z source depth fixture WGSL', code: DEPTH_FIXTURE_SHADER });
    const pipeline = device.createRenderPipeline({
      label: `Hi-Z source depth fixture ${width}x${height}`,
      layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });
    pyramid = await createViewerHiZPyramid(device, width, height, depthTexture.createView());
    const encoder = device.createCommandEncoder({ label: 'Hi-Z depth render and reduction encoder' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(pipeline);
    pass.draw(3);
    pass.end();
    pyramid.encode(encoder);
    device.queue.submit([encoder.finish()]);

    const actual = await readbackLevels(device, pyramid.levels);
    const oracle = buildViewerHiZDepthPyramid(width, height, fixtureDepth(width, height));
    if (actual.length !== oracle.length) throw new Error(`${width}x${height}: level count mismatch`);
    for (let level = 0; level < oracle.length; level += 1) {
      const expected = oracle[level]!;
      const got = actual[level]!;
      if (got.width !== expected.width || got.height !== expected.height) {
        throw new Error(`${width}x${height} L${level}: dimensions mismatch`);
      }
      const mismatch = equalDepths(got.data, expected.data);
      if (mismatch !== undefined) {
        throw new Error(
          `${width}x${height} L${level} texel ${mismatch}: GPU=${got.data[mismatch]}, CPU=${expected.data[mismatch]}`,
        );
      }
    }
    return `${width}x${height}: ${oracle.length} levels, ${pyramid.totalBytes} output bytes exact`;
  } finally {
    pyramid?.dispose();
    try { depthTexture.destroy(); } catch { /* Ignore duplicate/lost-device cleanup. */ }
  }
}

export async function runViewerHiZBrowserFixture(
  device: GPUDevice,
  resultElement: HTMLElement,
): Promise<void> {
  try {
    const output: string[] = [];
    for (const [width, height] of [[7, 5], [1, 5], [1, 1]] as const) {
      output.push(await runCase(device, width, height));
    }
    resultElement.dataset.state = 'pass';
    resultElement.textContent =
      'PASS: depth32float forward-Z fixture, GPU max-reduction levels, and CPU oracle agree.\n' +
      output.join('\n') +
      '\nThis validates pyramid generation only; no occlusion test or viewer integration is included.';
  } catch (error) {
    resultElement.dataset.state = 'fail';
    resultElement.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    throw error;
  }
}
