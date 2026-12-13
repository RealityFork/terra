import {
  compositeTerraWeightedOit,
  createTerraWeightedBlendedOit,
  TERRA_WEIGHTED_OIT_WGSL,
} from '../src/terra/materials/weighted-blended-oit.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing weighted OIT fixture output.');

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function approxBytes(a: readonly number[], b: readonly number[], tolerance: number): boolean {
  return a.length === b.length && a.every((value, index) => Math.abs(value - b[index]!) <= tolerance);
}
async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<[number, number, number, number]> {
  const buffer = device.createBuffer({
    size: 256 * 64,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder({ label: 'weighted OIT pixel readback' });
    encoder.copyTextureToBuffer(
      { texture },
      { buffer, bytesPerRow: 256, rowsPerImage: 64 },
      [64, 64, 1],
    );
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(buffer.getMappedRange());
    const offset = 32 * 256 + 32 * 4;
    return [bytes[offset]!, bytes[offset + 1]!, bytes[offset + 2]!, bytes[offset + 3]!];
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', (event) => {
    uncaptured.push((event as GPUUncapturedErrorEvent).error);
  });
  let oit: Awaited<ReturnType<typeof createTerraWeightedBlendedOit>> | undefined;
  const ownedTextures: GPUTexture[] = [];
  const ownedBuffers: GPUBuffer[] = [];
  try {
    const width = 64;
    const height = 64;
    oit = await createTerraWeightedBlendedOit(device, { width, height, outputFormat: 'rgba8unorm' });
    const depthTexture = device.createTexture({
      label: 'weighted OIT fixture opaque depth',
      size: [width, height, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const opaqueTexture = device.createTexture({
      label: 'weighted OIT fixture opaque color',
      size: [width, height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const outputTexture = device.createTexture({
      label: 'weighted OIT fixture resolved color',
      size: [width, height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    ownedTextures.push(depthTexture, opaqueTexture, outputTexture);
    const opaquePixels = new Uint8Array(width * height * 4);
    for (let offset = 0; offset < opaquePixels.length; offset += 4) {
      opaquePixels[offset] = 13;
      opaquePixels[offset + 1] = 26;
      opaquePixels[offset + 2] = 51;
      opaquePixels[offset + 3] = 255;
    }
    device.queue.writeTexture(
      { texture: opaqueTexture },
      opaquePixels,
      { bytesPerRow: width * 4, rowsPerImage: height },
      [width, height, 1],
    );

    const clearEncoder = device.createCommandEncoder({ label: 'weighted OIT fixture depth clear' });
    const clearPass = clearEncoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
        depthClearValue: 1,
      },
    });
    clearPass.end();
    device.queue.submit([clearEncoder.finish()]);

    const shader = device.createShaderModule({
      label: 'weighted OIT intersecting triangles shader',
      code: `
struct VertexInput {
  @location(0) position: vec3<f32>,
  @location(1) color: vec4<f32>,
}
struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
}
@vertex fn vs(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  output.position = vec4<f32>(input.position, 1.0);
  output.color = input.color;
  return output;
}
${TERRA_WEIGHTED_OIT_WGSL}
@fragment fn fs(input: VertexOutput) -> TerraWeightedOitFragmentOutput {
  return terraWeightedOitOutput(input.color.rgb, input.color.a, input.position.z);
}
`,
    });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    assert(shaderErrors.length === 0,
      'weighted OIT shader compilation failed: ' + shaderErrors.map((message) => message.message).join('; '));

    const pipeline = device.createRenderPipeline({
      label: 'weighted OIT intersecting triangle pipeline',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{
          arrayStride: 7 * Float32Array.BYTES_PER_ELEMENT,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 3 * Float32Array.BYTES_PER_ELEMENT, format: 'float32x4' },
          ],
        }],
      },
      fragment: {
        module: shader,
        entryPoint: 'fs',
        targets: oit.colorTargetStates(),
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
    });
    const vertexData = new Float32Array([
      // Red surface: depth rises from left to right.
      -0.82, -0.78, 0.20, 1.0, 0.05, 0.03, 0.45,
       0.82, -0.78, 0.80, 1.0, 0.05, 0.03, 0.45,
       0.00,  0.82, 0.50, 1.0, 0.05, 0.03, 0.45,
      // Green surface: depth falls from left to right; the planes cross.
      -0.82, -0.78, 0.80, 0.04, 0.9, 0.12, 0.60,
       0.82, -0.78, 0.20, 0.04, 0.9, 0.12, 0.60,
       0.00,  0.82, 0.50, 0.04, 0.9, 0.12, 0.60,
    ]);
    const vertexBuffer = device.createBuffer({
      label: 'weighted OIT intersecting triangle vertices',
      size: vertexData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(vertexBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, vertexData);
    const compositeGroup = oit.createCompositeBindGroup(opaqueTexture.createView());
    const drawOrder = async (reverse: boolean): Promise<[number, number, number, number]> => {
      const encoder = device.createCommandEncoder({
        label: reverse ? 'weighted OIT reverse draw order' : 'weighted OIT forward draw order',
      });
      const pass = oit!.beginTransparentPass(encoder, depthTexture.createView());
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0, vertexBuffer);
      if (reverse) {
        pass.draw(3, 1, 3);
        pass.draw(3, 1, 0);
      } else {
        pass.draw(3, 1, 0);
        pass.draw(3, 1, 3);
      }
      pass.end();
      oit!.encodeComposite(encoder, compositeGroup, outputTexture.createView());
      device.queue.submit([encoder.finish()]);
      return readPixel(device, outputTexture);
    };

    const forward = await drawOrder(false);
    const reverse = await drawOrder(true);
    assert(approxBytes(forward, reverse, 1),
      'OIT output changed with intersecting-triangle draw order: forward=' + forward + ', reverse=' + reverse);
    const cpuLinear = compositeTerraWeightedOit([13 / 255, 26 / 255, 51 / 255, 1], [
      { color: [1, 0.05, 0.03], alpha: 0.45, depth: 0.5 },
      { color: [0.04, 0.9, 0.12], alpha: 0.60, depth: 0.5 },
    ]);
    const cpuBytes = cpuLinear.map((channel) => Math.round(Math.min(1, Math.max(0, channel)) * 255));
    assert(approxBytes(forward, cpuBytes, 4),
      'GPU OIT resolve diverged from CPU accumulation oracle: GPU=' + forward + ', CPU=' + cpuBytes);
    assert(forward[0]! > 20 && forward[1]! > 20 && forward[2]! > 20,
      'intersecting transparent triangles did not composite over the opaque background: ' + forward);
    assert(uncaptured.length === 0,
      'uncaptured WebGPU error: ' + (uncaptured[0] && 'message' in uncaptured[0] ? uncaptured[0].message : String(uncaptured[0])));

    result.textContent = JSON.stringify({
      status: 'PASS',
      fixture: 'two intersecting transparent triangles, both draw permutations',
      forwardRgba8: forward,
      reverseRgba8: reverse,
      cpuExpectedRgba8: cpuBytes,
      orderToleranceBytes: 1,
      cpuToleranceBytes: 4,
      constraints: [
        'Weighted blended OIT is an approximate order-independent composite, not physically exact depth ordering.',
        'No viewer integration, refraction, transmission, or per-fragment refraction claim.',
        'Uses two rgba16float blendable targets and a caller-owned depth texture.',
      ],
    }, null, 2);
  } finally {
    oit?.destroy();
    for (const texture of ownedTextures) texture.destroy();
    for (const buffer of ownedBuffers) buffer.destroy();
    device.destroy();
  }
}

run().catch((error: unknown) => {
  result.dataset.state = 'error';
  result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
});
