import { createDirectionalShadowMap, directionalShadowPcfWgsl } from '../src/terra/lighting/shadows/directional-shadow.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}
function matrix(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<number> {
  const buffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange())[0];
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const shadow = await createDirectionalShadowMap(device, { width: 32, height: 32 });
  const fullData = new Float32Array([
    -1, -1, 0.399,  3, -1, 0.399,  -1, 3, 0.399,
    3, -1, 0.399,  3, 3, 0.399,  -1, 3, 0.399,
  ]);
  // The clip-space x=0 edge lands between texels 15 and 16. The receiver is
  // positioned so its nine taps land at texel centers; exactly one of three
  // tap columns is shadowed, giving expected visibility 6/9.
  const halfData = new Float32Array([
    -1, -1, 0.399,  0, -1, 0.399,  -1, 1, 0.399,
    0, -1, 0.399,  0, 1, 0.399,  -1, 1, 0.399,
  ]);
  const fullVertices = device.createBuffer({ size: fullData.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const halfVertices = device.createBuffer({ size: halfData.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(fullVertices, 0, fullData);
  device.queue.writeBuffer(halfVertices, 0, halfData);
  const receiverData = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  const receiverModule = device.createShaderModule({ code: `
    struct Output { @builtin(position) position: vec4<f32> };
    struct Receiver { clip: vec4<f32>, bias: f32 };
    @group(0) @binding(2) var<uniform> receiver: Receiver;
    @vertex fn vs(@builtin(vertex_index) index: u32) -> Output {
      var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
      var out: Output; out.position = vec4<f32>(p[index], 0.0, 1.0); return out;
    }
    ${directionalShadowPcfWgsl}
    @fragment fn fs() -> @location(0) vec4<f32> {
      return vec4<f32>(terraDirectionalShadow(receiver.clip, receiver.bias), 0.0, 0.0, 1.0);
    }
  ` });
  const receiverPipeline = device.createRenderPipeline({
    layout: 'auto', vertex: { module: receiverModule, entryPoint: 'vs' },
    fragment: { module: receiverModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const receiverBind = device.createBindGroup({
    layout: receiverPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: shadow.depthView },
      { binding: 1, resource: shadow.comparisonSampler },
      { binding: 2, resource: { buffer: receiverData, size: 32 } },
    ],
  });
  const output = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });

  const encode = (
    casters: boolean,
    bias: number,
    clip: readonly [number, number, number, number] = [0.03125, -0.03125, 0.4, 1],
    half = false,
  ) => {
    device.queue.writeBuffer(receiverData, 0, new Float32Array([...clip, bias, 0, 0, 0]));
    const encoder = device.createCommandEncoder();
    if (casters) {
      const data = half ? halfData : fullData;
      shadow.encodeCasters(encoder, half ? halfVertices : fullVertices, data.length / 3, matrix());
    } else {
      shadow.encodeCasters(encoder, fullVertices, 0, matrix());
    }
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: output.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(receiverPipeline); pass.setBindGroup(0, receiverBind); pass.draw(3); pass.end();
    device.queue.submit([encoder.finish()]);
  };

  encode(false, 0);
  const noBlocker = await readPixel(device, output);
  encode(true, 0);
  const blocked = await readPixel(device, output);
  encode(true, 0.002);
  const biasRescued = await readPixel(device, output);
  encode(true, 0, [2, 0, 0.4, 1]);
  const outOfMapLit = await readPixel(device, output);
  encode(true, 0, undefined, true);
  const partialEdge = await readPixel(device, output);

  assert(noBlocker > 240, `expected lit receiver without caster, got ${noBlocker}`);
  assert(blocked < 16, `expected blocker to occlude receiver, got ${blocked}`);
  assert(biasRescued > 240, `expected receiver bias to move reference in front of near-coplanar depth, got ${biasRescued}`);
  assert(outOfMapLit > 240, `expected out-of-map receiver to be lit, got ${outOfMapLit}`);
  assert(Math.abs(partialEdge - 170) <= 8, `expected 6/9 visibility at the shadow edge (~170/255), got ${partialEdge}`);

  shadow.destroy();
  receiverData.destroy();
  output.destroy();
  halfVertices.destroy();
  fullVertices.destroy();
  device.destroy();
  result.textContent = JSON.stringify({
    status: 'PASS',
    noBlocker,
    blocked,
    biasRescued,
    outOfMapLit,
    partialEdge,
    expectedPartialVisibility: '6/9 = 170/255 (one of three tap columns is blocked)',
    note: 'Requires a real browser WebGPU adapter; Node tests use mocks only.',
  }, null, 2);
}
run().catch(error => { result.textContent = `FAIL: ${error instanceof Error ? error.stack : String(error)}`; });
