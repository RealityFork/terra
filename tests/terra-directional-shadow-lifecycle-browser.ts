import { createDirectionalShadowMap, directionalShadowPcfWgsl } from '../src/terra/lighting/shadows/directional-shadow.ts';

import { createTerraStaticGlbRenderer } from '../src/terra/render.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
async function read(device: GPUDevice, texture: GPUTexture): Promise<number> {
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
function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}
function identity(): Float32Array {
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
}
function shiftedDepth(amount: number): Float32Array {
  const matrix = identity();
  matrix[14] = amount;
  return matrix;
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No adapter');
  const device = await adapter.requestDevice();
  // Compile the actual Sponza receiver, including both the camera cutout flag and GI varyings.
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 32;
  const renderer = await createTerraStaticGlbRenderer(canvas, {
    device, directionalShadow: { mapSize: 512, bakedSurfaceGi: true },
  });
  await renderer.dispose();
  const shadow = await createDirectionalShadowMap(device, { width: 32, height: 32 });
  const positions = new Float32Array([
    -1,-1,.3, 3,-1,.3, -1,3,.3,
    3,-1,.3, 3,3,.3, -1,3,.3,
  ]);
  const vertexBuffer = device.createBuffer({ size: positions.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vertexBuffer, 0, new Float32Array(positions));
  const module = device.createShaderModule({ code: `
    struct Output { @builtin(position) position: vec4<f32> };
    @vertex fn vs(@builtin(vertex_index) i: u32) -> Output {
      var points = array<vec2<f32>,3>(vec2<f32>(-1,-1),vec2<f32>(3,-1),vec2<f32>(-1,3));
      var out: Output; out.position=vec4<f32>(points[i],0,1); return out;
    }
    ${directionalShadowPcfWgsl}
    @fragment fn fs() -> @location(0) vec4<f32> {
      return vec4<f32>(terraDirectionalShadow(vec4<f32>(0,0,.4,1),0),0,0,1);
    }
  ` });
  const pipeline = device.createRenderPipeline({
    layout: 'auto', vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: shadow.depthView },
      { binding: 1, resource: shadow.comparisonSampler },
    ],
  });
  const output = device.createTexture({ size: [1,1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });

  async function encodeAndRead(count: number, matrix: Float32Array): Promise<number> {
    const encoder = device.createCommandEncoder();
    shadow.encodeCasters(encoder, vertexBuffer, count, matrix);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: output.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
    device.queue.submit([encoder.finish()]);
    return read(device, output);
  }

  const blockedAtOriginalVp = await encodeAndRead(6, identity());
  const clearAfterZeroCasterPass = await encodeAndRead(0, identity());
  const litAfterVpDepthShift = await encodeAndRead(6, shiftedDepth(0.2));
  const blockedAfterVpReturns = await encodeAndRead(6, identity());
  assert(blockedAtOriginalVp < 16, `expected initial blocker to occlude receiver, got ${blockedAtOriginalVp}`);
  assert(clearAfterZeroCasterPass > 240, `zero-caster pass must clear the old map to lit, got ${clearAfterZeroCasterPass}`);
  assert(litAfterVpDepthShift > 240, `updated VP must move caster depth in front of receiver, got ${litAfterVpDepthShift}`);
  assert(blockedAfterVpReturns < 16, `repeated encoding with original VP must restore occlusion, got ${blockedAfterVpReturns}`);

  device.destroy();
  const loss = await device.lost;
  shadow.destroy();
  result.textContent = JSON.stringify({
    status: 'PASS',
    blockedAtOriginalVp,
    clearAfterZeroCasterPass,
    litAfterVpDepthShift,
    blockedAfterVpReturns,
    deviceLost: loss.reason,
    note: 'Device loss is reported to the caller; helper destruction releases only helper-owned texture and uniform.',
  }, null, 2);
}
run().then(() => {
  result.dataset.state = 'pass';
}).catch((error: unknown) => {
  result.textContent = `FAIL: ${error instanceof Error ? error.stack : String(error)}`;
  result.dataset.state = 'fail';
});
