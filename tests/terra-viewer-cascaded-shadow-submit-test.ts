import { createViewerCascadedShadowController } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { cascadedDirectionalShadowWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3, aspect: 1, nearDistance: 0.1, farDistance: 10,
};
function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}
function makeReceiverDataLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({ entries: [0, 1, 2, 3].map(binding => ({
    binding, visibility: GPUShaderStage.FRAGMENT,
    buffer: { type: 'uniform' as GPUBufferBindingType, minBindingSize: 16 },
  })) });
}
async function makePipeline(device: GPUDevice, cascadeLayout: GPUBindGroupLayout, dataLayout: GPUBindGroupLayout): Promise<GPURenderPipeline> {
  const module = device.createShaderModule({ code: `
    struct Probe { value: vec4<f32> }
    @group(1) @binding(0) var<uniform> splitDepths: Probe;
    @group(1) @binding(1) var<uniform> clip0: Probe;
    @group(1) @binding(2) var<uniform> clip1: Probe;
    @group(1) @binding(3) var<uniform> params: Probe;
    struct Out { @builtin(position) position: vec4<f32> }
    @vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
      var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
      var out: Out; out.position = vec4<f32>(p[index], 0.0, 1.0); return out;
    }
    ${cascadedDirectionalShadowWgsl(2)}
    @fragment fn fs() -> @location(0) vec4<f32> {
      let farDepths = array<f32, 2>(splitDepths.value.x, splitDepths.value.y);
      let clips = array<vec4<f32>, 2>(clip0.value, clip1.value);
      let visibility = terraCascadedDirectionalShadow(params.value.x, farDepths, clips, params.value.y);
      let selectedNear = params.value.x <= splitDepths.value.x;
      return vec4<f32>(visibility, select(0.0, 1.0, selectedNear), 0.0, 1.0);
    }
  ` });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter(message => message.type === 'error');
  assert(errors.length === 0, 'receiver shader compilation: ' + errors.map(item => item.message).join(' | '));
  const layout = device.createPipelineLayout({ bindGroupLayouts: [cascadeLayout, dataLayout] });
  device.pushErrorScope('validation');
  const pipeline = device.createRenderPipeline({
    layout, vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const error = await device.popErrorScope();
  assert(error === null, 'receiver pipeline validation: ' + (error?.message ?? ''));
  return pipeline;
}
async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const buffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice(0, 4);
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}
async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  const controller = await createViewerCascadedShadowController(device, {
    width: 16, height: 16, cascadeCount: 2, logarithmicBlend: 0.5, lightDepthPadding: 1,
  });
  controller.setEnabled(true);
  const emptyCaster = device.createBuffer({ size: 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const output = device.createTexture({
    size: [4, 4], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const values = [
    new Float32Array([5, 10, 0, 0]),
    new Float32Array([0, 0, 0.5, 1]),
    new Float32Array([0, 0, 0.5, 1]),
    new Float32Array([2, 0.0001, 0, 0]),
  ];
  const buffers = values.map(value => {
    const buffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, value);
    return buffer;
  });
  const dataLayout = makeReceiverDataLayout(device);
  const receiverGroup = device.createBindGroup({
    layout: dataLayout,
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer, size: 16 } })),
  });
  let pipeline = await makePipeline(device, controller.receiverBindGroupLayout!, dataLayout);
  const sample = async (viewDepth: number): Promise<Uint8Array> => {
    device.queue.writeBuffer(buffers[3]!, 0, new Float32Array([viewDepth, 0.0001, 0, 0]));
    let callbackRan = false;
    const plan = controller.submitFrame(camera, [0.25, -1, 0.1], {
      positions: emptyCaster, vertexCount: 0, casterCount: 0,
    }, (encoder, framePlan) => {
      callbackRan = true;
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: output.createView(), loadOp: 'clear', storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, framePlan.receiverBindGroup);
      pass.setBindGroup(1, receiverGroup);
      pass.draw(3);
      pass.end();
    });
    assert(plan !== undefined && callbackRan, 'submitFrame callback/plan was not produced');
    return readPixel(device, output);
  };
  const near = await sample(2);
  const far = await sample(7);
  assert(near[0] === 255 && near[1] === 255 && near[3] === 255, 'near receiver expected lit/near, got ' + Array.from(near));
  assert(far[0] === 255 && far[1] === 0 && far[3] === 255, 'far receiver expected lit/far, got ' + Array.from(far));
  assert(await controller.resize(32, 16), 'controller resize/reconfigure failed');
  pipeline = await makePipeline(device, controller.receiverBindGroupLayout!, dataLayout);
  const afterResize = await sample(7);
  assert(afterResize[0] === 255 && afterResize[1] === 0 && afterResize[3] === 255,
    'receiver after reconfigure expected lit/far, got ' + Array.from(afterResize));
  assert(uncaptured.length === 0, 'uncaptured validation error: ' + (uncaptured[0]?.message ?? ''));

  controller.dispose();
  emptyCaster.destroy();
  output.destroy();
  for (const buffer of buffers) buffer.destroy();
  device.destroy();
  result.textContent = JSON.stringify({
    status: 'PASS',
    near: Array.from(near),
    far: Array.from(far),
    afterResize: Array.from(afterResize),
    note: 'Controller owns depth and receiver submissions, then reconfigure/readback; no viewer integration or performance claim.',
  }, null, 2);
}
run().catch(error => { result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error)); });
