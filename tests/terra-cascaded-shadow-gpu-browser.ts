import {
  fitPerspectiveCascadeToDirectionalLight,
  computeCascadedShadowSplits,
  type CascadedShadowFit,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { createCascadedDirectionalShadowMaps, cascadedDirectionalShadowWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const MAP_SIZE = 32;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3, aspect: 1, nearDistance: 1, farDistance: 10,
};
function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}
function worldPoint(fit: CascadedShadowFit, x: number, y: number, depth: number): [number, number, number] {
  const d = fit.lightDirection, r = fit.lightRight, u = fit.lightUp;
  return [r[0] * x + u[0] * y + d[0] * depth,
    r[1] * x + u[1] * y + d[1] * depth,
    r[2] * x + u[2] * y + d[2] * depth];
}
function casterVertices(fit: CascadedShadowFit, depth: number): Float32Array {
  const b = fit.lightSpaceBounds;
  const ix = fit.texelWorldSizeX * 0.25, iy = fit.texelWorldSizeY * 0.25;
  const left = b.minX + ix, right = b.maxX - ix, bottom = b.minY + iy, top = b.maxY - iy;
  return new Float32Array([
    ...worldPoint(fit, left, bottom, depth), ...worldPoint(fit, right, bottom, depth), ...worldPoint(fit, left, top, depth),
    ...worldPoint(fit, right, bottom, depth), ...worldPoint(fit, right, top, depth), ...worldPoint(fit, left, top, depth),
  ]);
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

  const splits = computeCascadedShadowSplits({
    nearDistance: 1, farDistance: 10, cascadeCount: 2, logarithmicBlend: 0,
  });
  const boundary = splits.boundaries[1]!;
  const fits = [
    fitPerspectiveCascadeToDirectionalLight(camera, [0, 0, -1], {
      width: MAP_SIZE, height: MAP_SIZE, nearDistance: 1, farDistance: boundary, lightDepthPadding: 0.75,
    }),
    fitPerspectiveCascadeToDirectionalLight(camera, [0, 0, -1], {
      width: MAP_SIZE, height: MAP_SIZE, nearDistance: boundary, farDistance: 10,
    }),
  ];
  const casterData = casterVertices(fits[0]!, 0.5);
  const caster = device.createBuffer({ size: casterData.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const empty = device.createBuffer({ size: 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(caster, 0, casterData);

  const shadows = await createCascadedDirectionalShadowMaps(device, { width: MAP_SIZE, height: MAP_SIZE, cascadeCount: 2 });
  shadows.renderCastersAndSubmit([
    { positions: caster, vertexCount: 6 },
    { positions: empty, vertexCount: 0 },
  ], [fits[0]!.lightViewProjection, fits[1]!.lightViewProjection]);

  const matrixBuffers = fits.map(fit => {
    const buffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, fit.lightViewProjection);
    return buffer;
  });
  const params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const module = device.createShaderModule({ code: `
    struct Params { world: vec4<f32>, viewDepth: f32, split0: f32, split1: f32, bias: f32 };
    struct Out { @builtin(position) position: vec4<f32> };
    @group(1) @binding(0) var<uniform> nearMatrix: mat4x4<f32>;
    @group(1) @binding(1) var<uniform> farMatrix: mat4x4<f32>;
    @group(1) @binding(2) var<uniform> params: Params;
    @vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
      var p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
      var out: Out; out.position = vec4<f32>(p[index], 0.0, 1.0); return out;
    }
    ${cascadedDirectionalShadowWgsl(2)}
    @fragment fn fs() -> @location(0) vec4<f32> {
      let clips = array<vec4<f32>, 2>(nearMatrix * params.world, farMatrix * params.world);
      let farDepths = array<f32, 2>(params.split0, params.split1);
      let visibility = terraCascadedDirectionalShadow(params.viewDepth, farDepths, clips, params.bias);
      return vec4<f32>(visibility, select(1.0, 0.0, params.viewDepth <= params.split0), 0.0, 1.0);
    }
  ` });
  const shaderInfo = await module.getCompilationInfo();
  const shaderErrors = shaderInfo.messages.filter(message => message.type === 'error');
  assert(shaderErrors.length === 0, 'receiver WGSL compilation failed: ' + shaderErrors.map(message => message.message).join(' | '));
  const receiverDataLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
  ] });
  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [shadows.receiverBindGroupLayout, receiverDataLayout],
  });
  device.pushErrorScope('validation');
  const pipeline = device.createRenderPipeline({
    layout: pipelineLayout, vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const pipelineError = await device.popErrorScope();
  assert(pipelineError === null, 'receiver pipeline validation failed: ' + (pipelineError?.message ?? ''));
  const receiverGroup = shadows.receiverBindGroup;
  const receiverData = device.createBindGroup({
    layout: receiverDataLayout,
    entries: [
      { binding: 0, resource: { buffer: matrixBuffers[0]!, size: 64 } },
      { binding: 1, resource: { buffer: matrixBuffers[1]!, size: 64 } },
      { binding: 2, resource: { buffer: params, size: 32 } },
    ],
  });
  const output = device.createTexture({ size: [1, 1], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });

  const sample = async (viewDepth: number) => {
    device.queue.writeBuffer(params, 0, new Float32Array([0, 0, -viewDepth, 1, viewDepth, boundary, 10, 0.0001]));
    const frame = device.createCommandEncoder();
    const pass = frame.beginRenderPass({
      colorAttachments: [{ view: output.createView(), loadOp: 'clear', storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, receiverGroup);
    pass.setBindGroup(1, receiverData);
    pass.draw(3);
    pass.end();
    device.queue.submit([frame.finish()]);
    return readPixel(device, output);
  };
  const near = await sample(2);
  const far = await sample(7);
  assert(near[0] === 0 && near[1] === 0, 'near cascade should detect pre-near caster with CPU-fit padding; got ' + Array.from(near));
  assert(far[0] === 255 && far[1] === 255, 'far cascade should select clear map and remain lit; got ' + Array.from(far));
  assert(uncaptured.length === 0, 'uncaptured WebGPU validation error: ' + (uncaptured[0]?.message ?? ''));

  caster.destroy(); empty.destroy(); params.destroy(); output.destroy();
  for (const buffer of matrixBuffers) buffer.destroy();
  shadows.destroy();
  device.destroy();
  result.textContent = JSON.stringify({
    status: 'PASS',
    splitBoundaries: splits.boundaries,
    nearCascadeReadback: Array.from(near),
    farCascadeReadback: Array.from(far),
    paddingNdcDepth: fits[0]!.lightViewProjection[10]! * -0.5 + fits[0]!.lightViewProjection[14]!,
    note: 'Exercises reusable CSM GPU maps and WGSL selection only; no viewer integration or performance claim.',
  }, null, 2);
}
run().catch(error => { result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error)); });
