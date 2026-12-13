import { createDirectionalShadowMap, directionalShadowPcfWgsl } from '../../../src/terra/lighting/shadows/directional-shadow.ts';
import { packWorldShadowCasters } from '../../../src/terra/viewer/lighting/viewer-shadow.ts';
import { terraViewerShader, terraViewerShadowShader, terraViewerSsaoShader, terraViewerShadowSsaoShader } from '../../../src/terra/viewer/materials/viewer-shader.ts';
import { createViewerPbrPipelineLayouts } from '../../../src/terra/viewer/viewer-pipeline-layouts.ts';
import { createTerraViewerSsaoLayouts } from '../../../src/terra/postprocess/ssao-viewer-layouts.ts';

const status = document.querySelector<HTMLPreElement>('#status')!;
function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}

async function readRed(device: GPUDevice, texture: GPUTexture): Promise<number> {
  const buffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange())[0]!;
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}

async function testViewerShaderModes(
  device: GPUDevice,
  shadow: Awaited<ReturnType<typeof createDirectionalShadowMap>>,
): Promise<[number, number]> {
  const writeFloats = (buffer: GPUBuffer, values: ArrayLike<number>) => {
    const data = new ArrayBuffer(values.length * 4);
    new Float32Array(data).set(Array.from(values));
    device.queue.writeBuffer(buffer, 0, data);
  };
  const scene = new Float32Array(28);
  scene.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0);
  scene.set([0, 0, 3, 1], 16);
  scene.set([0, 0, 2, 20], 20);
  scene.set([40, 40, 40, 0], 24);
  const sh = new Float32Array(40);
  const directional = new Float32Array(24);
  directional.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0);
  directional.set([0, 0, 1, 0], 16);
  directional.set([4, 3.76, 3.44, 0], 20);
  const material = new Float32Array(40);
  material.set([1, 1, 1, 1], 0);
  material.set([0, 0, 0, 0], 4);
  material.set([0, 1, 1, 1], 8);
  material.set([0, 0.5, 0, 0], 12);
  material.set([1, 0, 0, 0], 16);
  material.set([0, 1, 0, 0], 20);
  material.set([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0], 24);
  const model = new Float32Array(36);
  model.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 0);
  model.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 16);
  model.set([1, 0, 0, 0], 32);
  const vertices = new Float32Array([
    -1, -1, 0.5, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1,
     3, -1, 0.5, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1,
    -1,  3, 0.5, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1,
  ]);
  const makeBuffer = (label: string, size: number, usage: GPUBufferUsageFlags, values?: ArrayLike<number>) => {
    const buffer = device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
    if (values) writeFloats(buffer, values);
    return buffer;
  };
  const sceneBuffer = makeBuffer('viewer fixture scene', 112, GPUBufferUsage.UNIFORM, scene);
  const shBuffer = makeBuffer('viewer fixture SH', 160, GPUBufferUsage.UNIFORM, sh);
  const directionalBuffer = makeBuffer('viewer fixture shadow light', 96, GPUBufferUsage.UNIFORM, directional);
  const materialBuffer = makeBuffer('viewer fixture material', 160, GPUBufferUsage.UNIFORM, material);
  const modelBuffer = makeBuffer('viewer fixture model', 144, GPUBufferUsage.UNIFORM, model);
  const vertexBuffer = makeBuffer('viewer fixture production vertex stride', vertices.byteLength, GPUBufferUsage.VERTEX, vertices);
  const textureBytes = new ArrayBuffer(4);
  new Uint8Array(textureBytes).fill(255);
  const texture = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture }, textureBytes, { bytesPerRow: 4 }, [1, 1, 1]);
  const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  const output = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const depth = device.createTexture({ size: [1, 1], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const empty = device.createBuffer({ size: 12, usage: GPUBufferUsage.VERTEX });
  const layouts = createViewerPbrPipelineLayouts(device, {
    sceneUniformBytes: 112,
    diffuseShUniformBytes: 160,
    shadowUniformBytes: 96,
    materialUniformBytes: 160,
    modelUniformBytes: 144,
  });
  const ssaoLayouts = createTerraViewerSsaoLayouts(device, layouts);

  async function compileSsaoPipeline(shader: string, layout: GPUPipelineLayout, label: string): Promise<void> {
    const module = device.createShaderModule({ label, code: shader });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === 'error');
    assert(errors.length === 0, label + ': ' + errors.map((message) => message.message).join('; '));
    device.pushErrorScope('validation');
    device.createRenderPipeline({
      label,
      layout,
      vertex: {
        module, entryPoint: 'vertexMain',
        buffers: [{ arrayStride: 64, attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
          { shaderLocation: 3, offset: 32, format: 'float32x4' },
          { shaderLocation: 4, offset: 48, format: 'float32x4' },
        ] }],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const validationError = await device.popErrorScope();
    assert(!validationError, label + ': ' + (validationError?.message ?? 'pipeline validation failed'));
  }

  async function draw(shader: string, enabled: boolean): Promise<number> {
    const module = device.createShaderModule({ code: shader });
    const info = await module.getCompilationInfo();
    assert(!info.messages.some((message) => message.type === 'error'), info.messages.map((message) => message.message).join('; '));
    const pipeline = device.createRenderPipeline({
      layout: enabled ? layouts.shadowPipeline : layouts.directPipeline,
      vertex: {
        module, entryPoint: 'vertexMain',
        buffers: [{ arrayStride: 64, attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
          { shaderLocation: 3, offset: 32, format: 'float32x4' },
          { shaderLocation: 4, offset: 48, format: 'float32x4' },
        ] }],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const entries0: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: sceneBuffer } },
      { binding: 1, resource: { buffer: shBuffer } },
      { binding: 2, resource: { buffer: directionalBuffer } },
    ];
    const group0 = device.createBindGroup({ layout: layouts.scene, entries: entries0 });
    const group1 = device.createBindGroup({
      layout: layouts.material,
      entries: [
        { binding: 0, resource: { buffer: materialBuffer } },
        { binding: 1, resource: texture.createView() }, { binding: 2, resource: sampler },
        { binding: 3, resource: texture.createView() }, { binding: 4, resource: sampler },
        { binding: 5, resource: texture.createView() }, { binding: 6, resource: sampler },
        { binding: 7, resource: texture.createView() }, { binding: 8, resource: sampler },
        { binding: 9, resource: texture.createView() }, { binding: 10, resource: sampler },
      ],
    });
    const group2 = device.createBindGroup({ layout: layouts.model, entries: [{ binding: 0, resource: { buffer: modelBuffer } }] });
    const group3 = enabled ? device.createBindGroup({
      layout: layouts.shadowMap,
      entries: [{ binding: 0, resource: shadow.depthView }, { binding: 1, resource: shadow.comparisonSampler }],
    }) : undefined;
    const encoder = device.createCommandEncoder();
    if (enabled) shadow.encodeCasters(encoder, empty, 0, new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: output.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group0); pass.setBindGroup(1, group1); pass.setBindGroup(2, group2);
    if (group3) pass.setBindGroup(3, group3);
    pass.setVertexBuffer(0, vertexBuffer); pass.draw(3); pass.end();
    device.queue.submit([encoder.finish()]);
    return await readRed(device, output);
  }

  try {
    const defaultOff = await draw(terraViewerShader, false);
    const enabled = await draw(terraViewerShadowShader, true);
    await compileSsaoPipeline(terraViewerSsaoShader, ssaoLayouts.direct, 'viewer SSAO direct pipeline');
    await compileSsaoPipeline(terraViewerShadowSsaoShader, ssaoLayouts.shadowed, 'viewer SSAO shadow pipeline');
    assert(defaultOff > 0, `default-off production viewer shader produced no light: ${defaultOff}`);
    assert(enabled > 0, `enabled production directional shader produced no light: ${enabled}`);
    return [defaultOff, enabled];
  } finally {
    sceneBuffer.destroy(); shBuffer.destroy(); directionalBuffer.destroy(); materialBuffer.destroy(); modelBuffer.destroy();
    vertexBuffer.destroy(); texture.destroy(); output.destroy(); depth.destroy(); empty.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const shadow = await createDirectionalShadowMap(device, { width: 32, height: 32, depthBias: 0 });
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const casterPacked = packWorldShadowCasters([{
    positions: new Float32Array([-1, -1, 0.399, 3, -1, 0.399, -1, 3, 0.399]),
    indices: new Uint32Array([0, 1, 2]),
    worldMatrix: identity,
  }])[0]!;
  const casterBuffer = device.createBuffer({ size: casterPacked.positions.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const casterUpload = new ArrayBuffer(casterPacked.positions.byteLength);
  new Float32Array(casterUpload).set(casterPacked.positions);
  device.queue.writeBuffer(casterBuffer, 0, casterUpload);
  const emptyBuffer = device.createBuffer({ size: 12, usage: GPUBufferUsage.VERTEX });
  const receiverBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const output = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });

  const module = device.createShaderModule({ code: `
    struct Out { @builtin(position) position: vec4<f32> };
    struct Receiver { clip: vec4<f32>, controls: vec4<f32> };
    @group(0) @binding(2) var<uniform> receiver: Receiver;
    @vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
      let points = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
      var out: Out; out.position = vec4<f32>(points[index], 0.0, 1.0); return out;
    }
    ${directionalShadowPcfWgsl}
    @fragment fn fs() -> @location(0) vec4<f32> {
      return vec4<f32>(terraDirectionalShadow(receiver.clip, receiver.controls.x), 0.0, 0.0, 1.0);
    }
  ` });
  const compilation = await module.getCompilationInfo();
  const compileErrors = compilation.messages.filter((message) => message.type === 'error');
  assert(compileErrors.length === 0, compileErrors.map((message) => message.message).join('; '));
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: shadow.depthView },
      { binding: 1, resource: shadow.comparisonSampler },
      { binding: 2, resource: { buffer: receiverBuffer, size: 32 } },
    ],
  });

  async function render(name: string, blocker: boolean, clip: readonly [number, number, number, number], bias: number): Promise<number> {
    device.queue.writeBuffer(receiverBuffer, 0, new Float32Array([...clip, bias, 0, 0, 0]));
    const encoder = device.createCommandEncoder({ label: 'Terra viewer directional shadow fixture' });
    shadow.encodeCasters(encoder, blocker ? casterBuffer : emptyBuffer, blocker ? casterPacked.vertexCount : 0, identity);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: output.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
    return await readRed(device, output);
  }

  const noBlocker = await render('no blocker', false, [0.03125, -0.03125, 0.4, 1], 0);
  const blocked = await render('blocked', true, [0.03125, -0.03125, 0.4, 1], 0);
  const biasLit = await render('bias', true, [0.03125, -0.03125, 0.4, 1], 0.002);
  const outsideLit = await render('out of map', true, [2, 0, 0.4, 1], 0);
  assert(noBlocker === 255, `expected no-blocker 255, received ${noBlocker}`);
  assert(blocked === 0, `expected blocked 0, received ${blocked}`);
  assert(biasLit === 255, `expected receiver bias to lift visibility to 255, received ${biasLit}`);
  assert(outsideLit === 255, `expected out-of-map lit 255, received ${outsideLit}`);
  const [defaultOff, enabled] = await testViewerShaderModes(device, shadow);
  status.dataset.state = 'pass';
  status.textContent = `PASS: noBlocker ${noBlocker}, blocked ${blocked}, bias ${biasLit}, outOfMap ${outsideLit}.\\nViewer production shaders: defaultOff red ${defaultOff}, enabled directional red ${enabled}.\\nSSAO direct group3 binding0 and shadowed group3 bindings0-2 production variants compiled.\\nCaster vertices: ${casterPacked.vertexCount}; uses viewer world caster packer + production directional PCF WGSL.`;
  shadow.destroy();
  casterBuffer.destroy();
  emptyBuffer.destroy();
  receiverBuffer.destroy();
  output.destroy();
  device.destroy();
}

void run().catch((error: unknown) => {
  status.dataset.state = 'fail';
  status.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
});
