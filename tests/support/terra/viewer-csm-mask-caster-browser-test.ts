import {
  packViewerCsmMaskMaterialUniforms,
  viewerCsmMaskAlphaPass,
  viewerCsmMaskShader,
  VIEWER_CSM_MASK_VERTEX_BUFFER_LAYOUT,
} from '../../../src/terra/viewer/lighting/viewer-csm-mask-casters.ts';
import type { GltfTextureTransformGpuInputs } from '../../../src/terra/gltf/materials/gltf-texture-transform.ts';

const outputElement = document.querySelector<HTMLPreElement>('#result');
if (!outputElement) throw new Error('Missing MASK caster GPU test result element.');
const output: HTMLPreElement = outputElement;

type Case = {
  readonly name: string;
  readonly texture: GPUTexture;
  readonly uv: readonly [number, number];
  readonly transform: GltfTextureTransformGpuInputs;
  readonly factorAlpha: number;
  readonly vertexAlpha: number;
  readonly cutoff: number;
  readonly sampledAlpha: number;
  readonly expectedDepth: 'written' | 'clear';
};

function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}

function identity(): GltfTextureTransformGpuInputs {
  return { offset: [0, 0], rotation: 0, scale: [1, 1], texCoord: 0 };
}

function makeTexture(
  device: GPUDevice,
  width: number,
  height: number,
  rgba: Uint8Array,
  label: string,
): GPUTexture {
  const texture = device.createTexture({
    label,
    size: [width, height, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(rgba),
    { bytesPerRow: width * 4, rowsPerImage: height },
    [width, height, 1],
  );
  return texture;
}

function vertexData(uv: readonly [number, number], alpha: number): Float32Array {
  const xy = [[-1, -1], [3, -1], [-1, 3]];
  const data = new Float32Array(3 * 6);
  for (let i = 0; i < 3; i += 1) {
    const offset = i * 6;
    data[offset] = xy[i]![0]!;
    data[offset + 1] = xy[i]![1]!;
    data[offset + 2] = 0.25;
    data[offset + 3] = uv[0];
    data[offset + 4] = uv[1];
    data[offset + 5] = alpha;
  }
  return data;
}

function maskUniform(factorAlpha: number, cutoff: number, transform: GltfTextureTransformGpuInputs): Float32Array {
  return packViewerCsmMaskMaterialUniforms({
    firstVertex: 0,
    vertexCount: 3,
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
    materialIndex: 0,
    textureIndex: 0,
    baseColorFactorAlpha: factorAlpha,
    alphaCutoff: cutoff,
    uvTransform: transform,
  });
}

async function runCase(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  lightGroup: GPUBindGroup,
  materialLayout: GPUBindGroupLayout,
  sampler: GPUSampler,
  depthTexture: GPUTexture,
  testCase: Case,
): Promise<void> {
  const vertexBuffer = device.createBuffer({
    label: testCase.name + ' interleaved caster vertices',
    size: vertexData(testCase.uv, testCase.vertexAlpha).byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const vertices = vertexData(testCase.uv, testCase.vertexAlpha);
  device.queue.writeBuffer(vertexBuffer, 0, new Uint8Array(vertices.buffer as ArrayBuffer, vertices.byteOffset, vertices.byteLength));
  const uniformBuffer = device.createBuffer({
    label: testCase.name + ' MASK material uniforms',
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const materialUniforms = maskUniform(testCase.factorAlpha, testCase.cutoff, testCase.transform);
  device.queue.writeBuffer(uniformBuffer, 0, new Uint8Array(materialUniforms.buffer as ArrayBuffer, materialUniforms.byteOffset, materialUniforms.byteLength));
  const materialGroup = device.createBindGroup({
    label: testCase.name + ' MASK material and baseColor alpha texture',
    layout: materialLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: testCase.texture.createView() },
      { binding: 2, resource: sampler },
    ],
  });

  const encoder = device.createCommandEncoder({ label: testCase.name + ' alpha-tested depth encoder' });
  const depthPass = encoder.beginRenderPass({
    label: testCase.name + ' depth-only MASK pass',
    colorAttachments: [],
    depthStencilAttachment: {
      view: depthTexture.createView(),
      depthClearValue: 1,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
    },
  });
  depthPass.setPipeline(pipeline);
  depthPass.setBindGroup(0, lightGroup);
  depthPass.setBindGroup(1, materialGroup);
  depthPass.setVertexBuffer(0, vertexBuffer);
  depthPass.draw(3);
  depthPass.end();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  vertexBuffer.destroy();
  uniformBuffer.destroy();
}
async function run(): Promise<void> {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU adapter unavailable');
    const device = await adapter.requestDevice();
    device.pushErrorScope('validation');

    const lightLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 64 } }],
    });
    const materialLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [lightLayout, materialLayout] });
    const shader = device.createShaderModule({ label: 'production MASK caster WGSL', code: viewerCsmMaskShader });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages
      .filter((message) => message.type === 'error')
      .map((message) => `line ${message.lineNum}: ${message.message}`);
    if (shaderErrors.length) throw new Error('MASK caster WGSL compilation failed: ' + shaderErrors.join('; '));

    const pipeline = device.createRenderPipeline({
      label: 'production MASK alpha-tested depth-only pipeline',
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vs', buffers: [VIEWER_CSM_MASK_VERTEX_BUFFER_LAYOUT] },
      fragment: { module: shader, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const depthReadModule = device.createShaderModule({ code: `
struct Output { @builtin(position) position: vec4<f32> };
@group(0) @binding(0) var depthInput: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) index: u32) -> Output {
  let p = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
  var o: Output;
  o.position = vec4<f32>(p[index], 0.0, 1.0);
  return o;
}
@fragment fn fs() -> @location(0) vec4<f32> {
  let d = textureLoad(depthInput, vec2<i32>(0, 0), 0);
  return vec4<f32>(d, 0.0, 0.0, 1.0);
}` });
    const depthReadBgl = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: '2d' } }],
    });
    const depthReadPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [depthReadBgl] });
    const finalReadPipeline = device.createRenderPipeline({
      layout: depthReadPipelineLayout,
      vertex: { module: depthReadModule, entryPoint: 'vs' },
      fragment: { module: depthReadModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const lightBuffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const matrix = new Float32Array(16);
    matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
    device.queue.writeBuffer(lightBuffer, 0, matrix);
    const lightGroup = device.createBindGroup({
      layout: lightLayout,
      entries: [{ binding: 0, resource: { buffer: lightBuffer } }],
    });
    const depthTexture = device.createTexture({
      label: 'MASK depth readback target',
      size: [1, 1, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const outputTexture = device.createTexture({
      label: 'MASK depth diagnostic color',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const readback = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const sampler = device.createSampler({ addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', magFilter: 'nearest', minFilter: 'nearest' });
    const transparent = makeTexture(device, 1, 1, new Uint8Array([255, 255, 255, 0]), 'transparent alpha');
    const mixed = makeTexture(device, 1, 1, new Uint8Array([255, 255, 255, 204]), '0.8 alpha');
    const transformed = makeTexture(device, 2, 2, new Uint8Array([
      255, 255, 255, 0,  255, 255, 255, 255,
      255, 255, 255, 0,  255, 255, 255, 0,
    ]), 'TEXCOORD_0 transformed alpha');

    const equalAlpha = Math.fround(Math.fround(Math.fround(204 / 255) * Math.fround(0.5)) * Math.fround(0.5));
    const cases: Case[] = [
      {
        name: 'factor × texture alpha × COLOR_0 alpha equals cutoff and writes depth',
        texture: mixed,
        uv: [0.5, 0.5],
        transform: identity(),
        factorAlpha: 0.5,
        vertexAlpha: 0.5,
        cutoff: equalAlpha,
        sampledAlpha: 204 / 255,
        expectedDepth: 'written',
      },
      {
        name: 'alpha below cutoff discards and leaves depth clear',
        texture: mixed,
        uv: [0.5, 0.5],
        transform: identity(),
        factorAlpha: 0.5,
        vertexAlpha: 0.5,
        cutoff: Math.fround(equalAlpha + 0.001),
        sampledAlpha: 204 / 255,
        expectedDepth: 'clear',
      },
      {
        name: 'KHR_texture_transform TEXCOORD_0 selects opaque texel',
        texture: transformed,
        uv: [0.25, 0.25],
        transform: { offset: [0.5, 0], rotation: 0, scale: [1, 1], texCoord: 0 },
        factorAlpha: 1,
        vertexAlpha: 1,
        cutoff: 0.5,
        sampledAlpha: 1,
        expectedDepth: 'written',
      },
      {
        name: 'transparent texel does not write depth',
        texture: transparent,
        uv: [0.5, 0.5],
        transform: identity(),
        factorAlpha: 1,
        vertexAlpha: 1,
        cutoff: 0.5,
        sampledAlpha: 0,
        expectedDepth: 'clear',
      },
    ];
    const finalReadGroup = device.createBindGroup({
      layout: depthReadBgl,
      entries: [{ binding: 0, resource: depthTexture.createView() }],
    });

    const observations: Array<{ sample: Case; depthRed: number }> = [];
    for (const sample of cases) {
      await runCase(device, pipeline, lightGroup, materialLayout, sampler, depthTexture, sample);
      const encoder = device.createCommandEncoder({ label: sample.name + ' depth probe' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: outputTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      });
      pass.setPipeline(finalReadPipeline);
      pass.setBindGroup(0, finalReadGroup);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: outputTexture },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const depthRed = new Uint8Array(readback.getMappedRange())[0]!;
      readback.unmap();
      observations.push({ sample, depthRed });
    }
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error('WebGPU validation: ' + validationError.message);
    const results = observations.map(({ sample, depthRed }) => {
      const actual = depthRed < 240 ? 'written' : 'clear';
      const expected = viewerCsmMaskAlphaPass(
        sample.factorAlpha, sample.sampledAlpha, sample.vertexAlpha, sample.cutoff,
      ) ? 'written' : 'clear';
      if (actual !== sample.expectedDepth || expected !== sample.expectedDepth) {
        throw new Error(
          `${sample.name}: sampled depth red=${depthRed}/255 (${actual}), CPU expected=${expected}, case expected=${sample.expectedDepth}`,
        );
      }
      return `PASS ${sample.name}: depth ${actual} (diagnostic red ${depthRed})`;
    });
    output.textContent = results.join('\n');
    output.dataset.status = 'pass';

    for (const texture of [transparent, mixed, transformed, depthTexture, outputTexture]) texture.destroy();
    for (const buffer of [lightBuffer, readback]) buffer.destroy();
    device.destroy();
  } catch (error) {
    output.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    output.dataset.status = 'fail';
  }
}

// Diagnostic globals are initialized in run() before each probe.
run();
