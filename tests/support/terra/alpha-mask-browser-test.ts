import { terraViewerShader } from '../../../src/terra/viewer/materials/viewer-shader.ts';
import { terraToneMapShader } from '../../../src/terra/postprocess/tone-map-shader.ts';

const resultElement = document.querySelector<HTMLPreElement>('#result');
if (!resultElement) throw new Error('Missing alpha mask test result element.');
const output = resultElement;

type MaterialCase = {
  name: string;
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  factorAlpha: number;
  textureAlpha: number;
  cutoff: number;
  expectedVisible: 'front' | 'rear' | 'mix';
};

const cases: readonly MaterialCase[] = [
  { name: 'MASK discards texture alpha below cutoff and leaves depth open', alphaMode: 'MASK', factorAlpha: 1, textureAlpha: 0.4, cutoff: 0.5, expectedVisible: 'rear' },
  { name: 'MASK keeps texture alpha above cutoff and writes depth', alphaMode: 'MASK', factorAlpha: 1, textureAlpha: 0.8, cutoff: 0.5, expectedVisible: 'front' },
  { name: 'MASK multiplies baseColorFactor alpha before comparison', alphaMode: 'MASK', factorAlpha: 0.5, textureAlpha: 0.8, cutoff: 0.5, expectedVisible: 'rear' },
  { name: 'MASK accepts alpha exactly equal to cutoff', alphaMode: 'MASK', factorAlpha: 0.5, textureAlpha: 1, cutoff: 0.5, expectedVisible: 'front' },
  { name: 'OPAQUE ignores low base alpha and still writes depth', alphaMode: 'OPAQUE', factorAlpha: 0.1, textureAlpha: 0.1, cutoff: 0.5, expectedVisible: 'front' },
  { name: 'BLEND multiplies source alpha and composites over the opaque layer', alphaMode: 'BLEND', factorAlpha: 0.5, textureAlpha: 1, cutoff: 0.5, expectedVisible: 'mix' },
];

function writeBuffer(device: GPUDevice, buffer: GPUBuffer, values: readonly number[]): void {
  device.queue.writeBuffer(buffer, 0, new Float32Array(values));
}

function makeTexture(device: GPUDevice, rgba: readonly [number, number, number, number], label: string): GPUTexture {
  const texture = device.createTexture({
    label,
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(rgba.map((value) => Math.round(value * 255))),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  return texture;
}

function identityMatrix(values: Float32Array, offset: number): void {
  values[offset] = 1;
  values[offset + 5] = 1;
  values[offset + 10] = 1;
  values[offset + 15] = 1;
}

function makeTriangle(z: number): Float32Array {
  const corners = [[-1, -1], [3, -1], [-1, 3]];
  const vertices: number[] = [];
  for (const [x, y] of corners) {
    vertices.push(x!, y!, z, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1);
  }
  return new Float32Array(vertices);
}

function materialValues(
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND',
  factorAlpha: number,
  cutoff: number,
  emissive: readonly [number, number, number],
): number[] {
  return [
    1, 1, 1, factorAlpha,
    emissive[0], emissive[1], emissive[2], 1,
    0, 1, 1, 0,
    alphaMode === 'MASK' ? 1 : alphaMode === 'BLEND' ? 2 : 0, cutoff, 0, 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
  ];
}

function halfToNumber(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function readHalfVector(bytes: Uint8Array, byteOffset: number, count: number): number[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return Array.from({ length: count }, (_, index) => halfToNumber(view.getUint16(byteOffset + index * 2, true)));
}

async function verifyHdrLinearComposite(device: GPUDevice): Promise<string[]> {
  const hdrFormat: GPUTextureFormat = 'rgba16float';
  const finalFormat: GPUTextureFormat = 'rgba8unorm';
  const hdrTexture = device.createTexture({
    label: 'HDR blend numeric test intermediate',
    size: [1, 1, 1],
    format: hdrFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  });
  const displayTexture = device.createTexture({
    label: 'HDR blend numeric test display result',
    size: [1, 1, 1],
    format: finalFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const depthTexture = device.createTexture({
    label: 'transparent depth test target',
    size: [1, 1, 1],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const hdrReadback = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const displayReadback = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const colorShader = device.createShaderModule({ code: `
struct ColorInput { rgba: vec4<f32>, depth: f32, pad0: f32, pad1: f32, pad2: f32 }
struct VertexOutput { @builtin(position) position: vec4<f32> }
@group(0) @binding(0) var<uniform> source: ColorInput;
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOutput {
  let positions = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
  var output: VertexOutput;
  output.position = vec4<f32>(positions[index], source.depth, 1.0);
  return output;
}
@fragment fn fragmentMain() -> @location(0) vec4<f32> { return source.rgba; }
` });
  const colorLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } }],
  });
  const colorPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [colorLayout] });
  const colorPipeline = device.createRenderPipeline({
    label: 'straight-alpha linear HDR numeric blend',
    layout: colorPipelineLayout,
    vertex: { module: colorShader, entryPoint: 'vertexMain' },
    fragment: {
      module: colorShader,
      entryPoint: 'fragmentMain',
      targets: [{
        format: hdrFormat,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        },
      }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
  });
  const makeColor = (rgba: readonly number[], depth: number) => {
    const buffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, new Float32Array([...rgba, depth, 0, 0, 0]));
    return { buffer, group: device.createBindGroup({ layout: colorLayout, entries: [{ binding: 0, resource: { buffer } }] }) };
  };
  const far = makeColor([0, 0, 0.8, 0.5], 0.75);
  const near = makeColor([0.6, 0, 0, 0.25], 0.25);
  const toneLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }],
  });
  const tonePipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [toneLayout] });
  const toneShader = device.createShaderModule({ code: terraToneMapShader });
  const tonePipeline = device.createRenderPipeline({
    label: 'shared Terra tone-map shader in HDR numeric test',
    layout: tonePipelineLayout,
    vertex: { module: toneShader, entryPoint: 'fullscreenVertex' },
    fragment: { module: toneShader, entryPoint: 'toneMapFragment', targets: [{ format: finalFormat }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const toneGroup = device.createBindGroup({
    layout: toneLayout,
    entries: [{ binding: 0, resource: hdrTexture.createView() }],
  });
  const background: readonly [number, number, number, number] = [0.1, 0.2, 0.3, 1];
  const results: string[] = [];
  try {
    for (const [label, order] of [
      ['far then near', [far, near]],
      ['near then far', [near, far]],
    ] as const) {
      const encoder = device.createCommandEncoder({ label: label + ' linear HDR composite' });
      const geometryPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: hdrTexture.createView(),
          clearValue: { r: background[0], g: background[1], b: background[2], a: background[3] },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: depthTexture.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'discard',
        },
      });
      geometryPass.setPipeline(colorPipeline);
      for (const layer of order) {
        geometryPass.setBindGroup(0, layer.group);
        geometryPass.draw(3);
      }
      geometryPass.end();
      const finalPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: displayTexture.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      finalPass.setPipeline(tonePipeline);
      finalPass.setBindGroup(0, toneGroup);
      finalPass.draw(3);
      finalPass.end();
      encoder.copyTextureToBuffer({ texture: hdrTexture }, { buffer: hdrReadback, bytesPerRow: 256 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
      encoder.copyTextureToBuffer({ texture: displayTexture }, { buffer: displayReadback, bytesPerRow: 256 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([hdrReadback.mapAsync(GPUMapMode.READ), displayReadback.mapAsync(GPUMapMode.READ)]);
      const hdrBytes = new Uint8Array(hdrReadback.getMappedRange()).slice();
      const displayBytes = new Uint8Array(displayReadback.getMappedRange()).slice();
      hdrReadback.unmap();
      displayReadback.unmap();
      const linear = readHalfVector(hdrBytes, 0, 4);
      const display = Array.from(displayBytes.subarray(0, 4));
      const expectedLinear = label === 'far then near'
        ? [0.1875, 0.075, 0.4125, 1]
        : [0.1125, 0.075, 0.5125, 1];
      for (let channel = 0; channel < 4; channel += 1) {
        if (Math.abs(linear[channel]! - expectedLinear[channel]!) > 0.002) {
          throw new Error(label + ': HDR linear composite mismatch; expected ' + expectedLinear + ', got ' + linear);
        }
      }
      const expectedDisplay = expectedLinear.slice(0, 3).map((value) =>
        Math.round(Math.pow(value / (value + 1), 1 / 2.2) * 255),
      );
      const twiceMapped = expectedLinear.slice(0, 3).map((value) => {
        const once = value / (value + 1);
        const twice = once / (once + 1);
        return Math.round(Math.pow(twice, 1 / 2.2) * 255);
      });
      for (let channel = 0; channel < 3; channel += 1) {
        if (Math.abs(display[channel]! - expectedDisplay[channel]!) > 2) {
          throw new Error(label + ': final display pixel mismatch; expected ' + expectedDisplay + ', got ' + display);
        }
      }
      if (label === 'far then near' && display.every((value, index) => index === 3 || Math.abs(value - twiceMapped[index]!) <= 2)) {
        throw new Error('Final pass appears to tone-map the composited radiance twice.');
      }
      results.push('PASS linear HDR ' + label + ': linear=[' + linear.slice(0, 3).map((value) => value.toFixed(4)) +
        '], display=[' + display.slice(0, 3) + '], single tone-map=' + expectedDisplay +
        ', double-map control=' + twiceMapped);
    }
  } finally {
    hdrTexture.destroy();
    displayTexture.destroy();
    depthTexture.destroy();
    hdrReadback.destroy();
    displayReadback.destroy();
    far.buffer.destroy();
    near.buffer.destroy();
  }
  return results;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const errors: string[] = [];
  device.addEventListener('uncapturederror', (event) => {
    errors.push((event as GPUUncapturedErrorEvent).error.message);
  });

  const sceneLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
    ],
  });
  const materialLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ],
  });
  const modelLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } }],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, materialLayout, modelLayout] });

  device.pushErrorScope('validation');
  const shader = device.createShaderModule({ label: 'Actual Terra viewer WGSL alpha test', code: terraViewerShader });
  const compilationPromise = shader.getCompilationInfo();
  const vertexLayout: GPUVertexBufferLayout = {
    arrayStride: 64,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
      { shaderLocation: 3, offset: 32, format: 'float32x4' },
      { shaderLocation: 4, offset: 48, format: 'float32x4' },
    ],
  };
  const pipeline = device.createRenderPipeline({
    label: 'Terra alpha-mask depth test pipeline',
    layout: pipelineLayout,
    vertex: {
      module: shader,
      entryPoint: 'vertexMain',
      buffers: [vertexLayout],
    },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const blendPipeline = device.createRenderPipeline({
    label: 'Terra BLEND viewer shader pipeline with linear straight-alpha blending',
    layout: pipelineLayout,
    vertex: {
      module: shader,
      entryPoint: 'vertexMain',
      buffers: [vertexLayout],
    },
    fragment: {
      module: shader,
      entryPoint: 'fragmentMain',
      targets: [{
        format: 'rgba16float',
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        },
      }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
  });
  const toneMapLayout = device.createBindGroupLayout({
    label: 'MASK GPU test HDR tone-map input',
    entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }],
  });
  const toneMapPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [toneMapLayout] });
  const toneMapShader = device.createShaderModule({ label: 'Terra shared final tone-map test shader', code: terraToneMapShader });
  const toneMapCompilationPromise = toneMapShader.getCompilationInfo();
  const toneMapPipeline = device.createRenderPipeline({
    label: 'Terra MASK regression final tone-map pipeline',
    layout: toneMapPipelineLayout,
    vertex: { module: toneMapShader, entryPoint: 'fullscreenVertex' },
    fragment: { module: toneMapShader, entryPoint: 'toneMapFragment', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const setupErrorPromise = device.popErrorScope();
  const [compilation, toneMapCompilation, setupError] = await Promise.all([compilationPromise, toneMapCompilationPromise, setupErrorPromise]);
  const shaderErrors = [...compilation.messages, ...toneMapCompilation.messages].filter((message) => message.type === 'error');
  if (shaderErrors.length) throw new Error(shaderErrors.map((message) => message.message).join('\n'));
  if (setupError) throw new Error('Shader/pipeline validation failed: ' + setupError.message);

  const sceneBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const diffuseShBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(diffuseShBuffer, 0, new Float32Array(40));
  const sceneValues = new Float32Array(28);
  identityMatrix(sceneValues, 0);
  sceneValues.set([0, 0, 2, 1], 16);
  sceneValues.set([0, 0, 2, 10], 20);
  sceneValues.set([0, 0, 0, 0], 24);
  writeBuffer(device, sceneBuffer, Array.from(sceneValues));
  const sceneGroup = device.createBindGroup({
    layout: sceneLayout,
    entries: [
      { binding: 0, resource: { buffer: sceneBuffer } },
      { binding: 1, resource: { buffer: diffuseShBuffer } },
    ],
  });

  const modelBuffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const modelValues = new Float32Array(36);
  identityMatrix(modelValues, 0);
  identityMatrix(modelValues, 16);
  modelValues[32] = 1;
  writeBuffer(device, modelBuffer, Array.from(modelValues));
  const modelGroup = device.createBindGroup({
    layout: modelLayout,
    entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
  });

  const sampler = device.createSampler({ magFilter: 'nearest', minFilter: 'nearest', mipmapFilter: 'nearest' });
  const metallicRoughness = makeTexture(device, [1, 1, 1, 1], 'MASK test metallic-roughness fallback');
  const normal = makeTexture(device, [0.5, 0.5, 1, 1], 'MASK test neutral normal');
  const frontVertices = device.createBuffer({
    size: makeTriangle(0.25).byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const backVertices = device.createBuffer({
    size: makeTriangle(0.75).byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  writeBuffer(device, frontVertices, Array.from(makeTriangle(0.25)));
  writeBuffer(device, backVertices, Array.from(makeTriangle(0.75)));

  const hdrColor = device.createTexture({
    size: [4, 4, 1],
    format: 'rgba16float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const color = device.createTexture({
    size: [4, 4, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const toneMapGroup = device.createBindGroup({
    layout: toneMapLayout,
    entries: [{ binding: 0, resource: hdrColor.createView() }],
  });
  const depth = device.createTexture({
    size: [4, 4, 1],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const readback = device.createBuffer({
    size: 256 * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const results: string[] = [];

  for (const sample of cases) {
    const baseColor = makeTexture(device, [1, 1, 1, sample.textureAlpha], sample.name + ' base alpha');
    const emissive = makeTexture(device, [1, 1, 1, 1], sample.name + ' white emissive map');
    const createMaterialGroup = (values: number[], label: string) => {
      const buffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label });
      writeBuffer(device, buffer, values);
      const group = device.createBindGroup({
        layout: materialLayout,
        entries: [
          { binding: 0, resource: { buffer } },
          { binding: 1, resource: baseColor.createView() },
          { binding: 2, resource: sampler },
          { binding: 3, resource: metallicRoughness.createView() },
          { binding: 4, resource: sampler },
          { binding: 5, resource: emissive.createView() },
          { binding: 6, resource: sampler },
          { binding: 7, resource: normal.createView() },
          { binding: 8, resource: sampler },
          { binding: 9, resource: normal.createView() },
          { binding: 10, resource: sampler },
        ],
      });
      return { buffer, group };
    };
    const frontMaterial = createMaterialGroup(
      materialValues(sample.alphaMode, sample.factorAlpha, sample.cutoff, [1, 0, 0]),
      sample.name + ' front mask material',
    );
    const rearMaterial = createMaterialGroup(
      materialValues('OPAQUE', 1, 0.5, [0, 1, 0]),
      sample.name + ' rear opaque material',
    );

    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: sample.name });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: hdrColor.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setBindGroup(0, sceneGroup);
    pass.setBindGroup(2, modelGroup);
    if (sample.alphaMode === 'BLEND') {
      pass.setPipeline(pipeline);
      pass.setBindGroup(1, rearMaterial.group);
      pass.setVertexBuffer(0, backVertices);
      pass.draw(3);
      pass.setPipeline(blendPipeline);
      pass.setBindGroup(1, frontMaterial.group);
      pass.setVertexBuffer(0, frontVertices);
      pass.draw(3);
    } else {
      pass.setPipeline(pipeline);
      pass.setBindGroup(1, frontMaterial.group);
      pass.setVertexBuffer(0, frontVertices);
      pass.draw(3);
      pass.setBindGroup(1, rearMaterial.group);
      pass.setVertexBuffer(0, backVertices);
      pass.draw(3);
    }
    pass.end();
    const tonePass = encoder.beginRenderPass({
      colorAttachments: [{
        view: color.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    tonePass.setPipeline(toneMapPipeline);
    tonePass.setBindGroup(0, toneMapGroup);
    tonePass.draw(3);
    tonePass.end();
    encoder.copyTextureToBuffer(
      { texture: color },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: 4 },
      { width: 4, height: 4, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    const validationPromise = device.popErrorScope();
    const validationError = await validationPromise;
    if (validationError) throw new Error(sample.name + ': ' + validationError.message);
    await device.queue.onSubmittedWorkDone();
    await readback.mapAsync(GPUMapMode.READ);
    const copy = new Uint8Array(readback.getMappedRange()).slice();
    readback.unmap();
    const offset = 2 * 256 + 2 * 4;
    const pixel = Array.from(copy.slice(offset, offset + 4));
    let visible: string;
    if (sample.expectedVisible === 'mix') {
      if (pixel[0]! < 100 || pixel[1]! < 100 || Math.abs(pixel[0]! - pixel[1]!) > 2) {
        throw new Error(sample.name + ': expected a red/green 50% composite, got pixel=' + pixel.join(','));
      }
      visible = 'mix';
    } else {
      visible = pixel[0]! > pixel[1]! ? 'front' : 'rear';
      if (visible !== sample.expectedVisible) {
        throw new Error(sample.name + ': expected ' + sample.expectedVisible + ', got ' + visible + ' pixel=' + pixel.join(','));
      }
    }
    results.push('PASS ' + sample.name + ' -> ' + visible + ' pixel=[' + pixel.join(',') + ']');

    baseColor.destroy();
    emissive.destroy();
    frontMaterial.buffer.destroy();
    rearMaterial.buffer.destroy();
  }

  results.push(...await verifyHdrLinearComposite(device));
  for (const texture of [metallicRoughness, normal, color, hdrColor, depth]) texture.destroy();
  readback.destroy();
  frontVertices.destroy();
  backVertices.destroy();
  modelBuffer.destroy();
  sceneBuffer.destroy();
  diffuseShBuffer.destroy();
  if (errors.length) throw new Error('Uncaptured GPU errors: ' + errors.join('; '));
  output.dataset.state = 'pass';
  output.textContent = 'PASS\n' + results.join('\n');
}

void run().catch((error) => {
  output.dataset.state = 'fail';
  output.textContent = 'FAIL\n' + (error instanceof Error ? error.message : String(error));
});
