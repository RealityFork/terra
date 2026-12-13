import { VIEWER_VERTEX_LAYOUT } from '../../../src/terra/viewer/geometry/viewer-vertex-layout.ts';
import { terraViewerShader } from '../../../src/terra/viewer/materials/viewer-shader.ts';
import { identityMaterialUvs } from './fixtures/viewer-material.ts';
import { terraToneMapShader } from '../../../src/terra/postprocess/tone-map-shader.ts';

const statusElement = document.querySelector<HTMLPreElement>('#status');
const canvas = document.querySelector<HTMLCanvasElement>('#gpu');
if (!statusElement || !canvas) throw new Error('Normal-map GPU test page is missing its status or canvas.');
const status = statusElement;

type Resource = GPUBuffer | GPUTexture;
const resources: Resource[] = [];
function makeBuffer(device: GPUDevice, data: Float32Array, label: string): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: data.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const bytes = new Uint8Array(data.byteLength);
  bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes);
  resources.push(buffer);
  return buffer;
}
function makeTexture(device: GPUDevice, label: string, format: GPUTextureFormat, rgba: readonly number[]): GPUTexture {
  const texture = device.createTexture({
    label,
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(rgba),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  resources.push(texture);
  return texture;
}
function report(state: 'pass' | 'fail', message: string): void {
  status.dataset.state = state;
  status.textContent = message;
}

async function run(): Promise<void> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter is unavailable.');
  const device = await adapter.requestDevice();
  device.addEventListener('uncapturederror', (event) => {
    const error = (event as GPUUncapturedErrorEvent).error;
    report('fail', 'Uncaptured GPU error: ' + error.message);
  });
  const hdrFormat: GPUTextureFormat = 'rgba16float';
  const displayFormat: GPUTextureFormat = 'rgba8unorm';
  device.pushErrorScope('validation');
  try {
    const module = device.createShaderModule({ label: 'Terra actual viewer shader for normal readback', code: terraViewerShader });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('Viewer WGSL compilation failed: ' + shaderErrors.map((error) => error.message).join(' | '));
    }

    const sceneLayout = device.createBindGroupLayout({
      label: 'normal test viewer scene layout',
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 112 },
      }, {
        binding: 1,
        visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 160 },
      }],
    });
    const materialLayout = device.createBindGroupLayout({
      label: 'normal test viewer material layout',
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
      label: 'normal test viewer model layout',
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'uniform', minBindingSize: 144 },
      }],
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [sceneLayout, materialLayout, modelLayout],
    });
    const pipeline = device.createRenderPipeline({
      label: 'same-position normal-map comparison using viewer WGSL',
      layout: pipelineLayout,
      vertex: {
        module, entryPoint: 'vertexMain',
        buffers: [VIEWER_VERTEX_LAYOUT],
      },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: hdrFormat }] },
      primitive: {
        topology: 'triangle-list',
        frontFace: 'cw',
        cullMode: 'back',
      },
    });

    const toneMapLayout = device.createBindGroupLayout({
      label: 'normal test HDR tone-map input',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }],
    });
    const toneMapPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [toneMapLayout] });
    const toneMapModule = device.createShaderModule({ label: 'shared Terra final tone-map shader for normal test', code: terraToneMapShader });
    const toneMapPipeline = device.createRenderPipeline({
      label: 'normal test HDR final tone-map pass',
      layout: toneMapPipelineLayout,
      vertex: { module: toneMapModule, entryPoint: 'fullscreenVertex' },
      fragment: { module: toneMapModule, entryPoint: 'toneMapFragment', targets: [{ format: displayFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const sceneUniforms = new Float32Array(28);
    sceneUniforms[0] = 1; sceneUniforms[5] = 1; sceneUniforms[10] = 1; sceneUniforms[15] = 1;
    sceneUniforms.set([0, 0, 4, 1], 16);
    sceneUniforms.set([2, 2, 3, 100], 20);
    sceneUniforms.set([36, 36, 36, 0], 24);
    const sceneBuffer = makeBuffer(device, sceneUniforms, 'same scene and light for both draws');
    const diffuseShBuffer = makeBuffer(device, new Float32Array(40), 'diffuse IBL disabled for normal regression');
    const sceneGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: diffuseShBuffer } },
      ],
    });

    const materialUniforms = new Float32Array([
      0.9, 0.9, 0.9, 1,
      0, 0, 0, 1,
      0, 0.5, 1, 1,
      0, 0.5, 0, 1,
      ...identityMaterialUvs,
    ]);
    const materialBuffer = makeBuffer(device, materialUniforms, 'identical material factors');
    const materialSampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'nearest',
      addressModeU: 'repeat', addressModeV: 'repeat',
    });
    const baseTexture = makeTexture(device, 'viewer white sRGB base-color fallback', 'rgba8unorm-srgb', [255, 255, 255, 255]);
    const metallicRoughnessTexture = makeTexture(device, 'viewer white linear metallic-roughness fallback', 'rgba8unorm', [255, 255, 255, 255]);
    const emissiveTexture = makeTexture(device, 'viewer white sRGB emissive fallback', 'rgba8unorm-srgb', [255, 255, 255, 255]);
    const flatNormalTexture = makeTexture(device, 'neutral flat normal', 'rgba8unorm', [128, 128, 255, 255]);
    const tiltedNormalTexture = makeTexture(device, 'tilted normal aimed toward test light', 'rgba8unorm', [45, 198, 194, 255]);

    const modelUniforms = new Float32Array(36);
    modelUniforms[0] = -1;
    modelUniforms[5] = 1;
    modelUniforms[10] = 1;
    modelUniforms[15] = 1;
    modelUniforms[16] = -1;
    modelUniforms[21] = 1;
    modelUniforms[26] = 1;
    modelUniforms[31] = 1;
    modelUniforms.set([-1, 0, 0, 0], 32);
    const modelBuffer = makeBuffer(device, modelUniforms, 'same negative-scale model and inverse-transpose normal matrix');
    const modelGroup = device.createBindGroup({
      layout: modelLayout,
      entries: [{ binding: 0, resource: { buffer: modelBuffer } }],
    });

    const vertices = new Float32Array([
      -1, -1, 0, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1,
       3, -1, 0, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1,
      -1,  3, 0, 0, 0, 1, 0.5, 0.5, 1, 0, 0, 1, 1, 1, 1, 1,
    ]);
    const vertexBuffer = makeBuffer(device, vertices, 'same explicit NORMAL/TANGENT plane for both draws');
    const materialGroupFor = (normalTexture: GPUTexture): GPUBindGroup => device.createBindGroup({
      layout: materialLayout,
      entries: [
        { binding: 0, resource: { buffer: materialBuffer } },
        { binding: 1, resource: baseTexture.createView() },
        { binding: 2, resource: materialSampler },
        { binding: 3, resource: metallicRoughnessTexture.createView() },
        { binding: 4, resource: materialSampler },
        { binding: 5, resource: emissiveTexture.createView() },
        { binding: 6, resource: materialSampler },
        { binding: 7, resource: normalTexture.createView() },
        { binding: 8, resource: materialSampler },
        { binding: 9, resource: normalTexture.createView() },
        { binding: 10, resource: materialSampler },
      ],
    });

    async function renderAndRead(label: string, normalTexture: GPUTexture): Promise<readonly number[]> {
      const target = device.createTexture({
        label: label + ' linear HDR target',
        size: { width: 1, height: 1, depthOrArrayLayers: 1 },
        format: hdrFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      resources.push(target);
      const displayTarget = device.createTexture({
        label: label + ' tone-mapped display target',
        size: { width: 1, height: 1, depthOrArrayLayers: 1 },
        format: displayFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      resources.push(displayTarget);
      const toneMapGroup = device.createBindGroup({ layout: toneMapLayout, entries: [{ binding: 0, resource: target.createView() }] });
      const readback = device.createBuffer({
        label: label + ' readback',
        size: 256,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      resources.push(readback);
      const encoder = device.createCommandEncoder({ label: label + ' pass' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, sceneGroup);
      pass.setBindGroup(1, materialGroupFor(normalTexture));
      pass.setBindGroup(2, modelGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(3);
      pass.end();
      const tonePass = encoder.beginRenderPass({
        colorAttachments: [{
          view: displayTarget.createView(),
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
        { texture: displayTarget },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readback.mapAsync(GPUMapMode.READ);
      const pixel = Array.from(new Uint8Array(readback.getMappedRange()).subarray(0, 4));
      readback.unmap();
      return pixel;
    }

    const flat = await renderAndRead('flat normal same-position pixel', flatNormalTexture);
    const tilted = await renderAndRead('tilted normal same-position pixel', tiltedNormalTexture);
    const flatLuminance = flat[0]! * 0.2126 + flat[1]! * 0.7152 + flat[2]! * 0.0722;
    const tiltedLuminance = tilted[0]! * 0.2126 + tilted[1]! * 0.7152 + tilted[2]! * 0.0722;
    const delta = tiltedLuminance - flatLuminance;
    if (!(delta >= 6)) {
      throw new Error('Expected the light-facing tilted normal to brighten the same pixel by at least 6/255; flat=[' +
        flat + '], tilted=[' + tilted + '], luminance delta=' + delta.toFixed(2));
    }
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error('WebGPU validation error: ' + validationError.message);
    report('pass',
      'PASS — real viewer WGSL sampled linear normal maps at the same pixel.\\n' +
      'Negative X scale and explicit TANGENT were enabled in both passes.\\n' +
      'Flat normal RGB: [' + flat.slice(0, 3).join(', ') + ']\\n' +
      'Tilted normal RGB: [' + tilted.slice(0, 3).join(', ') + ']\\n' +
      'Luminance increase: +' + delta.toFixed(2) + '/255 (required ≥ 6/255).',
    );
    device.destroy();
  } catch (error) {
    const validationError = await device.popErrorScope();
    for (const resource of resources) {
      try {
        resource.destroy();
      } catch {}
    }
    device.destroy();
    throw new Error((error instanceof Error ? error.message : String(error)) +
      (validationError ? ' (validation: ' + validationError.message + ')' : ''));
  }
}

void run().catch((error: unknown) => {
  report('fail', 'FAIL — ' + (error instanceof Error ? error.message : String(error)));
});
