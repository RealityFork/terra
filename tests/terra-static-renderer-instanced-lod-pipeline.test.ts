import assert from 'node:assert/strict';
import test from 'node:test';
import { composeStaticRendererInstancedLodShader, createStaticRendererInstancedLodPipelines } from '../src/terra/renderer/static/static-renderer-instanced-lod-pipeline.ts';
import { terraViewerShadowShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { rendererShader } from '../src/terra/renderer/static/static-renderer-extension-pipelines.ts';

test('UV1 compact pipelines retain material transforms, shared model layout and bounded light binding', async () => {
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { VERTEX: 1 } });
  const descriptors: GPURenderPipelineDescriptor[] = [];
  const device = {
    limits: { maxStorageBuffersPerShaderStage: 2, maxBindGroups: 4 },
    pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) { return { code: descriptor.code, async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout(descriptor: GPUBindGroupLayoutDescriptor) { return descriptor; },
    createPipelineLayout(descriptor: GPUPipelineLayoutDescriptor) { return descriptor; },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { descriptors.push(descriptor); return descriptor; },
  } as unknown as GPUDevice;
  const model = {} as GPUBindGroupLayout, light = {} as GPUBindGroupLayout;
  const result = await createStaticRendererInstancedLodPipelines(device, {
    format: 'rgba16float', sceneLayout: {} as GPUBindGroupLayout, materialLayout: {} as GPUBindGroupLayout,
    normalOcclusionUv: true, hdrLinear: true, lightLayout: light, sharedModelLayout: model, uv1: true,
  });
  assert.equal(result.modelLayout, model);
  assert.deepEqual(descriptors.map(value => [value.primitive!.frontFace, value.primitive!.cullMode]),
    [['ccw','back'],['cw','back'],['ccw','none'],['cw','none']]);
  for (const descriptor of descriptors) {
    assert.equal(descriptor.vertex.buffers!.length, 2);
    assert.equal(descriptor.vertex.buffers![1]!.attributes[0]!.shaderLocation, 5);
    const code = (descriptor.fragment!.module as GPUShaderModule & { code: string }).code;
    assert.match(code, /@location\(5\) uv1/);
    assert.match(code, /normalUvRow0/);
    assert.match(code, /occlusionUvRow0/);
    assert.match(code, /@group\(3\) @binding\(0\)/);
    assert.match(code, /let model = instanceModels\[modelIndex\]/);
    assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
  }
  assert.throws(() => composeStaticRendererInstancedLodShader(false, undefined, true), /UV1/);
});

test('compact LOD shader maps bounded instance indices to model records and uses winding pipelines', async () => {
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { VERTEX: 1 } });
  const shader = composeStaticRendererInstancedLodShader();
  assert.match(shader, /@builtin\(instance_index\) instanceIndex: u32/);
  assert.match(shader, /instanceIndex >= arrayLength\(&instanceMap\)/);
  assert.match(shader, /modelIndex >= arrayLength\(&instanceModels\)/);
  assert.match(shader, /let model = instanceModels\[modelIndex\]/);
  assert.match(shader, /@invariant @builtin\(position\)/);
  assert.doesNotMatch(shader, /var<uniform> model: ModelUniforms/);
  assert.doesNotMatch(shader, /normalUvRow0/);
  const transformedShader = composeStaticRendererInstancedLodShader(true);
  assert.match(transformedShader, /normalUvRow0/);
  assert.match(transformedShader, /occlusionUvRow0/);
  assert.match(transformedShader, /normalSourceUv = input.uv/);
  assert.match(transformedShader, /occlusionSourceUv = input.uv/);
  assert.match(transformedShader, /let model = instanceModels\[modelIndex\]/);
  assert.doesNotMatch(transformedShader, /@location\(5\) uv1/);
  const shadowSource = rendererShader(terraViewerShadowShader.replace('  if (material.alpha.x < 0.5) {', '  if (material.alpha.x < 1.5) {'));
  const compactShadow = composeStaticRendererInstancedLodShader(true, shadowSource);
  assert.match(compactShadow, /normalUvRow0/);
  assert.match(compactShadow, /occlusionUvRow0/);
  assert.match(compactShadow, /let model = instanceModels\[modelIndex\]/);
  assert.match(compactShadow, /@group\(3\)/);
  assert.match(compactShadow, /diffuseSh\.controls/);
  const descriptors: GPURenderPipelineDescriptor[] = [];
  const device = {
    limits: { maxStorageBuffersPerShaderStage: 2, maxBindGroups: 3 },
    pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) { return { code: descriptor.code, async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout(descriptor: GPUBindGroupLayoutDescriptor) { return descriptor; },
    createPipelineLayout(descriptor: GPUPipelineLayoutDescriptor) { return descriptor; },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { descriptors.push(descriptor); return descriptor; },
  } as unknown as GPUDevice;
  const base = {
    format: 'rgba8unorm' as const, sceneLayout: {} as GPUBindGroupLayout, materialLayout: {} as GPUBindGroupLayout,
  };
  const hdr = { ...base, format: 'rgba16float' as const, normalOcclusionUv: true, hdrLinear: true };
  await createStaticRendererInstancedLodPipelines(device, base);
  assert.equal(descriptors.length, 4);
  assert.deepEqual(descriptors.map(item => [item.primitive!.frontFace, item.primitive!.cullMode]), [
    ['ccw', 'back'], ['cw', 'back'], ['ccw', 'none'], ['cw', 'none'],
  ]);
  assert.equal(descriptors[0]!.depthStencil!.depthWriteEnabled, true);
  await createStaticRendererInstancedLodPipelines(device, { ...base, normalOcclusionUv: true });
  const transformedModule = descriptors[4]!.fragment!.module as GPUShaderModule & { code: string };
  assert.match(transformedModule.code, /normalUvRow0/);
  assert.match(transformedModule.code, /occlusionUvRow0/);
  await createStaticRendererInstancedLodPipelines(device, hdr);
  for (const descriptor of descriptors.slice(8, 12)) {
    assert.equal(descriptor.fragment!.targets[0]!.format, 'rgba16float');
    const code = (descriptor.fragment!.module as GPUShaderModule & { code: string }).code;
    assert.match(code, /return vec4<f32>\(linearColor, outputAlpha\)/);
    assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
    assert.match(code, /normalUvRow0/);
    assert.match(code, /let model = instanceModels\[modelIndex\]/);
  }
  const lightLayout = {} as GPUBindGroupLayout, modelLayout = {} as GPUBindGroupLayout;
  const boundedDevice = { ...device, limits: { maxStorageBuffersPerShaderStage: 2, maxBindGroups: 4 } } as unknown as GPUDevice;
  const bounded = await createStaticRendererInstancedLodPipelines(boundedDevice, {
    ...hdr, lightLayout, sharedModelLayout: modelLayout,
  });
  assert.equal(bounded.modelLayout, modelLayout);
  for (const descriptor of descriptors.slice(12, 16)) {
    const code = (descriptor.fragment!.module as GPUShaderModule & { code: string }).code;
    assert.match(code, /@group\(3\) @binding\(0\)/);
    assert.match(code, /normalUvRow0/);
    assert.match(code, /let model = instanceModels\[modelIndex\]/);
    assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
    const layout = descriptor.layout as GPUPipelineLayout & { bindGroupLayouts: GPUBindGroupLayout[] };
    assert.equal(layout.bindGroupLayouts[2], modelLayout);
    assert.equal(layout.bindGroupLayouts[3], lightLayout);
  }
  await assert.rejects(createStaticRendererInstancedLodPipelines(device, { ...base, lightLayout }), /bind groups/);
  await assert.rejects(createStaticRendererInstancedLodPipelines(device, { ...base, hdrLinear: true }), /rgba16float/);
  const insufficient = { ...device, limits: { maxStorageBuffersPerShaderStage: 1, maxBindGroups: 3 } } as unknown as GPUDevice;
  await assert.rejects(createStaticRendererInstancedLodPipelines(insufficient, base), /storage buffers/);
});
