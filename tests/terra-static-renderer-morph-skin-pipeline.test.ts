import test from 'node:test';
import assert from 'node:assert/strict';
import { createTerraStaticMorphSkinPipeline } from '../src/terra/renderer/static/static-renderer-morph-skin-pipeline.ts';

test('PNT pipeline uses renderer SDR shader, four deformed ABI slots and no culling', async () => {
  let descriptor: GPURenderPipelineDescriptor | undefined;
  let shaderSource = '';
  const gpu: any = {
    pushErrorScope() {}, popErrorScope: async () => null,
    createShaderModule: (spec: any) => { shaderSource = spec.code; return { getCompilationInfo: async () => ({ messages: [] }) }; },
    createPipelineLayout: (spec: any) => spec,
    createRenderPipeline: (spec: GPURenderPipelineDescriptor) => { descriptor = spec; return {}; },
  };
  await createTerraStaticMorphSkinPipeline(gpu, 'rgba8unorm', { scene: {} as any, material: {} as any, model: {} as any });
  assert.match(shaderSource, /terraStaticLinearToSrgb\(linearColor\)/);
  assert.equal(descriptor!.vertex.buffers!.length, 4);
  assert.equal(descriptor!.primitive!.cullMode, 'none');
  assert.equal(descriptor!.depthStencil!.depthWriteEnabled, true);
});
test('bounded PNT pipeline preserves direct-light group and shader', async () => {
  let source = ''; let layouts: unknown[] = [];
  const gpu: any = { pushErrorScope() {}, popErrorScope: async () => null,
    createShaderModule: (spec: any) => { source = spec.code; return { getCompilationInfo: async () => ({ messages: [] }) }; },
    createPipelineLayout: (spec: any) => { layouts = spec.bindGroupLayouts; return {}; }, createRenderPipeline: () => ({}) };
  const light = {} as GPUBindGroupLayout;
  await createTerraStaticMorphSkinPipeline(gpu, 'bgra8unorm', { scene: {} as any, material: {} as any, model: {} as any, light });
  assert.equal(layouts.length, 4); assert.equal(layouts[3], light);
  assert.ok(source.includes('@group(3)'));
  assert.ok(source.includes('terraStaticLinearToSrgb(linearColor)'));
});

test('HDR PNT and bounded pipelines retain linear color and four deformed slots', async () => {
  let source = ''; let descriptor: GPURenderPipelineDescriptor | undefined;
  const gpu: any = { pushErrorScope() {}, popErrorScope: async () => null,
    createShaderModule: (spec: any) => { source = spec.code; return { getCompilationInfo: async () => ({ messages: [] }) }; },
    createPipelineLayout: () => ({}), createRenderPipeline: (spec: GPURenderPipelineDescriptor) => { descriptor = spec; return {}; } };
  for (const bounded of [false, true]) {
    await createTerraStaticMorphSkinPipeline(gpu, 'rgba16float', { scene: {} as any, material: {} as any, model: {} as any,
      ...(bounded ? { light: {} as GPUBindGroupLayout } : {}) }, true);
    assert.doesNotMatch(source, /terraStaticLinearToSrgb/);
    assert.match(source, /return vec4<f32>\(linearColor, outputAlpha\)/);
    assert.equal(descriptor!.fragment!.targets![0]!.format, 'rgba16float');
    assert.equal(descriptor!.vertex.buffers!.length, 4);
    if (bounded) assert.match(source, /@group\(3\)/);
  }
  await assert.rejects(createTerraStaticMorphSkinPipeline(gpu, 'rgba8unorm', { scene: {} as any, material: {} as any, model: {} as any }, true), /rgba16float/);
});

test('PNT pipeline reports validation failure rather than publishing', async () => {
  const gpu: any = { pushErrorScope() {}, popErrorScope: async () => ({ message: 'invalid ABI' }),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createPipelineLayout: () => ({}), createRenderPipeline: () => ({}) };
  await assert.rejects(createTerraStaticMorphSkinPipeline(gpu, 'rgba8unorm', {
    scene: {} as any, material: {} as any, model: {} as any,
  }), /invalid ABI/);
});
