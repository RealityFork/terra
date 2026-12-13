import assert from 'node:assert/strict';
import test from 'node:test';
import { createIorClearcoatPipeline, createIorSpecularPipeline, createIorSpecularClearcoatPipeline } from '../src/terra/renderer/static/static-renderer-extension-pipelines.ts';

test('all public default extension pipelines encode linear output to sRGB', async () => {
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { FRAGMENT: 2 } });
  const codes: string[] = [];
  const pipelines: any[] = [];
  const device = {
    limits: { maxBindGroups: 4 }, pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule(descriptor: { code: string }) {
      codes.push(descriptor.code);
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createBindGroupLayout() { return {}; }, createPipelineLayout() { return {}; },
    createRenderPipeline(descriptor: unknown) { pipelines.push(descriptor); return {}; },
  } as unknown as GPUDevice;
  const layouts = { scene: {} as GPUBindGroupLayout, model: {} as GPUBindGroupLayout };
  await createIorClearcoatPipeline(device, layouts, 'rgba8unorm');
  await createIorSpecularPipeline(device, layouts, 'rgba8unorm');
  await createIorSpecularClearcoatPipeline(device, layouts, 'rgba8unorm');
  assert.equal(codes.length, 3);
  for (const code of codes) {
    assert.match(code, /return vec4<f32>\(terraStaticLinearToSrgb\(linearColor\), outputAlpha\)/);
    assert.doesNotMatch(code, /return vec4<f32>\(linearColor, outputAlpha\)/);
  }
  assert.equal(pipelines.length, 6);
  for (const descriptor of pipelines) assert.equal(descriptor.fragment.targets[0].format, 'rgba8unorm');
});
