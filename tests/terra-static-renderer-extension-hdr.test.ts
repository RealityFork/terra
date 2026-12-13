import test from 'node:test';
import assert from 'node:assert/strict';
import { createBoundedExtensionPipeline, createIorClearcoatPipeline, createIorSpecularPipeline,
  createIorSpecularClearcoatPipeline, type StaticExtensionPipelineInputs } from '../src/terra/renderer/static/static-renderer-extension-pipelines.ts';

test('factor-only pipelines preserve their layouts and bounded lighting in HDR and SDR', async () => {
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { VERTEX: 1, FRAGMENT: 2 } });
  const descriptors: GPURenderPipelineDescriptor[] = [], layouts: GPUBindGroupLayoutDescriptor[] = [];
  const device = {
    limits: { maxBindGroups: 4 },
    pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule(input: GPUShaderModuleDescriptor) { return { code: input.code, async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout(input: GPUBindGroupLayoutDescriptor) { layouts.push(input); return input; },
    createPipelineLayout(input: GPUPipelineLayoutDescriptor) { return input; },
    createRenderPipeline(input: GPURenderPipelineDescriptor) { descriptors.push(input); return input; },
  } as unknown as GPUDevice;
  const dummy = {} as GPUBindGroupLayout;
  const base: StaticExtensionPipelineInputs = { scene: dummy, model: dummy, directLighting: { lightLayout: dummy } };
  const cases = [
    { factory: createIorClearcoatPipeline, variant: 'ior-clearcoat' as const, key: 'iorClearcoat' as const, size: 192 },
    { factory: createIorSpecularPipeline, variant: 'ior-specular' as const, key: 'iorSpecular' as const, size: 176 },
    { factory: createIorSpecularClearcoatPipeline, variant: 'ior-specular-clearcoat' as const, key: 'iorSpecularClearcoat' as const, size: 208 },
  ];
  for (const item of cases) {
    for (const hdr of [false, true]) {
      const start = descriptors.length, layoutStart = layouts.length, format = hdr ? 'rgba16float' : 'rgba8unorm';
      const pipeline = await item.factory(device, base, format, hdr);
      assert.equal(layouts[layoutStart]!.entries[0]!.buffer!.minBindingSize, item.size);
      const inputs = { ...base, [item.key]: pipeline };
      await createBoundedExtensionPipeline(device, inputs, format, item.variant, hdr);
      const produced = descriptors.slice(start);
      assert.equal(produced.length, 4);
      assert.deepEqual(produced.map(value => value.primitive!.frontFace), ['ccw', 'cw', 'ccw', 'cw']);
      for (const descriptor of produced) {
        assert.equal(descriptor.fragment!.targets[0]!.format, format);
        assert.equal(descriptor.depthStencil!.depthWriteEnabled, true);
        const code = (descriptor.fragment!.module as GPUShaderModule & { code: string }).code;
        if (hdr) {
          assert.match(code, /return vec4<f32>\(linearColor, outputAlpha\)/);
          assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
        } else assert.match(code, /terraStaticLinearToSrgb\(linearColor\)/);
      }
      assert.match((produced[2]!.fragment!.module as GPUShaderModule & { code: string }).code, /terraPatchGiPbrDirect/);
    }
    await assert.rejects(item.factory(device, base, 'rgba8unorm', true), /rgba16float/);
    await assert.rejects(createBoundedExtensionPipeline(device, base, 'rgba8unorm', item.variant, true), /rgba16float/);
  }
});
