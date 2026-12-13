import assert from 'node:assert/strict';
import test from 'node:test';
import { composeStaticRendererCompactLodGiShader, createTerraCompactLodGiPipelines } from '../src/terra/renderer/static/static-renderer-compact-lod-gi-pipeline.ts';

test('compact GI shader resolves bounded original-instance sample bases and preserves HDR/SDR', async () => {
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { VERTEX: 1 } });
  const descriptors: GPURenderPipelineDescriptor[] = [];
  const device = {
    limits: { maxStorageBuffersPerShaderStage: 3, maxBindGroups: 4 },
    pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) { return { code: descriptor.code, async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout(descriptor: GPUBindGroupLayoutDescriptor) { return descriptor; },
    createPipelineLayout(descriptor: GPUPipelineLayoutDescriptor) { return descriptor; },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { descriptors.push(descriptor); return descriptor; },
  } as unknown as GPUDevice;
  for (const hdr of [false, true]) {
    const code = composeStaticRendererCompactLodGiShader(hdr);
    assert.match(code, /let modelIndex = instanceMap\[instanceIndex\]/);
    assert.match(code, /modelIndex >= arrayLength\(&instanceGiBases\)/);
    assert.match(code, /let giBase = instanceGiBases\[modelIndex\]/);
    assert.match(code, /input.patchIndex >= 128u - giBase/);
    assert.match(code, /input.patchIndex < arrayLength\(&terraPatchGiSurface\)/);
    assert.match(code, /@location\(6\) @interpolate\(flat\) patchIndex/);
    assert.match(code, /@group\(3\) @binding\(1\)/);
    if (hdr) assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
    const format = hdr ? 'rgba16float' : 'rgba8unorm';
    const gi = {} as GPUBindGroupLayout;
    const result = await createTerraCompactLodGiPipelines(device, format, {} as GPUBindGroupLayout, {} as GPUBindGroupLayout, gi, hdr);
    const entries = (result.modelLayout as unknown as GPUBindGroupLayoutDescriptor).entries;
    assert.deepEqual(entries.map(entry => entry.binding), [0, 1, 2]);
    for (const descriptor of descriptors.slice(-2)) {
      assert.equal(descriptor.vertex.buffers![1]!.attributes[0]!.shaderLocation, 5);
      assert.equal((descriptor.layout as unknown as GPUPipelineLayoutDescriptor).bindGroupLayouts[3], gi);
      assert.equal(descriptor.fragment!.targets[0]!.format, format);
    }
  }
  assert.deepEqual(descriptors.map(item => [item.primitive!.frontFace, item.primitive!.cullMode]),
    [['ccw','back'],['cw','back'],['ccw','back'],['cw','back']]);
  await assert.rejects(createTerraCompactLodGiPipelines(device, 'rgba8unorm', {} as GPUBindGroupLayout, {} as GPUBindGroupLayout, {} as GPUBindGroupLayout, true), /rgba16float/);
  const insufficient = { ...device, limits: { maxStorageBuffersPerShaderStage: 2, maxBindGroups: 4 } } as GPUDevice;
  await assert.rejects(createTerraCompactLodGiPipelines(insufficient, 'rgba8unorm', {} as GPUBindGroupLayout, {} as GPUBindGroupLayout, {} as GPUBindGroupLayout, false), /storage buffers/);
});
