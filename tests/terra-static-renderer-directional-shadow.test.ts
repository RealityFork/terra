import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraStaticDirectionalShadowResources } from '../src/terra/renderer/static/static-renderer-directional-shadow.ts';

test('directional shadow receiver and compact variants keep linear HDR or legacy SDR', async () => {
  Object.assign(globalThis, { GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 }, GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 } });
  const pipelines: GPURenderPipelineDescriptor[] = [];
  const device = {
    limits: { maxTextureDimension2D: 4096, maxUniformBufferBindingSize: 65536 },
    pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule(input: GPUShaderModuleDescriptor) { return { code: input.code, async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout() { return {}; }, createPipelineLayout() { return {}; }, createBindGroup() { return {}; },
    createRenderPipeline(input: GPURenderPipelineDescriptor) { pipelines.push(input); return {}; },
    createBuffer() { return { destroy() {} }; }, createTexture() { return { createView() { return {}; }, destroy() {} }; },
    createSampler() { return {}; },
  } as unknown as GPUDevice;
  const inputs = { sceneBuffer: {} as GPUBuffer, sceneBytes: 112, shBuffer: {} as GPUBuffer, shBytes: 160,
    materialLayout: {} as GPUBindGroupLayout, modelLayout: {} as GPUBindGroupLayout, compactModelLayout: {} as GPUBindGroupLayout,
    normalOcclusionUv: true, receiverPlanePcf: true };
  await assert.rejects(createTerraStaticDirectionalShadowResources(device, 'rgba8unorm', 64, { ...inputs, hdrLinear: true }), /rgba16float/);
  for (const hdr of [false, true]) {
    pipelines.length = 0;
    const result = await createTerraStaticDirectionalShadowResources(device, hdr ? 'rgba16float' : 'rgba8unorm', 64,
      { ...inputs, hdrLinear: hdr });
    const receiver = pipelines.filter(pipeline => pipeline.label?.startsWith('Terra static directional shadow receiver'));
    assert.equal(receiver.length, 8);
    assert.deepEqual(receiver.map(pipeline => [pipeline.primitive!.frontFace, pipeline.primitive!.cullMode]), [
      ['ccw','back'], ['cw','back'], ['ccw','none'], ['cw','none'],
      ['ccw','back'], ['cw','back'], ['ccw','none'], ['cw','none'],
    ]);
    for (const pipeline of receiver) {
      assert.equal(pipeline.fragment!.targets[0]!.format, hdr ? 'rgba16float' : 'rgba8unorm');
      const code = (pipeline.fragment!.module as GPUShaderModule & { code: string }).code;
      assert.equal(code.includes('terraStaticLinearToSrgb(linearColor)'), !hdr);
      assert.equal(code.includes('return vec4<f32>(linearColor, outputAlpha);'), hdr);
      assert.match(code, /terraReceiverPlaneShadow/);
      assert.match(code, /normalUvRow0/);
      assert.match(code, /diffuseSh\.controls/);
    }
    assert.match((receiver[4]!.vertex.module as GPUShaderModule & { code: string }).code, /instanceModels/);
    result.destroy();
    pipelines.length = 0;
    const uv1 = await createTerraStaticDirectionalShadowResources(device, hdr ? 'rgba16float' : 'rgba8unorm', 64,
      { ...inputs, hdrLinear: hdr, uv1: true });
    assert.equal(uv1.uv1Pipelines?.length, 4);
    assert.equal(uv1.uv1CompactPipelines?.length, 4);
    const uv1Variants = pipelines.filter(pipeline => pipeline.label?.startsWith('Terra static directional shadow receiver')).slice(8);
    assert.equal(uv1Variants.length, 8);
    assert.deepEqual(uv1Variants.map(pipeline => [pipeline.primitive!.frontFace, pipeline.primitive!.cullMode]), [
      ['ccw','back'], ['cw','back'], ['ccw','none'], ['cw','none'],
      ['ccw','back'], ['cw','back'], ['ccw','none'], ['cw','none'],
    ]);
    for (const pipeline of uv1Variants) {
      assert.equal(pipeline.vertex.buffers!.length, 2);
      assert.equal(pipeline.vertex.buffers![1]!.attributes[0]!.shaderLocation, 5);
      const code = (pipeline.fragment!.module as GPUShaderModule & { code: string }).code;
      assert.match(code, /@location\(5\) uv1/);
      assert.match(code, /terraReceiverPlaneShadow/);
      assert.match(code, /normalUvRow0/);
      assert.match(code, /occlusionUvRow0/);
      assert.match(code, /diffuseSh\.controls/);
      assert.equal(code.includes('terraStaticLinearToSrgb(linearColor)'), !hdr);
    }
    assert.match((uv1Variants[4]!.vertex.module as GPUShaderModule & { code: string }).code, /instanceModels/);
    uv1.destroy();
  }
});
