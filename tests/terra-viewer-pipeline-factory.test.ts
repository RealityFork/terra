import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerPipelineFactory } from '../src/terra/viewer/viewer-pipeline-factory.ts';

test('pipeline factory uses current layouts and preserves mirrored and transparent render state', async () => {
  const oldLayout = {}, currentLayout = {};
  let layouts: any = { sceneBindGroup: {}, materialLayout: {}, modelLayout: {}, pipelineLayout: oldLayout };
  let releaseCompilation!: (value: any) => void;
  const compilation = new Promise<any>(resolve => { releaseCompilation = resolve; });
  let descriptor: any;
  const calls: string[] = [];
  const device: any = {
    createShaderModule() { return { getCompilationInfo: () => compilation }; },
    pushErrorScope(scope: string) { calls.push('push:' + scope); },
    createRenderPipeline(value: any) { descriptor = value; return {}; },
    async popErrorScope() { calls.push('pop'); return null; },
  };
  const factory = createViewerPipelineFactory(() => layouts);
  const pending = factory.createPipeline(device, 'rgba16float', false, true, true);
  layouts = { ...layouts, pipelineLayout: currentLayout };
  releaseCompilation({ messages: [] });
  await pending;
  assert.equal(descriptor.layout, currentLayout);
  assert.equal(descriptor.primitive.frontFace, 'cw');
  assert.equal(descriptor.primitive.cullMode, 'back');
  assert.equal(descriptor.depthStencil.depthWriteEnabled, false);
  assert.equal(descriptor.fragment.targets[0].blend.color.srcFactor, 'src-alpha');
  assert.deepEqual(calls, ['push:validation', 'pop']);
});

test('audited opaque PBR marks clip position invariant and preserves depth transform order', async () => {
  let shader = '';
  const device: any = {
    createShaderModule(descriptor: any) {
      shader = descriptor.code;
      return { getCompilationInfo: async () => ({ messages: [] }) };
    },
    pushErrorScope() {}, createRenderPipeline() { return {}; }, async popErrorScope() { return null; },
  };
  const layouts: any = { sceneBindGroup: {}, materialLayout: {}, modelLayout: {}, pipelineLayout: {} };
  const factory = createViewerPipelineFactory(() => layouts);
  await factory.createPipeline(device, 'rgba16float', false, false);
  assert.match(shader, /@invariant @builtin\(position\) clipPosition/);
  assert.ok(shader.includes('let worldPosition = model.model * vec4<f32>(input.position, 1.0);'));
  assert.ok(shader.includes('output.clipPosition = scene.viewProjection * worldPosition;'));
});

test('pipeline factory rejects incompatible skin/CSM combinations before GPU allocation', async () => {
  let allocations = 0;
  const factory = createViewerPipelineFactory(() => ({}));
  const device: any = { createShaderModule() { allocations += 1; } };
  await assert.rejects(factory.createPipeline(device, 'rgba16float', false, false,
    false, false, false, false, true, true), /validated morph\+skin PNT/);
  await assert.rejects(factory.createPipeline(device, 'rgba16float', false, false,
    false, false, false, true, false, true), /direct-only/);
  assert.equal(allocations, 0);
});
