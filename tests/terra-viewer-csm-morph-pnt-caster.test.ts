import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerCsmMorphPntCasterPipeline } from '../src/terra/viewer/lighting/viewer-csm-morph-pnt-caster.ts';

function mockDevice() {
  const events: string[] = [];
  let descriptor: Record<string, unknown> | undefined;
  const pipeline = {} as GPURenderPipeline;
  const device = {
    pushErrorScope: (filter: string) => { events.push('push:' + filter); },
    popErrorScope: async () => { events.push('pop'); return null; },
    createShaderModule: () => ({
      getCompilationInfo: async () => ({ messages: [] }),
    }),
    createPipelineLayout: (value: Record<string, unknown>) => {
      events.push('layout');
      return value as unknown as GPUPipelineLayout;
    },
    createRenderPipeline: (value: Record<string, unknown>) => {
      descriptor = value;
      events.push('pipeline');
      return pipeline;
    },
  } as unknown as GPUDevice;
  return { device, events, pipeline, get descriptor() { return descriptor; } };
}

test('CSM PNT caster pipeline uses the active matching depth bias and one matrix/model layout', async () => {
  const mock = mockDevice();
  const lightLayout = {} as GPUBindGroupLayout;
  const modelLayout = {} as GPUBindGroupLayout;
  const pipeline = await createViewerCsmMorphPntCasterPipeline(
    mock.device,
    lightLayout,
    modelLayout,
    { depthBias: 2, depthBiasSlopeScale: 1.5 },
  );

  assert.equal(pipeline, mock.pipeline);
  assert.deepEqual(mock.events, ['push:out-of-memory', 'push:validation', 'layout', 'pipeline', 'pop', 'pop']);
  const descriptor = mock.descriptor!;
  const layout = descriptor.layout as { bindGroupLayouts: GPUBindGroupLayout[] };
  assert.deepEqual(layout.bindGroupLayouts, [lightLayout, modelLayout]);
  const vertex = descriptor.vertex as { buffers: Array<{ arrayStride: number; attributes: Array<{ shaderLocation: number; format: string }> }> };
  assert.deepEqual(vertex.buffers, [{
    arrayStride: 16,
    attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
  }]);
  assert.deepEqual(descriptor.depthStencil, {
    format: 'depth32float',
    depthWriteEnabled: true,
    depthCompare: 'less',
    depthBias: 2,
    depthBiasSlopeScale: 1.5,
  });
});

test('invalid CSM depth bias fails before allocating pipeline resources', async () => {
  const mock = mockDevice();
  await assert.rejects(
    createViewerCsmMorphPntCasterPipeline(
      mock.device,
      {} as GPUBindGroupLayout,
      {} as GPUBindGroupLayout,
      { depthBias: 0.5, depthBiasSlopeScale: 1 },
    ),
    /depth bias must be an integer/,
  );
  assert.deepEqual(mock.events, []);
});
