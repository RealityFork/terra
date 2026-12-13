import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerCascadedShadowController,
  type ViewerCsmConfig,
  type ViewerCsmGpuResourceFactory,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { uploadViewerCsmCasters } from '../src/terra/viewer/lighting/viewer-csm-casters.ts';
import type { CascadedShadowGpuMapSet } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';

const config: ViewerCsmConfig = {
  width: 64, height: 64, cascadeCount: 2, logarithmicBlend: 0.5, lightDepthPadding: 2,
};
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3, aspect: 1, nearDistance: 0.1, farDistance: 20,
};

function mockDevice(options: { failReceiverSubmit?: boolean } = {}) {
  const events: string[] = [];
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  const device = {
    limits: {
      maxTextureDimension2D: 8192, maxUniformBufferBindingSize: 65536,
      maxSampledTexturesPerShaderStage: 16, maxSamplersPerShaderStage: 16,
      maxBindingsPerBindGroup: 1000,
    },
    lost,
    createCommandEncoder: () => ({
      finish() { events.push('receiver-finish'); return {} as GPUCommandBuffer; },
    }),
    queue: {
      onSubmittedWorkDone: async () => {},
      submit() {
        events.push('receiver-submit');
        if (options.failReceiverSubmit) throw new Error('simulated receiver submit failure');
      },
    },
  } as unknown as GPUDevice;
  return { device, events, lose: () => resolveLost({ message: 'lost', reason: 'unknown' } as GPUDeviceLostInfo) };
}

function fakeMaps(events: string[], destroyed: string[]): CascadedShadowGpuMapSet {
  return {
    width: 64, height: 64, cascadeCount: 2,
    depthViews: [{}, {}] as GPUTextureView[],
    comparisonSampler: {} as GPUSampler,
    receiverBindGroupLayout: {} as GPUBindGroupLayout,
    receiverBindGroup: {} as GPUBindGroup,
    renderCastersAndSubmit() { events.push('depth-submit'); },
    destroy() { destroyed.push('maps'); },
  } as unknown as CascadedShadowGpuMapSet;
}
const factoryFor = (events: string[], destroyed: string[]): ViewerCsmGpuResourceFactory =>
  async () => fakeMaps(events, destroyed);

test('receiver callback failure does not submit partial receiver work and controller remains disposable/reusable', async () => {
  const gpu = mockDevice();
  const destroyed: string[] = [];
  const controller = await createViewerCascadedShadowController(
    gpu.device, config, { resourceFactory: factoryFor(gpu.events, destroyed) },
  );
  controller.setEnabled(true);

  assert.throws(() => controller.submitFrame(
    camera, [0, 0, -1],
    { positions: { size: 36 } as GPUBuffer, vertexCount: 3, casterCount: 1 },
    () => { throw new Error('simulated receiver encoding failure'); },
  ), /receiver encoding failure/);
  assert.deepEqual(gpu.events, ['depth-submit']);
  assert.equal(controller.submitFrame(
    camera, [0, 0, -1],
    { positions: { size: 36 } as GPUBuffer, vertexCount: 3, casterCount: 1 },
    () => {},
  )?.casterCount, 1);
  assert.deepEqual(gpu.events, ['depth-submit', 'depth-submit', 'receiver-finish', 'receiver-submit']);
  controller.dispose();
  assert.deepEqual(destroyed, [], 'submitted maps remain live until queue work completes');
  await Promise.resolve();
  assert.deepEqual(destroyed, ['maps']);
});

test('receiver queue submit failure still releases map resources on disposal', async () => {
  const gpu = mockDevice({ failReceiverSubmit: true });
  const destroyed: string[] = [];
  const controller = await createViewerCascadedShadowController(
    gpu.device, config, { resourceFactory: factoryFor(gpu.events, destroyed) },
  );
  controller.setEnabled(true);

  assert.throws(() => controller.submitFrame(
    camera, [0, 0, -1],
    { positions: { size: 36 } as GPUBuffer, vertexCount: 3, casterCount: 1 },
    () => {},
  ), /receiver submit failure/);
  assert.deepEqual(gpu.events, ['depth-submit', 'receiver-finish', 'receiver-submit']);
  controller.dispose();
  assert.deepEqual(destroyed, [], 'depth submission still requires a queue fence');
  await Promise.resolve();
  assert.deepEqual(destroyed, ['maps']);
});

test('mapped CSM caster upload unmap failure preserves cause and destroys the candidate buffer', async () => {
  const previousUsage = globalThis.GPUBufferUsage;
  Object.assign(globalThis, { GPUBufferUsage: { VERTEX: 32 } });
  const events: string[] = [];
  let destroyed = 0;
  const buffer = {
    size: 36, usage: 32,
    getMappedRange() { events.push('map'); return new ArrayBuffer(36); },
    unmap() { events.push('unmap'); throw new Error('simulated unmap failure'); },
    destroy() { events.push('destroy'); destroyed += 1; },
  } as unknown as GPUBuffer;
  const scopes: GPUErrorFilter[] = [];
  const device = {
    limits: { maxBufferSize: 1024 },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); events.push('push:' + filter); },
    popErrorScope() { events.push('pop:' + scopes.pop()); return Promise.resolve(null); },
    createBuffer() { events.push('create'); return buffer; },
  } as unknown as GPUDevice;
  try {
    await assert.rejects(uploadViewerCsmCasters(device, {
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      vertexCount: 3, casterCount: 1, omittedMaskCount: 0, omittedBlendCount: 0, byteLength: 36,
    }), error => {
      assert.match(String(error), /simulated unmap failure/);
      assert.equal((error as Error).cause instanceof Error ? (error as Error).cause.message : '', 'simulated unmap failure');
      return true;
    });
    assert.equal(destroyed, 1);
    assert.deepEqual(events.slice(-3), ['pop:out-of-memory', 'pop:validation', 'destroy']);
  } finally {
    Object.assign(globalThis, { GPUBufferUsage: previousUsage });
  }
});
