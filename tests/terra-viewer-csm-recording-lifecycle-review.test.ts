import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerCascadedShadowController,
  type ViewerCsmCasterBatch,
  type ViewerCsmConfig,
  type ViewerCsmGpuResourceFactory,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import type { CascadedShadowGpuMapSet } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';

function deferred() {
  let resolve!: () => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<void>((done, fail) => { resolve = done; reject = fail; });
  return { promise, resolve, reject };
}

function setup() {
  const oldBufferUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { VERTEX: 1 },
  });
  const events: string[] = [];
  const destroyed: number[] = [];
  const fence = deferred();
  let fenceRequested = false;
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  const device = {
    limits: {
      maxTextureDimension2D: 8192,
      maxUniformBufferBindingSize: 65536,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxBindingsPerBindGroup: 1000,
    },
    lost,
    queue: {
      submit() { events.push('submit'); },
      onSubmittedWorkDone() { fenceRequested = true; return fence.promise; },
    },
    createCommandEncoder() { return { finish() { return {} as GPUCommandBuffer; } }; },
  } as unknown as GPUDevice;
  const factory: ViewerCsmGpuResourceFactory = async (_device, options) => ({
    width: options.width,
    height: options.height,
    cascadeCount: options.cascadeCount,
    depthViews: Array.from({ length: options.cascadeCount }, () => ({} as GPUTextureView)),
    comparisonSampler: {} as GPUSampler,
    receiverBindGroupLayout: {} as GPUBindGroupLayout,
    receiverBindGroup: {} as GPUBindGroup,
    encodeCasters(encoder: GPUCommandEncoder) { assert.ok(encoder); events.push('depth'); },
    renderCastersAndSubmit() { events.push('legacy-submit'); },
    destroy() { destroyed.push(1); events.push('destroy'); },
  } as unknown as CascadedShadowGpuMapSet);
  const config: ViewerCsmConfig = {
    width: 32, height: 32, cascadeCount: 2, logarithmicBlend: 0.5, lightDepthPadding: 1,
  };
  const camera: PerspectiveShadowCamera = {
    position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
    verticalFovRadians: Math.PI / 3, aspect: 1, nearDistance: 1, farDistance: 20,
  };
  const casters: ViewerCsmCasterBatch = {
    positions: { size: 36, usage: 1 } as GPUBuffer,
    vertexCount: 3,
    casterCount: 1,
  };
  const restore = () => {
    if (oldBufferUsage) Object.defineProperty(globalThis, 'GPUBufferUsage', oldBufferUsage);
    else Reflect.deleteProperty(globalThis, 'GPUBufferUsage');
  };
  return { device, factory, config, camera, casters, events, destroyed, fenceRequested: () => fenceRequested,
    resolveFence: fence.resolve, rejectFence: fence.reject, resolveLost, restore };
}

test('dispose after committing caller-submitted CSM work defers map destruction until its queue fence', async () => {
  const h = setup();
  try {
    const controller = await createViewerCascadedShadowController(h.device, h.config, { resourceFactory: h.factory });
    controller.setEnabled(true);
    const recording = controller.beginFrameRecording(h.camera, [-1, -1, -1], h.casters)!;
    const encoder = {} as GPUCommandEncoder;
    recording.encodeDepth(encoder);
    recording.encodeReceiver(encoder, () => { h.events.push('receiver'); });
    h.device.queue.submit([{} as GPUCommandBuffer]);
    recording.commit();

    controller.dispose();
    await Promise.resolve();
    assert.equal(h.destroyed.length, 0, 'committed depth maps are still in use by submitted GPU commands');
    assert.equal(h.fenceRequested(), true, 'dispose must establish a queue completion fence');
    h.resolveFence();
    for (let i = 0; i < 8 && h.destroyed.length === 0; i += 1) await Promise.resolve();
    assert.equal(h.destroyed.length, 1);
    assert.ok(h.events.indexOf('destroy') > h.events.indexOf('submit'));
  } finally {
    h.resolveFence();
    h.restore();
  }
});

test('canceling a new open recording after dispose still fences an earlier committed submission', async () => {
  const h = setup();
  try {
    const controller = await createViewerCascadedShadowController(h.device, h.config, { resourceFactory: h.factory });
    controller.setEnabled(true);
    const submitted = controller.beginFrameRecording(h.camera, [-1, -1, -1], h.casters)!;
    const encoder = {} as GPUCommandEncoder;
    submitted.encodeDepth(encoder);
    submitted.encodeReceiver(encoder, () => {});
    h.device.queue.submit([{} as GPUCommandBuffer]);
    submitted.commit();

    const open = controller.beginFrameRecording(h.camera, [-1, -1, -1], h.casters)!;
    open.encodeDepth({} as GPUCommandEncoder);
    controller.dispose();
    open.cancel();

    await Promise.resolve();
    assert.equal(h.destroyed.length, 0, 'the earlier committed frame still uses the map set');
    assert.equal(h.fenceRequested(), true);
    h.resolveFence();
    for (let i = 0; i < 8 && h.destroyed.length === 0; i += 1) await Promise.resolve();
    assert.equal(h.destroyed.length, 1);
  } finally {
    h.resolveFence();
    h.restore();
  }
});

test('dispose releases committed CSM maps after a rejected queue fence', async () => {
  const h = setup();
  try {
    const controller = await createViewerCascadedShadowController(h.device, h.config, { resourceFactory: h.factory });
    controller.setEnabled(true);
    const recording = controller.beginFrameRecording(h.camera, [-1, -1, -1], h.casters)!;
    const encoder = {} as GPUCommandEncoder;
    recording.encodeDepth(encoder);
    recording.encodeReceiver(encoder, () => {});
    h.device.queue.submit([{} as GPUCommandBuffer]);
    recording.commit();

    controller.dispose();
    await Promise.resolve();
    assert.equal(h.destroyed.length, 0, 'resources stay alive until the pending fence settles');
    h.rejectFence(new Error('mock queue fence failure'));
    for (let i = 0; i < 8 && h.destroyed.length === 0; i += 1) await Promise.resolve();
    assert.equal(h.destroyed.length, 1, 'rejected fences must still trigger best-effort cleanup');
  } finally {
    h.resolveFence();
    h.restore();
  }
});

test('dispose after legacy submitFrame also fences completed depth and receiver submissions', async () => {
  const h = setup();
  try {
    const controller = await createViewerCascadedShadowController(h.device, h.config, { resourceFactory: h.factory });
    controller.setEnabled(true);
    const plan = controller.submitFrame(h.camera, [-1, -1, -1], h.casters, () => { h.events.push('receiver'); });
    assert.ok(plan);
    controller.dispose();
    await Promise.resolve();
    assert.equal(h.destroyed.length, 0, 'legacy submitFrame leaves queued map reads in flight');
    assert.equal(h.fenceRequested(), true);
    h.resolveFence();
    for (let i = 0; i < 8 && h.destroyed.length === 0; i += 1) await Promise.resolve();
    assert.equal(h.destroyed.length, 1);
  } finally {
    h.resolveFence();
    h.restore();
  }
});
