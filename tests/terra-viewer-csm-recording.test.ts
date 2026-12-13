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

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}

function mockHarness() {
  const events: string[] = [];
  const destroyed: string[] = [];
  let lostResolve!: (value: GPUDeviceLostInfo) => void;
  let fenceResolve: (() => void) | undefined;
  let fenceRequested = false;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { lostResolve = resolve; });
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
      submit: () => events.push('submit'),
      onSubmittedWorkDone: () => new Promise<void>(resolve => { fenceRequested = true; fenceResolve = resolve; }),
      resolveFence: () => fenceResolve?.(),
    },
  } as unknown as GPUDevice;
  const factory: ViewerCsmGpuResourceFactory = async (_device, options) => {
    const id = 'maps-' + destroyed.length + '-' + events.length;
    const depthViews = Array.from({ length: options.cascadeCount }, () => ({} as GPUTextureView));
    const mapSet = {
      width: options.width,
      height: options.height,
      cascadeCount: options.cascadeCount,
      depthViews,
      comparisonSampler: {} as GPUSampler,
      receiverBindGroupLayout: {} as GPUBindGroupLayout,
      receiverBindGroup: {} as GPUBindGroup,
      encodeCasters(encoder: GPUCommandEncoder, casters: readonly { positions: GPUBuffer; vertexCount: number }[], matrices: readonly Float32Array[]) {
        assert.ok(encoder);
        assert.equal(casters.length, options.cascadeCount);
        assert.equal(matrices.length, options.cascadeCount);
        events.push('depth:' + id);
      },
      renderCastersAndSubmit() { events.push('legacy-submit:' + id); },
      destroy() { destroyed.push(id); events.push('destroy:' + id); },
    };
    return mapSet as unknown as CascadedShadowGpuMapSet;
  };
  return {
    device, factory, events, destroyed,
    lose() { lostResolve({ message: 'lost', reason: 'unknown' } as GPUDeviceLostInfo); },
    isFenceRequested() { return fenceRequested; },
    resolveFence() { fenceResolve?.(); },
  };
}

const config: ViewerCsmConfig = {
  width: 64, height: 64, cascadeCount: 2, logarithmicBlend: 0.5, lightDepthPadding: 1,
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

test('caller-owned CSM recording uses one encoder, enforces ordering, and commits once', async () => {
  const h = mockHarness();
  const controller = await createViewerCascadedShadowController(h.device, config, { resourceFactory: h.factory });
  controller.setEnabled(true);
  const recording = controller.beginFrameRecording(camera, [-1, -1, -1], casters)!;
  assert.ok(recording);
  const encoder = {} as GPUCommandEncoder;
  recording.encodeDepth(encoder);
  assert.throws(() => recording.encodeDepth(encoder), /already recorded/);
  assert.throws(() => recording.encodeReceiver({} as GPUCommandEncoder, () => {}), /one command encoder/);
  recording.encodeReceiver(encoder, passed => {
    assert.equal(passed, encoder);
    h.events.push('color');
  });
  recording.commit();
  assert.deepEqual(h.events.filter(event => event.startsWith('depth:') || event === 'color'), [
    'depth:maps-0-0', 'color',
  ]);
  const next = controller.beginFrameRecording(camera, [-1, -1, -1], casters)!;
  assert.ok(next);
  next.cancel();
  controller.dispose();
});

test('open recording excludes reentrant frames and fences map replacement until commit', async () => {
  const h = mockHarness();
  const controller = await createViewerCascadedShadowController(h.device, config, { resourceFactory: h.factory });
  controller.setEnabled(true);
  const recording = controller.beginFrameRecording(camera, [-1, -1, -1], casters)!;
  assert.equal(controller.beginFrameRecording(camera, [-1, -1, -1], casters), undefined);
  const encoder = {} as GPUCommandEncoder;
  recording.encodeDepth(encoder);
  recording.encodeReceiver(encoder, () => {});
  const reconfigured = controller.reconfigure({ ...config, width: 128 });
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(h.destroyed.length, 0);
  recording.commit();
  for (let i = 0; i < 10 && !h.isFenceRequested(); i += 1) await Promise.resolve();
  assert.equal(h.isFenceRequested(), true);
  h.resolveFence();
  assert.equal(await reconfigured, true);
  assert.equal(h.destroyed.length, 1);
  controller.dispose();
});

test('cancel and callback failure release the lease without submitting caller work', async () => {
  const h = mockHarness();
  const controller = await createViewerCascadedShadowController(h.device, config, { resourceFactory: h.factory });
  controller.setEnabled(true);
  const cancelled = controller.beginFrameRecording(camera, [-1, -1, -1], casters)!;
  cancelled.encodeDepth({} as GPUCommandEncoder);
  cancelled.cancel();
  const failed = controller.beginFrameRecording(camera, [-1, -1, -1], casters)!;
  const encoder = {} as GPUCommandEncoder;
  failed.encodeDepth(encoder);
  assert.throws(() => failed.encodeReceiver(encoder, () => { throw new Error('receiver fault'); }), /receiver fault/);
  failed.cancel();
  const next = controller.beginFrameRecording(camera, [-1, -1, -1], casters)!;
  assert.ok(next);
  next.cancel();
  controller.dispose();
});

test('dispose retains active map resources until caller cancels an unsubmitted recording', async () => {
  const h = mockHarness();
  const controller = await createViewerCascadedShadowController(h.device, config, { resourceFactory: h.factory });
  controller.setEnabled(true);
  const recording = controller.beginFrameRecording(camera, [-1, -1, -1], casters)!;
  controller.dispose();
  assert.equal(h.destroyed.length, 0);
  recording.cancel();
  assert.equal(h.destroyed.length, 1);
});
