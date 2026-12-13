import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerCascadedShadowController,
  type ViewerCsmConfig,
  type ViewerCsmGpuResourceFactory,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import type { CascadedShadowGpuMapSet, CascadedShadowGpuOptions } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(resolvePromise => { resolve = resolvePromise; });
  return { promise, resolve };
}

function mockDevice(fence?: Promise<void>) {
  let lostResolve!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { lostResolve = resolve; });
  return {
    device: {
      limits: {
        maxTextureDimension2D: 8192,
        maxUniformBufferBindingSize: 65536,
        maxSampledTexturesPerShaderStage: 16,
        maxSamplersPerShaderStage: 16,
        maxBindingsPerBindGroup: 1000,
      },
      lost,
      createCommandEncoder: () => ({ finish: () => ({} as GPUCommandBuffer) }),
      queue: { onSubmittedWorkDone: () => fence ?? Promise.resolve(), submit() {} },
    } as unknown as GPUDevice,
    lose() { lostResolve({ message: 'mock loss', reason: 'unknown' } as GPUDeviceLostInfo); },
  };
}

function mapSet(name: string, options: CascadedShadowGpuOptions, destroyed: string[]): CascadedShadowGpuMapSet {
  return {
    width: options.width,
    height: options.height,
    cascadeCount: options.cascadeCount,
    depthViews: Array.from({ length: options.cascadeCount }, () => ({} as GPUTextureView)),
    comparisonSampler: {} as GPUSampler,
    casterMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    receiverBindGroupLayout: {} as GPUBindGroupLayout,
    receiverBindGroup: {} as GPUBindGroup,
    renderCastersAndSubmit() {},
    destroy() { destroyed.push(name); },
  };
}

const initialConfig: ViewerCsmConfig = {
  width: 64,
  height: 64,
  cascadeCount: 2,
  logarithmicBlend: 0.45,
  lightDepthPadding: 3,
};

const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3,
  aspect: 1,
  nearDistance: 0.1,
  farDistance: 100,
};

test('controller exposes the active caster matrix layout through reconfigure and clears it on dispose', async () => {
  const gpu = mockDevice();
  const destroyed: string[] = [];
  const layouts: GPUBindGroupLayout[] = [];
  const factory: ViewerCsmGpuResourceFactory = async (_device, options) => {
    const set = mapSet('layout-' + layouts.length, options, destroyed);
    layouts.push(set.casterMatrixBindGroupLayout);
    return set;
  };
  const controller = await createViewerCascadedShadowController(gpu.device, initialConfig, { resourceFactory: factory });
  assert.equal(controller.casterMatrixBindGroupLayout, layouts[0]);
  assert.equal(await controller.reconfigure({ ...initialConfig, width: 128 }), true);
  assert.equal(controller.casterMatrixBindGroupLayout, layouts[1]);
  assert.notEqual(controller.casterMatrixBindGroupLayout, layouts[0]);
  controller.dispose();
  assert.equal(controller.casterMatrixBindGroupLayout, undefined);
});

test('resize during pending reconfigure preserves latest requested cascade settings', async () => {
  const gpu = mockDevice();
  const destroyed: string[] = [];
  const candidateA = deferred<CascadedShadowGpuMapSet>();
  const requests: CascadedShadowGpuOptions[] = [];
  let factoryCalls = 0;
  const factory: ViewerCsmGpuResourceFactory = async (_device, options) => {
    factoryCalls += 1;
    requests.push({ ...options });
    if (factoryCalls === 1) return mapSet('initial', options, destroyed);
    if (factoryCalls === 2) return candidateA.promise;
    return mapSet('latest', options, destroyed);
  };
  const controller = await createViewerCascadedShadowController(gpu.device, initialConfig, { resourceFactory: factory });

  const latestRequest = controller.reconfigure({
    ...initialConfig,
    width: 128,
    cascadeCount: 3,
    logarithmicBlend: 0.9,
    lightDepthPadding: 8,
  });
  await Promise.resolve();
  const resize = controller.resize(256, 64);
  candidateA.resolve(mapSet('stale', { width: 128, height: 64, cascadeCount: 3 }, destroyed));

  assert.equal(await latestRequest, false);
  assert.equal(await resize, true);
  assert.equal(requests.length, 3);
  assert.equal(requests[2]!.width, 256);
  assert.equal(requests[2]!.cascadeCount, 3);
  assert.equal(controller.config.width, 256);
  assert.equal(controller.config.cascadeCount, 3);
  assert.equal(controller.config.logarithmicBlend, 0.9);
  assert.equal(controller.config.lightDepthPadding, 8);
  assert.deepEqual(destroyed, ['stale', 'initial']);
  controller.dispose();
  assert.deepEqual(destroyed, ['stale', 'initial', 'latest']);
});

test('device loss while candidate maps are pending releases both active and late candidate sets', async () => {
  const gpu = mockDevice();
  const destroyed: string[] = [];
  const candidate = deferred<CascadedShadowGpuMapSet>();
  let calls = 0;
  const factory: ViewerCsmGpuResourceFactory = async (_device, options) => {
    calls += 1;
    return calls === 1 ? mapSet('active', options, destroyed) : candidate.promise;
  };
  const controller = await createViewerCascadedShadowController(gpu.device, initialConfig, { resourceFactory: factory });
  const resize = controller.resize(128, 64);
  await Promise.resolve();
  gpu.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(controller.status, 'device-lost');
  assert.deepEqual(destroyed, ['active']);

  candidate.resolve(mapSet('late-candidate', { width: 128, height: 64, cascadeCount: 2 }, destroyed));
  assert.equal(await resize, false);
  assert.equal(controller.status, 'device-lost');
  assert.deepEqual(destroyed, ['active', 'late-candidate']);
});

test('disposing the controller does not destroy the caller-owned packed caster buffer', async () => {
  const gpu = mockDevice();
  const destroyed: string[] = [];
  const factory: ViewerCsmGpuResourceFactory = async (_device, options) => mapSet('maps', options, destroyed);
  const controller = await createViewerCascadedShadowController(gpu.device, initialConfig, { resourceFactory: factory });
  controller.setEnabled(true);
  let casterDestroyCalls = 0;
  const casterBuffer = { size: 36, destroy() { casterDestroyCalls += 1; } } as GPUBuffer;
  const plan = controller.submitFrame(camera, [0, 0, -1], {
    positions: casterBuffer,
    vertexCount: 3,
    casterCount: 1,
  }, () => {});
  assert.ok(plan);
  controller.dispose();
  assert.deepEqual(destroyed, [], 'submitted maps remain live until queue work completes');
  await Promise.resolve();
  assert.deepEqual(destroyed, ['maps']);
  assert.equal(casterDestroyCalls, 0);
});

test('reentrant dispose defers map destruction until submitted receiver work completes', async () => {
  const fence = deferred<void>();
  const gpu = mockDevice(fence.promise);
  const destroyed: string[] = [];
  const factory: ViewerCsmGpuResourceFactory = async (_device, options) => mapSet('maps', options, destroyed);
  const controller = await createViewerCascadedShadowController(gpu.device, initialConfig, { resourceFactory: factory });
  controller.setEnabled(true);

  const plan = controller.submitFrame(camera, [0, 0, -1], {
    positions: { size: 36 } as GPUBuffer,
    vertexCount: 3,
    casterCount: 1,
  }, () => {
    controller.dispose();
    assert.deepEqual(destroyed, []);
  });

  assert.ok(plan);
  assert.deepEqual(destroyed, [], 'maps remain live after receiver submission until the queue fence');
  await Promise.resolve();
  assert.deepEqual(destroyed, [], 'a pending queue fence must keep maps alive');
  fence.resolve();
  await fence.promise;
  assert.deepEqual(destroyed, ['maps']);
});
