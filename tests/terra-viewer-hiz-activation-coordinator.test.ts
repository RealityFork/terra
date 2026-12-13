import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerHiZActivationCoordinator,
  type ViewerHiZActivationRequest,
} from '../src/terra/viewer/geometry/viewer-hiz-activation-coordinator.ts';
import type { ViewerHiZStaticFrameChain } from '../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function mockChain(width: number, height: number, onDispose: () => void): ViewerHiZStaticFrameChain {
  return {
    width, height, frameSlotCount: 2, totalBytes: 1024,
    depthTexture: {} as GPUTexture,
    encode: () => { throw new Error('not exercised'); },
    dispose: async () => { onDispose(); },
  };
}

function mockDevice(lost: Promise<GPUDeviceLostInfo> = new Promise(() => {})): GPUDevice {
  return { lost } as unknown as GPUDevice;
}

function request(
  sceneIdentity: object,
  device: GPUDevice,
  width: number,
  height: number,
  buildChain: ViewerHiZActivationRequest['buildChain'],
): ViewerHiZActivationRequest {
  return {
    sceneIdentity,
    device,
    gate: {
      requested: true,
      sceneReady: true,
      canvasWidth: width,
      canvasHeight: height,
      hasAnimatedNodeTransforms: false,
      hasSkinnedGeometry: false,
      hasMorphedGeometry: false,
      allVisibleMaterialsOpaque: true,
      ssaoActive: false,
      shadowsActive: false,
      drawMode: 'direct',
      clusterCullingActive: false,
      workgroupCompactionActive: false,
      lodActive: false,
      depthColorGeometryConsistent: true,
      cameraSnapshotConsistent: true,
    },
    buildChain,
  };
}

async function settle(): Promise<void> {
  await Promise.resolve();
  await new Promise<void>((resolve) => setTimeout(resolve, 0));
}

test('retire waits for superseded builders and late candidate disposal while permitting a new scene', async () => {
  const coordinator = createViewerHiZActivationCoordinator();
  const device = mockDevice();
  const first = deferred<ViewerHiZStaticFrameChain>();
  const second = deferred<ViewerHiZStaticFrameChain>();
  const disposal = deferred<void>();
  const scene = {};
  coordinator.update(request(scene, device, 320, 180, () => first.promise));
  await Promise.resolve();
  coordinator.update(request(scene, device, 640, 360, () => second.promise));
  await Promise.resolve();
  let retired = false;
  const retirement = coordinator.retire().then(() => { retired = true; });
  first.resolve({ ...mockChain(320, 180, () => {}), dispose: () => disposal.promise });
  second.resolve(mockChain(640, 360, () => {}));
  await settle();
  assert.equal(retired, false);
  coordinator.update(request({}, device, 64, 64, async () => mockChain(64, 64, () => {})));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'hiz');
  disposal.resolve();
  await retirement;
  assert.equal(coordinator.snapshot().mode, 'hiz');
  await coordinator.dispose();
});

test('resize rebuild invalidates delayed old generation and disposes its late chain instead of committing it', async () => {
  const coordinator = createViewerHiZActivationCoordinator({ maxWidth: 1024, maxHeight: 1024, maxPixels: 1024 * 1024 });
  const device = mockDevice();
  const scene = {};
  const first = deferred<ViewerHiZStaticFrameChain>();
  const second = deferred<ViewerHiZStaticFrameChain>();
  let firstSignal: AbortSignal | undefined;
  let firstDisposals = 0;
  let secondDisposals = 0;

  const initial = coordinator.update(request(scene, device, 320, 180, (_device, _w, _h, signal) => {
    firstSignal = signal;
    return first.promise;
  }));
  assert.equal(initial.mode, 'building');
  await Promise.resolve();

  const resized = coordinator.update(request(scene, device, 640, 360, () => second.promise));
  assert.equal(resized.mode, 'building');
  assert.equal(firstSignal?.aborted, true);
  assert.ok(resized.generation > initial.generation);

  first.resolve(mockChain(320, 180, () => { firstDisposals += 1; }));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'building');
  assert.equal(firstDisposals, 1);

  second.resolve(mockChain(640, 360, () => { secondDisposals += 1; }));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'hiz');
  assert.equal(coordinator.snapshot().reasons.length, 0);

  await coordinator.dispose();
  assert.equal(secondDisposals, 1);
});

test('scene change disposes the old active chain before committing the new scene chain', async () => {
  const coordinator = createViewerHiZActivationCoordinator();
  const device = mockDevice();
  const sceneA = {};
  const sceneB = {};
  let chainADisposals = 0;
  let chainBDisposals = 0;

  coordinator.update(request(sceneA, device, 512, 288, async () =>
    mockChain(512, 288, () => { chainADisposals += 1; })));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'hiz');

  const next = deferred<ViewerHiZStaticFrameChain>();
  const sceneBState = coordinator.update(request(sceneB, device, 512, 288, () => next.promise));
  assert.equal(sceneBState.mode, 'building');
  assert.equal(chainADisposals, 1);

  next.resolve(mockChain(512, 288, () => { chainBDisposals += 1; }));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'hiz');

  await coordinator.dispose();
  assert.equal(chainBDisposals, 1);
});

test('device loss aborts rebuild and any late candidate is disposed without stale activation', async () => {
  const lost = deferred<GPUDeviceLostInfo>();
  const device = mockDevice(lost.promise);
  const coordinator = createViewerHiZActivationCoordinator();
  const build = deferred<ViewerHiZStaticFrameChain>();
  let buildSignal: AbortSignal | undefined;
  let lateDisposals = 0;

  coordinator.update(request({}, device, 256, 144, (_device, _width, _height, signal) => {
    buildSignal = signal;
    return build.promise;
  }));
  assert.equal(coordinator.snapshot().mode, 'building');

  lost.resolve({ reason: 'unknown', message: 'test loss' } as GPUDeviceLostInfo);
  await settle();
  assert.equal(buildSignal?.aborted, true);
  assert.equal(coordinator.snapshot().mode, 'direct');
  assert.equal(coordinator.snapshot().reasons[0], 'chain-unavailable');

  build.resolve(mockChain(256, 144, () => { lateDisposals += 1; }));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'direct');
  assert.equal(lateDisposals, 1);
  await coordinator.dispose();
});

test('a persistent gate blocker cancels a pending build and disposes its late candidate', async () => {
  const coordinator = createViewerHiZActivationCoordinator();
  const device = mockDevice();
  const build = deferred<ViewerHiZStaticFrameChain>();
  let signal: AbortSignal | undefined;
  let lateDisposals = 0;
  const scene = {};

  coordinator.update(request(scene, device, 512, 288, (_device, _width, _height, value) => {
    signal = value;
    return build.promise;
  }));
  assert.equal(coordinator.snapshot().mode, 'building');
  await Promise.resolve();

  const baseBlockedRequest = request(scene, device, 512, 288, () => build.promise);
  const blockedRequest: ViewerHiZActivationRequest = {
    ...baseBlockedRequest,
    gate: { ...baseBlockedRequest.gate, ssaoActive: true },
  };
  assert.deepEqual(coordinator.update(blockedRequest).reasons, ['ssao-active']);
  assert.equal(coordinator.snapshot().mode, 'direct');
  assert.equal(signal?.aborted, true);

  build.resolve(mockChain(512, 288, () => { lateDisposals += 1; }));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'direct');
  assert.equal(lateDisposals, 1);
  await coordinator.dispose();
});
