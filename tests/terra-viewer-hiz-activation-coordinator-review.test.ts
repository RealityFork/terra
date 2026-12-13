import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerHiZActivationCoordinator,
  type ViewerHiZActivationRequest,
} from '../src/terra/viewer/geometry/viewer-hiz-activation-coordinator.ts';
import type { ViewerHiZStaticFrameChain } from '../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => { resolve = resolvePromise; });
  return { promise, resolve };
}

function mockChain(width: number, height: number, dispose: () => void): ViewerHiZStaticFrameChain {
  return {
    width,
    height,
    frameSlotCount: 2,
    totalBytes: 128,
    depthTexture: {} as GPUTexture,
    encode: () => { throw new Error('not exercised'); },
    dispose: async () => { dispose(); },
  };
}

function mockDevice(lost: Promise<GPUDeviceLostInfo> = new Promise(() => {})): GPUDevice {
  return { lost } as unknown as GPUDevice;
}

function request(
  sceneIdentity: object,
  device: GPUDevice,
  buildChain: ViewerHiZActivationRequest['buildChain'],
): ViewerHiZActivationRequest {
  return {
    sceneIdentity,
    device,
    gate: {
      requested: true,
      sceneReady: true,
      canvasWidth: 320,
      canvasHeight: 180,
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

test('an already-lost device cannot reactivate a chain through a later update', async () => {
  const lost = deferred<GPUDeviceLostInfo>();
  const device = mockDevice(lost.promise);
  const coordinator = createViewerHiZActivationCoordinator();
  let buildCalls = 0;
  const lateCandidateDisposals: number[] = [];

  coordinator.update(request({}, device, async () => {
    buildCalls += 1;
    return mockChain(320, 180, () => lateCandidateDisposals.push(buildCalls));
  }));
  await settle();
  assert.equal(coordinator.snapshot().mode, 'hiz');

  lost.resolve({ reason: 'unknown', message: 'test loss' } as GPUDeviceLostInfo);
  await settle();
  assert.equal(coordinator.snapshot().mode, 'direct');

  const retry = coordinator.update(request({}, device, async () => {
    buildCalls += 1;
    return mockChain(320, 180, () => lateCandidateDisposals.push(buildCalls));
  }));
  await settle();

  assert.equal(retry.mode, 'direct');
  assert.equal(coordinator.snapshot().mode, 'direct');
  assert.equal(buildCalls, 1, 'a known-lost device must not start another chain build');
  await coordinator.dispose();
});

test('concurrent dispose callers both wait for a late candidate to be discarded', async () => {
  const coordinator = createViewerHiZActivationCoordinator();
  const device = mockDevice();
  const build = deferred<ViewerHiZStaticFrameChain>();
  let candidateDisposed = 0;

  const initial = coordinator.update(request({}, device, () => build.promise));
  assert.equal(initial.mode, 'building');
  await Promise.resolve();
  const firstDispose = coordinator.dispose();
  const secondDispose = coordinator.dispose();
  let firstSettled = false;
  let secondSettled = false;
  void firstDispose.then(() => { firstSettled = true; });
  void secondDispose.then(() => { secondSettled = true; });
  await Promise.resolve();
  assert.equal(firstSettled, false);
  assert.equal(secondSettled, false, 'all dispose callers must wait for the pending build');

  build.resolve(mockChain(320, 180, () => { candidateDisposed += 1; }));
  await Promise.all([firstDispose, secondDispose]);
  assert.equal(candidateDisposed, 1, 'late stale candidate must be disposed once before dispose resolves');
  assert.equal(firstSettled, true);
  assert.equal(secondSettled, true);
});
