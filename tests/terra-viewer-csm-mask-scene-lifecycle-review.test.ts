import assert from 'node:assert/strict';
import test from 'node:test';
import type { GltfTextureTransformDocument } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import type { ViewerCsmPreparedMaskCasters } from '../src/terra/viewer/lighting/viewer-csm-mask-casters.ts';
import {
  ViewerCsmMaskSceneLifecycle,
  type ViewerCsmMaskSceneSource,
} from '../src/terra/viewer/lighting/viewer-csm-mask-scene-lifecycle.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => { resolve = resolvePromise; });
  return { promise, resolve };
}

function emptyMaskSource(onDispose: () => void = () => {}): ViewerCsmMaskSceneSource {
  return {
    scene: {} as StaticSceneGLB,
    document: {} as GltfTextureTransformDocument,
    resolveTexture: () => ({
      view: {} as GPUTextureView,
      sampler: {} as GPUSampler,
    }),
    dispose: onDispose,
  };
}

function lifecycleWithFence(onSubmittedWorkDone: () => Promise<void>) {
  const lost = deferred<GPUDeviceLostInfo>();
  const device = {
    lost: lost.promise,
    queue: { onSubmittedWorkDone },
  } as unknown as GPUDevice;
  const lifecycle = new ViewerCsmMaskSceneLifecycle({
    device,
    lightMatrixBindGroupLayout: {} as GPUBindGroupLayout,
    prepare: () => ({ draws: [] }) as unknown as ViewerCsmPreparedMaskCasters,
  });
  return { lifecycle, lose: () => lost.resolve({ message: 'test loss', reason: 'unknown' } as GPUDeviceLostInfo) };
}

test('concurrent dispose callers all wait for the active scene queue fence and cleanup', async () => {
  const fence = deferred<void>();
  let disposed = 0;
  const { lifecycle } = lifecycleWithFence(() => fence.promise);
  assert.equal(await lifecycle.selectScene(async () => emptyMaskSource(() => { disposed += 1; })), true);

  const firstDispose = lifecycle.dispose();
  const secondDispose = lifecycle.dispose();
  let secondSettled = false;
  void secondDispose.then(() => { secondSettled = true; });

  try {
    await Promise.resolve();
    assert.equal(secondSettled, false, 'a concurrent dispose call must share the pending cleanup barrier');
    assert.equal(disposed, 0, 'the active source remains alive while queued work may still reference it');
  } finally {
    fence.resolve();
  }

  await Promise.all([firstDispose, secondDispose]);
  assert.equal(disposed, 1);
});

test('reentrant abort listeners do not orphan the nested scene request controller', async () => {
  const { lifecycle } = lifecycleWithFence(() => Promise.resolve());
  const firstLoad = deferred<ViewerCsmMaskSceneSource>();
  const nestedLoad = deferred<ViewerCsmMaskSceneSource>();
  let nestedSignal: AbortSignal | undefined;
  let nestedSelection: Promise<boolean> | undefined;
  let firstDisposed = 0;
  let nestedDisposed = 0;

  const firstSelection = lifecycle.selectScene(async (signal) => {
    signal.addEventListener('abort', () => {
      nestedSelection = lifecycle.selectScene(async (nestedAbortSignal) => {
        nestedSignal = nestedAbortSignal;
        return nestedLoad.promise;
      });
    }, { once: true });
    return firstLoad.promise;
  });

  const replacementSelection = lifecycle.selectScene(async () => emptyMaskSource());
  assert.equal(await replacementSelection, false, 'the reentrant nested generation supersedes the outer replacement');
  assert.ok(nestedSignal);
  assert.equal(nestedSignal.aborted, false);

  await lifecycle.clear();
  assert.equal(nestedSignal.aborted, true, 'clear must abort the nested current request, even when started by an abort listener');

  firstLoad.resolve(emptyMaskSource(() => { firstDisposed += 1; }));
  nestedLoad.resolve(emptyMaskSource(() => { nestedDisposed += 1; }));
  assert.equal(await firstSelection, false);
  assert.equal(await nestedSelection, false);
  assert.equal(firstDisposed, 1);
  assert.equal(nestedDisposed, 1);
  await lifecycle.dispose();
});
