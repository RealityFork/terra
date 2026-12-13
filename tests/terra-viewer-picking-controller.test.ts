import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerPickingController } from '../src/terra/viewer/picking/viewer-picking-controller.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}

function fixture() {
  const ctx = {
    activeSceneHasSkin: false, activeSceneHasMorphTargets: false,
    viewerInverseViewProjection: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    canvas: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) },
    pickResult: { dataset: { state: 'idle' }, textContent: '' },
    drawItems: [], alphaAwarePickingToggle: { checked: true }, uploadSceneUniforms() {},
  };
  let clearCount = 0;
  let bvhCalls = 0;
  const bvh = { clear: () => { clearCount++; }, pick: () => { bvhCalls++; return { mode: 'bvh', hit: undefined }; } };
  const controller = createViewerPickingController(ctx as any, bvh as any);
  const click = () => controller.pick({ clientX: 50, clientY: 50 } as PointerEvent);
  return { ctx, controller, click, get clearCount() { return clearCount; }, get bvhCalls() { return bvhCalls; } };
}

test('late alpha-aware result is ignored after camera invalidation and scene clear disposes picker', async () => {
  const pending = deferred<any>();
  let disposed = 0;
  const f = fixture();
  f.controller.picker = { sceneGeneration: 1, pick: () => pending.promise, dispose: () => { disposed++; } } as any;
  f.click();
  f.controller.invalidate();
  pending.resolve({ state: 'miss' });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.ctx.pickResult.dataset.state, 'idle');
  f.controller.clear();
  assert.equal(disposed, 1);
  assert.equal(f.clearCount, 1);
  assert.equal(f.controller.picker, undefined);
});

test('current alpha-aware miss reaches UI while unsupported picker never falls back geometrically', async () => {
  const f = fixture();
  f.controller.picker = { sceneGeneration: 2, pick: async () => ({ state: 'miss' }), dispose() {} } as any;
  f.click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.ctx.pickResult.dataset.state, 'miss');
  f.controller.picker = undefined;
  f.click();
  assert.equal(f.ctx.pickResult.dataset.state, 'unsupported');
  assert.equal(f.bvhCalls, 0);
});

test('deformed scenes do not attempt CPU picks', () => {
  const f = fixture();
  f.ctx.activeSceneHasMorphTargets = true;
  f.click();
  assert.match(f.ctx.pickResult.textContent, /deformed morph/);
  assert.equal(f.bvhCalls, 0);
});
