import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerCsmSceneController } from '../src/terra/viewer/lighting/viewer-csm-scene-controller.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}

function fixture(overrides: Record<string, unknown> = {}) {
  const retired = deferred<void>();
  const buffer = { destroyed: 0, destroy() { this.destroyed++; } };
  const mask = {
    clears: 0, hasMaskDraws: false, canSubmitCsmFrame: true, error: undefined,
    async selectScene(loader: (signal: AbortSignal) => Promise<any>) {
      const source = await loader(new AbortController().signal);
      this.source = source;
      return true;
    },
    source: undefined as any,
    clear() { this.clears++; return retired.promise; },
  };
  let updates = 0;
  let boundsGeneration = 0;
  const ctx = {
    terra: { state: 'active', device: { createBuffer: () => buffer } },
    csmController: { config: {}, error: undefined, setEnabled() {}, reconfigure: async () => true },
    csmMaskSceneLifecycle: mask,
    csmCasterBoundsLifecycle: { beginScene: () => ++boundsGeneration, prepare: () => ({ status: 'ready' }) },
    csmOpaquePipeline: {}, csmSceneBindGroup: {}, csmRendererUnavailableReason: '', drawItems: [{}],
    requestSequence: 1, csmToggle: { checked: true, disabled: false }, csmStatus: { textContent: '' },
    csmShadowActiveForFrame: true, csmUnavailableReason: '', updateViewerShadowState: () => { updates++; },
  };
  const prepared = { positions: new Float32Array(9), vertexCount: 3, casterCount: 1, omittedMaskCount: 0, omittedBlendCount: 0, byteLength: 36 };
  const deps = { prepareCasters: () => prepared, uploadCasters: async () => buffer, ...overrides };
  const controller = createViewerCsmSceneController(ctx as any, deps as any);
  const source = { view: {}, sampler: {} };
  const prepare = (dynamic = false) => controller.prepare({} as any, {} as any, {} as any,
    new Map([[1, source as any]]), source as any, 2, 1, dynamic);
  return { controller, ctx, mask, buffer, retired, prepared, source, prepare, get updates() { return updates; } };
}

test('commits static casters and returns MASK retirement when released', async () => {
  const f = fixture();
  await f.prepare();
  assert.equal(f.controller.batch?.vertexCount, 3);
  assert.equal(f.controller.boundsGeneration, 1);
  assert.equal(f.ctx.csmToggle.disabled, false);
  assert.equal(f.mask.source.resolveTexture(1).view, f.source.view);
  f.mask.source.dispose();
  const retirement = f.controller.release();
  assert.equal(f.controller.batch, undefined);
  assert.equal(f.buffer.destroyed, 1);
  let retired = false;
  void retirement.then(() => { retired = true; });
  await Promise.resolve();
  assert.equal(retired, false);
  f.retired.resolve();
  await retirement;
  assert.equal(f.updates, 1);
});

test('late upload after release is destroyed and cannot restore old scene', async () => {
  const upload = deferred<any>();
  const f = fixture({ uploadCasters: () => upload.promise });
  const setup = f.prepare();
  await new Promise(resolve => setImmediate(resolve));
  f.controller.release();
  upload.resolve(f.buffer);
  await setup;
  assert.equal(f.buffer.destroyed, 1);
  assert.equal(f.controller.batch, undefined);
  assert.equal(f.ctx.csmToggle.disabled, true);
  assert.equal(f.updates, 0);
});

test('late MASK selection after release does not prepare or reconfigure the new scene', async () => {
  const selection = deferred<boolean>();
  let preparations = 0;
  const f = fixture({ prepareCasters: () => { preparations++; return f.prepared; } });
  f.mask.selectScene = async () => selection.promise;
  const setup = f.prepare();
  f.controller.release();
  selection.resolve(true);
  await setup;
  assert.equal(preparations, 0);
  assert.equal(f.controller.batch, undefined);
  assert.equal(f.updates, 0);
});

test('failed upload clears MASK scene and retains directional fallback', async () => {
  const f = fixture({ uploadCasters: async () => { throw Error('upload failed'); } });
  await f.prepare();
  assert.equal(f.controller.batch, undefined);
  assert.equal(f.mask.clears, 2);
  assert.match(f.ctx.csmUnavailableReason, /upload failed/);
  assert.equal(f.updates, 1);
});

test('dynamic morph and skin scene accepts empty static casters', async () => {
  (globalThis as any).GPUBufferUsage = { VERTEX: 1, COPY_DST: 2 };
  const f = fixture({ prepareCasters: () => ({ positions: new Float32Array(), vertexCount: 0,
    casterCount: 0, omittedMaskCount: 0, omittedBlendCount: 0, byteLength: 0 }) });
  await f.prepare(true);
  assert.equal(f.controller.batch?.vertexCount, 0);
  assert.match(f.ctx.csmStatus.textContent, /animated morph\+skin caster bounds/);
});
