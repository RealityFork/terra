import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerRenderTargetController, type ViewerRenderTargetSnapshot } from '../src/terra/viewer/effects/viewer-render-target-controller.ts';

function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }
function fixture() {
  Object.defineProperty(globalThis, 'GPUTextureUsage', { configurable: true, value: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 } });
  const fence = deferred<void>(), resize = deferred<boolean>();
  const events: string[] = [];
  const textures: Array<{ id: number; destroyed: boolean; destroy(): void; createView(): GPUTextureView }> = [];
  let failSecond = false;
  const device = { createTexture() {
    if (failSecond && textures.length % 2 === 1) throw new Error('depth allocation failed');
    const texture = { id: textures.length, destroyed: false, destroy() { this.destroyed = true; },
      createView() { return {} as GPUTextureView; } };
    textures.push(texture); return texture as unknown as GPUTexture;
  }, queue: { onSubmittedWorkDone: () => fence.promise } } as unknown as GPUDevice;
  const edgeAa = { enabled: true, resize: () => resize.promise } as ViewerRenderTargetSnapshot['edgeAa'];
  let state: ViewerRenderTargetSnapshot = { device, width: 40, height: 30, edgeAa, ssaoActiveOrInitializing: true, ssaoRequested: true };
  const controller = createViewerRenderTargetController({
    read: () => state, resizeDevice: () => false, canvasBounds: () => ({ width: 40, height: 30 }), pixelRatio: () => 1,
    invalidatePicking() {}, releaseSsao: () => events.push('release ssao'), ensureSsao: () => events.push('ensure ssao'),
    makeToneMapBindGroup: () => ({} as GPUBindGroup),
    publishTargets(hdr, depth) { events.push('publish'); state = { ...state, hdrColorTexture: hdr, depthTexture: depth }; },
    resizeBloom(_w, _h, _hdr, previous) { events.push('bloom previous ' + Boolean(previous)); },
    syncEdgeAaStatus: message => events.push('status ' + String(message)), uploadSceneUniforms() {},
  });
  return { controller, fence, resize, events, textures, fail: () => { failSecond = true; }, snapshot: () => state };
}
test('replacements publish complete targets and transfer old HDR to bloom while depth waits fence', async () => {
  const f = fixture(); f.controller.updateRenderTargets();
  const oldHdr = f.snapshot().hdrColorTexture!, oldDepth = f.snapshot().depthTexture!;
  f.controller.updateRenderTargets();
  assert.ok(f.events.includes('bloom previous true'));
  assert.equal((oldHdr as unknown as { destroyed: boolean }).destroyed, false);
  assert.equal((oldDepth as unknown as { destroyed: boolean }).destroyed, false);
  f.fence.resolve(); await Promise.resolve();
  assert.equal((oldDepth as unknown as { destroyed: boolean }).destroyed, true);
  f.resize.resolve(true); await Promise.resolve();
});
test('retire detaches owned targets and waits for both GPU and borrowers', async () => {
  const f = fixture(); f.controller.updateRenderTargets();
  const hdr = f.controller.state.hdrColorTexture!, depth = f.controller.state.depthTexture!;
  const borrow = deferred<void>();
  const retired = f.controller.retire(borrow.promise);
  assert.equal(f.controller.state.hdrColorTexture, undefined);
  f.fence.resolve(); await Promise.resolve();
  assert.equal((hdr as any).destroyed, false);
  borrow.resolve(); await retired;
  assert.equal((hdr as any).destroyed, true);
  assert.equal((depth as any).destroyed, true);
});

test('failed target candidate is destroyed without replacing the active pair', () => {
  const f = fixture(); f.controller.updateRenderTargets();
  const original = f.snapshot();
  f.fail();
  assert.throws(() => f.controller.updateRenderTargets(), /allocation failed/);
  assert.equal(f.snapshot().hdrColorTexture, original.hdrColorTexture);
  assert.equal(f.snapshot().depthTexture, original.depthTexture);
  assert.equal(f.textures[2]!.destroyed, true);
});
test('invalidated AA resize completion never publishes stale status', async () => {
  const f = fixture(); f.controller.updateRenderTargets();
  const count = f.events.length;
  f.controller.invalidateEdgeAaResize(); f.resize.resolve(true);
  await Promise.resolve(); await Promise.resolve();
  assert.equal(f.events.length, count);
});
