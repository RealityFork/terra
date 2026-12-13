import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerPostprocessResourceOwner } from '../src/terra/viewer/effects/viewer-postprocess-resource-owner.ts';
(globalThis as any).GPUShaderStage = { FRAGMENT: 1 };
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve }; }
function fixture() {
  const compile = deferred<any>();
  const device: any = { createBindGroupLayout: () => ({}), createShaderModule: () => ({ getCompilationInfo: () => compile.promise }),
    createPipelineLayout: () => ({}), pushErrorScope() {}, createRenderPipeline: () => ({}),
    popErrorScope: async () => null, createBindGroup: () => ({}) };
  const toggle = { checked: false, disabled: true }, status = { textContent: '' };
  let current = true, resizeInvalidations = 0;
  const enabled = deferred<boolean>();
  const aa: any = { status: 'disabled', error: undefined, disposed: 0, setEnabled: () => enabled.promise,
    dispose() { this.disposed++; } };
  const owner = createViewerPostprocessResourceOwner({ device: () => device, isCurrent: () => current, toggle, status,
    invalidateResize: () => { resizeInvalidations++; } }, { createEdgeAa: () => aa });
  return { owner, device, toggle, status, compile, enabled, aa, lose: () => { current = false; },
    get resizeInvalidations() { return resizeInvalidations; } };
}
test('tone-map bootstrap publishes a complete pipeline and binding layout', async () => {
  const f = fixture(); const pending = f.owner.bootstrapToneMap(f.device, 'bgra8unorm');
  f.compile.resolve({ messages: [] });
  assert.equal(await pending, true);
  assert.ok(f.owner.toneMapPipeline);
  assert.ok(f.owner.makeToneMapBindGroup({} as GPUTextureView, 'test'));
});
test('stale tone-map compilation and late AA toggle do not publish', async () => {
  const f = fixture(); const pending = f.owner.bootstrapToneMap(f.device, 'bgra8unorm');
  f.owner.initializeEdgeAa(f.device, 32, 32, 'bgra8unorm');
  f.toggle.checked = true; f.owner.setEdgeAaEnabled();
  f.owner.release(); f.lose();
  const previousStatus = f.status.textContent;
  f.compile.resolve({ messages: [] }); f.enabled.resolve(true);
  assert.equal(await pending, false); await Promise.resolve();
  assert.equal(f.owner.toneMapPipeline, undefined);
  assert.equal(f.status.textContent, previousStatus);
  assert.equal(f.aa.disposed, 1);
  assert.ok(f.resizeInvalidations >= 2);
});
