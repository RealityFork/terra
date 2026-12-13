import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerSpecularController } from '../src/terra/viewer/effects/viewer-specular-controller.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function fixture() {
  let disposed = 0, cancelled = 0;
  const pending = deferred<any>();
  const worker = { cancel() { cancelled++; }, dispose() { disposed++; },
    prepare: () => pending.promise, commitIfCurrent() { throw Error('unexpected commit'); } };
  const ctx = {
    terra: { state: 'active', device: {} }, sceneUniformBuffer: undefined, shadowUniformBuffer: undefined,
    specularDirectSceneLayout: undefined, diffuseShUniformBuffer: {}, diffuseIblEnabled: true,
    activeSceneHasUnlitMaterials: false, activeSceneHasSkin: false, specularPipelines: {},
    specularIblToggle: { checked: true, disabled: false }, specularIblStatus: { textContent: '' },
    diffuseHdrYaw: { value: '0' }, diffuseHdrStatus: { textContent: '' }, specularEnvironmentRevision: 1,
    activeSpecularEnvironment: undefined, activeSpecularForFrame: undefined,
    viewerDiffuseHdrBytes: new Uint8Array([1]), viewerDiffuseCoefficients: new Float32Array(36),
    viewerDiffuseEnvironmentSourceName: 'old', viewerDiffuseEnvironmentLabel: 'old',
    viewerDiffuseEnvironmentYaw: 0, writeDiffuseIblBuffer() {}, updateDiffuseIblUi() {},
  };
  const controller = createViewerSpecularController(ctx as any);
  controller.state.specularEnvironmentRevision = 1;
  controller.worker = worker as any;
  return { ctx, controller, pending, get disposed() { return disposed; }, get cancelled() { return cancelled; } };
}

test('cancelling a deferred worker request prevents candidate publication', async () => {
  const f = fixture();
  const completion = f.controller.prepare(new Uint8Array([1]), 'new.hdr', 1, 0);
  await Promise.resolve();
  f.controller.cancel();
  f.pending.resolve({ generation: 1 });
  await completion;
  assert.equal(f.controller.state.activeSpecularEnvironment, undefined);
  assert.equal(f.ctx.viewerDiffuseEnvironmentLabel, 'old');
  assert.equal(f.cancelled, 2);
  f.controller.release();
  assert.equal(f.disposed, 1);
});

test('failed candidate preparation keeps prior diffuse state and reports failure', async () => {
  const f = fixture();
  const completion = f.controller.prepare(new Uint8Array([1]), 'new.hdr', 1, 0);
  f.pending.resolve({ generation: 1 });
  await completion;
  assert.equal(f.ctx.viewerDiffuseEnvironmentLabel, 'old');
  assert.match(f.ctx.specularIblStatus.textContent, /preparation failed/);
  assert.equal(f.controller.state.activeSpecularEnvironment, undefined);
});

test('unavailable toggle never starts worker preparation', async () => {
  const f = fixture();
  f.ctx.specularIblToggle.checked = false;
  await f.controller.prepare(new Uint8Array([1]), 'new.hdr', 1, 0);
  assert.equal(f.cancelled, 0);
});
