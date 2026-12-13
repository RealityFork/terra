import assert from 'node:assert/strict';
import test from 'node:test';
import { installViewerDeviceLossHandler, type ViewerDeviceLossContext, type ViewerDeviceLossControls } from '../src/terra/viewer/viewer-device-loss-controller.ts';

function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }
function fixture() {
  const loss = deferred<GPUDeviceLostInfo>(), hiz = deferred<void>(), mask = deferred<void>(), punctual = deferred<void>();
  const device = { lost: loss.promise } as GPUDevice;
  const toggle = () => ({ checked: true, disabled: false });
  const status = () => ({ textContent: '' as string | null });
  const controls: ViewerDeviceLossControls = {
    edgeAa: toggle(), edgeAaStatus: status(), specular: toggle(), specularStatus: status(),
    lod: toggle(), lodStatus: status(), hiz: toggle(), hizStatus: status(),
    normalOcclusion: toggle(), normalOcclusionStatus: status(), morph: toggle(), morphStatus: status(),
    csmPcf: toggle(), csm: toggle(), csmStatus: status(),
  };
  const events: string[] = [];
  let current = true;
  const context: ViewerDeviceLossContext = {
    controls, isCurrentDevice: () => current,
    invalidateFrameAndRequests: () => events.push('invalidate'),
    releaseEdgeAa: () => events.push('edge'), releaseSpecular: () => events.push('specular'),
    retireLodAndHiZ: () => { events.push('hiz retire'); return hiz.promise; },
    detachCullResources: () => { events.push('detach cull'); return () => events.push('release cull'); },
    retirePunctual: () => { events.push('punctual retire'); return punctual.promise; },
    releaseSkinningAndMorph: () => events.push('deform'), clearNormalOcclusion: () => events.push('normal'),
    releaseSsaoBloomAndDirectionalShadow: () => events.push('post'),
    retireCsmMask: () => { events.push('mask retire'); return mask.promise; },
    detachSceneResources: () => { events.push('detach scene'); return () => events.push('release scene'); },
    releaseCsm: () => events.push('csm'), detachFrameResources: () => {
      events.push('detach frame'); return () => events.push('release frame');
    }, syncCsmPcfStatus() {}, updateDrawModeControls() {}, setStatus: () => events.push('status'),
  };
  return { loss, hiz, mask, punctual, device, controls, events, context, stale: () => { current = false; } };
}
test('loss blocks UI immediately and defers borrowed releases until every retirement settles', async () => {
  const f = fixture(); installViewerDeviceLossHandler(f.device, f.context);
  f.loss.resolve({ reason: 'unknown', message: 'lost' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.equal(f.controls.hiz.disabled, true);
  assert.equal(f.controls.morph.disabled, true);
  assert.ok(f.events.includes('status'));
  assert.ok(!f.events.includes('release scene'));
  f.hiz.resolve(); f.mask.resolve();
  await Promise.resolve();
  assert.ok(!f.events.includes('release frame'));
  f.punctual.resolve();
  await new Promise<void>(resolve => setTimeout(resolve, 0));
  assert.deepEqual(f.events.slice(-3), ['release cull', 'release scene', 'release frame']);
});
test('loss from a replaced device does not touch new viewer state', async () => {
  const f = fixture(); installViewerDeviceLossHandler(f.device, f.context); f.stale();
  f.loss.resolve({ reason: 'unknown', message: 'old' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.deepEqual(f.events, []);
  assert.equal(f.controls.hiz.disabled, false);
});
