import test from 'node:test';
import assert from 'node:assert/strict';
import { routeViewerFrame } from '../src/terra/viewer/viewer-frame-routing.ts';

function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve }; }
function fixture() {
  const events: string[] = [];
  let current = true, hiz = true, lod = true;
  let update = async () => {};
  let renderLod = async () => false;
  const csm: any = { eligibility: {}, sceneGeneration: 1, previousCsmActive: false, csmRequested: false,
    shadowsRequested: false, directionalReady: false, hizRequested: false, splitPending: false, canSubmit: false,
    resolveBounds: () => ({}), setCsmActive: () => {}, setDirectionalActive: () => {}, updateDrawModeControls: () => {},
    disableHiZ: () => {}, setStatus: () => {}, beforeSubmission: () => {}, makeSubmission: () => ({}),
    describeSubmitted: () => '', rollbackSplit: () => {}, disableFailedCsm: () => {} };
  const input: any = { csm, timestamp: 1, isCurrent: () => current,
    readSpecular: () => ({ requested: false, prepared: false, directionalShadows: false, ssao: false, clusterDraw: false, compactDraw: false }),
    publishSpecular: () => events.push('specular'), uploadUniforms: () => events.push('uniforms'),
    selectPunctual: () => events.push('select'), updatePunctual: () => { events.push('punctual'); return update(); },
    hizRequested: () => hiz, lodRequested: () => lod, renderLod: () => { events.push('lod'); return renderLod(); },
    disableLod: () => events.push('disable'), reconcileStaticHiZ: () => { events.push('static'); return { mode: 'direct', reasons: [] }; },
    bloomBlocked: () => false, edgeAaBlocked: () => false, renderStaticHiZ: () => false,
    hasClusterScene: () => true, setHiZStatus: () => events.push('status') };
  return { input, events, stale: () => { current = false; }, disableHiz: () => { hiz = false; },
    setUpdate: (f: () => Promise<void>) => { update = f; }, setRender: (f: () => Promise<boolean>) => { renderLod = f; } };
}
test('CSM pending holds without punctual or other frame work', async () => {
  const f = fixture();
  Object.assign(f.input.csm, { csmRequested: true, shadowsRequested: true, splitPending: true });
  assert.equal(await routeViewerFrame(f.input), 'hold');
  assert.deepEqual(f.events, []);
});
test('punctual update precedes Hi-Z and stale scene prevents further work', async () => {
  const f = fixture(), wait = deferred<void>(); f.setUpdate(() => wait.promise);
  const result = routeViewerFrame(f.input); f.stale(); wait.resolve();
  assert.equal(await result, 'stale');
  assert.deepEqual(f.events, ['specular', 'uniforms', 'select', 'punctual']);
});
test('disabling Hi-Z during async LOD retires it and returns to direct', async () => {
  const f = fixture(), wait = deferred<boolean>(); f.setRender(() => wait.promise);
  const result = routeViewerFrame(f.input);
  await Promise.resolve(); f.disableHiz(); wait.resolve(true);
  assert.equal(await result, 'direct');
  assert.deepEqual(f.events, ['specular', 'uniforms', 'select', 'punctual', 'lod', 'disable', 'static', 'status']);
});
test('scene replacement while LOD is in flight suppresses later routing', async () => {
  const f = fixture(), wait = deferred<boolean>(); f.setRender(() => wait.promise);
  const result = routeViewerFrame(f.input);
  await Promise.resolve(); f.stale(); wait.resolve(true);
  assert.equal(await result, 'stale');
  assert.deepEqual(f.events, ['specular', 'uniforms', 'select', 'punctual', 'lod']);
});
