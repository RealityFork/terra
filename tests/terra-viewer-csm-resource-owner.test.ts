import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerCsmResourceOwner } from '../src/terra/viewer/lighting/viewer-csm-resource-owner.ts';

function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve }; }
function fixture() {
  const events: string[] = [];
  const fence = deferred<void>(), mask = deferred<void>();
  const resources = {
    uniformBuffer: { destroy: () => events.push('uniform') },
    controller: { dispose: () => events.push('controller') },
    maskLifecycle: { dispose: () => { events.push('mask'); return mask.promise; } },
    sceneLayout: {}, sceneBindGroup: {}, pipelineLayout: {},
  } as any;
  const device = { queue: { onSubmittedWorkDone: () => { events.push('fence'); return fence.promise; } } } as any;
  return { events, fence, mask, resources, device };
}
const input = { isCurrent: () => true } as any;
test('retirement detaches immediately and waits for casters, mask and GPU fence', async () => {
  const x = fixture(), casters = deferred<void>();
  const owner = createViewerCsmResourceOwner({
    device: x.device, invalidateSelection: () => x.events.push('invalidate'),
    releaseCasters: () => { assert.equal(owner.state.csmController, x.resources.controller); x.events.push('casters'); return casters.promise; },
  }, { bootstrap: async () => ({ status: 'ready', resources: x.resources }) });
  await owner.bootstrap(input);
  const pending = owner.retire();
  assert.equal(owner.state.csmController, undefined);
  assert.deepEqual(x.events.slice(0, 4), ['invalidate', 'casters', 'mask', 'fence']);
  x.mask.resolve(); x.fence.resolve();
  await Promise.resolve();
  assert.ok(!x.events.includes('controller'));
  casters.resolve(); await pending;
  assert.deepEqual(x.events.slice(-2), ['controller', 'uniform']);
});
test('retirement waits for a stale in-flight bootstrap and cleans its candidate', async () => {
  const x = fixture(), candidate = deferred<any>();
  const owner = createViewerCsmResourceOwner({ device: x.device, invalidateSelection: () => {}, releaseCasters: async () => {} },
    { bootstrap: () => candidate.promise });
  const setup = owner.bootstrap(input);
  await Promise.resolve();
  const retired = owner.dispose();
  let completed = false; void retired.then(() => { completed = true; });
  candidate.resolve({ status: 'ready', resources: x.resources });
  await Promise.resolve(); await Promise.resolve();
  assert.equal(completed, false);
  x.fence.resolve(); x.mask.resolve();
  assert.equal((await setup).status, 'stale');
  await retired;
  assert.equal(owner.state.csmController, undefined);
  assert.ok(x.events.includes('uniform'));
});
