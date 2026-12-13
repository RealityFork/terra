import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerClusterSceneOwner } from '../src/terra/viewer/geometry/viewer-cluster-scene-owner.ts';

test('draw modes cycle, apply UV gates, and retire failed resources after fence', async () => {
  const calls: string[] = [];
  const owner = createViewerClusterSceneOwner();
  owner.state.activeClusterState = { culling: { destroy: () => calls.push('cluster') }, indexBuffers: [] } as any;
  owner.state.activeWorkgroupCompactState = { resources: { destroy: () => calls.push('compact') }, additionalBufferBytes: 12 } as any;
  const toggle: any = Object.assign(new EventTarget(), { disabled: false, textContent: '' });
  const input = { drawCount: 1, csmActive: false, sceneHasPbrUv1: false, sceneHasNormalOcclusionUv: false };
  const ui: any = { controls: {}, toggle, status: {}, details: { textContent: 'A\nDraw mode: Direct' },
    read: () => input, setStatus: () => {} };
  const dispose = owner.bindControls(ui);
  toggle.dispatchEvent(new Event('click'));
  assert.equal(owner.state.clusterModeEnabled, true);
  toggle.dispatchEvent(new Event('click'));
  assert.equal(owner.state.workgroupCompactModeEnabled, true);
  input.sceneHasNormalOcclusionUv = true;
  owner.updateControls(ui);
  assert.equal(toggle.disabled, true);
  assert.match(ui.status.textContent, /cluster\.\nWorkgroup compact/);
  let resolve!: () => void;
  const fence = new Promise<void>(done => { resolve = done; });
  assert.match(owner.failCompact(new Error('broken'), fence), /broken/);
  assert.equal(owner.state.workgroupCompactModeEnabled, false);
  assert.deepEqual(calls, []);
  resolve();
  await fence;
  await Promise.resolve();
  assert.deepEqual(calls, ['compact']);
  dispose();
  toggle.dispatchEvent(new Event('click'));
  assert.equal(owner.state.clusterModeEnabled, false);
});

test('captured cluster and compact wait for fence and never release a replacement scene', async () => {
  const calls: string[] = [];
  const cluster = (id: string): any => ({
    culling: { destroy() { calls.push(id + '-cull'); } },
    indexBuffers: [{ destroy() { calls.push(id + '-index'); } }],
    prepared: { primitives: [] },
  });
  const compact = (id: string): any => ({ resources: { destroy() { calls.push(id + '-compact'); } } });
  const owner = createViewerClusterSceneOwner();
  const old = cluster('old');
  owner.install({ cluster: old, compact: compact('old'), clusterFailureReason: '', compactFailureReason: '' });
  let reject!: (error: Error) => void;
  const fence = new Promise<void>((_, fail) => { reject = fail; });
  const retiring = owner.retire(fence);
  assert.equal(owner.state.activeClusterState, undefined);
  const next = cluster('new');
  owner.install({ cluster: next, compact: compact('new'), clusterFailureReason: '', compactFailureReason: '' });
  assert.deepEqual(calls, []);
  reject(new Error('device lost'));
  await retiring;
  assert.deepEqual(calls, ['old-cull', 'old-index', 'old-compact']);
  assert.equal(owner.state.activeClusterState, next);
  const detached = owner.detach();
  detached(); detached();
  assert.deepEqual(calls.slice(3), ['new-cull', 'new-index', 'new-compact']);
});
