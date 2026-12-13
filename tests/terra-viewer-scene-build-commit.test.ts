import { test } from 'node:test';
import assert from 'node:assert/strict';
import { commitViewerSceneBuild } from '../src/terra/viewer/viewer-scene-build-transaction.ts';

function fixture() {
  const calls: string[] = [];
  let current = true;
  const transaction: any = {
    drawItems: [], instances: [], textures: [], clusterFailureReason: '', compactFailureReason: '',
    transferDrawOwnership() { calls.push('draw-transfer'); return {}; },
    transferClusterOwnership() { calls.push('cluster-transfer'); return {}; },
    rollback() { calls.push('rollback'); },
  };
  const options: any = {
    transaction, request: { fileBytes: new ArrayBuffer(0), imported: { sceneHasSkins: false, sceneHasMorphTargets: false,
      lodDescriptors: {}, parsed: { animations: [] } }, sceneLoad: { usedPrimitives: new Set(), bounds: {},
      sceneHasPbrUv1: false, sceneHasNormalOcclusionUv: false } },
    deformation: { morphPlanEntries: new Map() },
    drawOwner: { install() { calls.push('draw-install'); } },
    deformationOwner: { state: { activeMorphHasAnimation: false }, installTransferred() { calls.push('deformation-install'); } },
    sceneOwner: { activateFeatures() { calls.push('features'); } },
    clusterOwner: { install() { calls.push('cluster-install'); return {}; } },
    isCurrent: () => current, discardPublishedDraw() { calls.push('discard'); },
    applyFeaturesAndPicker() { calls.push('picker'); }, afterClusterActivation() { calls.push('after'); },
  };
  return { options, calls, stale() { current = false; } };
}

test('commit orders split transfers and feature publication', () => {
  const f = fixture();
  assert.equal(commitViewerSceneBuild(f.options).state, 'ready');
  assert.deepEqual(f.calls, ['draw-transfer', 'draw-install', 'deformation-install', 'features', 'picker',
    'cluster-transfer', 'cluster-install', 'after']);
});

test('failure between transfers rolls back cluster without publishing it', () => {
  const f = fixture();
  f.options.applyFeaturesAndPicker = () => { f.calls.push('picker'); throw new Error('picker'); };
  assert.throws(() => commitViewerSceneBuild(f.options), /picker/);
  assert.deepEqual(f.calls, ['draw-transfer', 'draw-install', 'deformation-install', 'features', 'picker', 'rollback']);
});

test('stale request rolls back before publication or discards captured draw after publication', () => {
  const first = fixture();
  first.stale();
  assert.equal(commitViewerSceneBuild(first.options).state, 'stale');
  assert.deepEqual(first.calls, ['rollback']);
  const second = fixture();
  second.options.applyFeaturesAndPicker = () => { second.calls.push('picker'); second.stale(); };
  assert.equal(commitViewerSceneBuild(second.options).state, 'stale');
  assert.deepEqual(second.calls, ['draw-transfer', 'draw-install', 'deformation-install', 'features', 'picker', 'rollback', 'discard']);
});

test('cluster installation failure releases transferred resources', () => {
  const f = fixture();
  f.options.transaction.transferClusterOwnership = () => {
    f.calls.push('cluster-transfer');
    return { cluster: { culling: { destroy: () => f.calls.push('cluster-destroy') }, indexBuffers: [] },
      compact: { resources: { destroy: () => f.calls.push('compact-destroy') } } };
  };
  f.options.clusterOwner.install = () => { throw new Error('cluster setup'); };
  assert.throws(() => commitViewerSceneBuild(f.options), /cluster setup/);
  assert.deepEqual(f.calls.slice(-4), ['cluster-transfer', 'cluster-destroy', 'compact-destroy', 'rollback']);
});
