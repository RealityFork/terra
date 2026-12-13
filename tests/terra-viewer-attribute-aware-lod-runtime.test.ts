import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ViewerAttributeAwareLodAttemptState,
  validateViewerAttributeAwareLodBudget,
  viewerAttributeAwareLodBlockReason,
  viewerAttributeAwareLodSphere,
  viewerAttributeAwareLodTargets,
  summarizeViewerAttributeAwareLodDraws,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';

const enabledGate = {
  enabled: true,
  sceneHasAnimation: false,
  sceneHasSkin: false,
  sceneHasMorphTargets: false,
  ssaoEnabled: false,
  shadowsEnabled: false,
  clusterEnabled: false,
  compactEnabled: false,
};

test('LOD runtime gate only allows static direct rendering with source-compatible passes off', () => {
  assert.equal(viewerAttributeAwareLodBlockReason(enabledGate), undefined);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, ssaoEnabled: true })!, /SSAO/);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, shadowsEnabled: true })!, /shadow/);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, clusterEnabled: true })!, /cluster/);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, compactEnabled: true })!, /compact/);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, sceneHasAnimation: true })!, /animated/);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, sceneHasSkin: true })!, /skinned/);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, sceneHasMorphTargets: true })!, /morph/);
  assert.match(viewerAttributeAwareLodBlockReason({ ...enabledGate, enabled: false })!, /Disabled/);
});

test('LOD setup failure is attempted once per scene until explicit reset', () => {
  const state = new ViewerAttributeAwareLodAttemptState();
  assert.equal(state.tryBegin(10), true);
  assert.equal(state.tryBegin(10), false);
  assert.equal(state.tryBegin(10), false);
  state.reset(10);
  assert.equal(state.tryBegin(10), true);
  assert.equal(state.tryBegin(11), true);
  assert.equal(state.tryBegin(Number.NaN), false);
});

test('LOD status summary uses selected geometry indexCounts from visible draw records', () => {
  const summary = summarizeViewerAttributeAwareLodDraws([
    { indexCount: 72, levelIndex: 0 },
    { indexCount: 30, levelIndex: 1 },
    { indexCount: 12, levelIndex: 2 },
  ]);
  assert.equal(summary.drawCount, 3);
  assert.equal(summary.reducedDrawCount, 2);
  assert.equal(summary.submittedIndexCount, 114);
  assert.equal(summary.submittedTriangleCount, 38);
  assert.deepEqual([...summary.levelDrawCounts], [[0, 1], [1, 1], [2, 1]]);
  assert.throws(() => summarizeViewerAttributeAwareLodDraws([{ indexCount: 10, levelIndex: 1 }]), /invalid/);
});

test('LOD targets are bounded, unique, and strictly coarser than source', () => {
  assert.deepEqual(viewerAttributeAwareLodTargets(1), []);
  assert.deepEqual(viewerAttributeAwareLodTargets(2), [1]);
  assert.deepEqual(viewerAttributeAwareLodTargets(100), [95, 90, 85, 80]);
  assert.deepEqual(viewerAttributeAwareLodTargets(100, 'public-coarse'), [95, 80, 50, 25]);
  assert.deepEqual(viewerAttributeAwareLodTargets(2, 'public-coarse'), [1]);
  assert.equal(viewerAttributeAwareLodTargets(Number.MAX_SAFE_INTEGER, 'public-coarse').length, 4);
  assert.deepEqual(viewerAttributeAwareLodTargets(242), [229, 217, 205, 193]);
  assert.equal(viewerAttributeAwareLodTargets(Number.MAX_SAFE_INTEGER).length, 4);
});

test('LOD sphere encloses input vertices and rejects malformed inputs', () => {
  const sphere = viewerAttributeAwareLodSphere(new Float32Array([-2, 1, 4, 2, 1, 4, 0, 5, 4]));
  assert.deepEqual(sphere.center, [0, 3, 4]);
  for (const vertex of [[-2, 1, 4], [2, 1, 4], [0, 5, 4]]) {
    assert.ok(Math.hypot(vertex[0]! - sphere.center[0], vertex[1]! - sphere.center[1], vertex[2]! - sphere.center[2]) <= sphere.radius);
  }
  assert.throws(() => viewerAttributeAwareLodSphere(new Float32Array([0, 0, 0])), /at least three/);
  assert.throws(() => viewerAttributeAwareLodSphere(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, Number.NaN])), /non-finite/);
});

test('LOD allocation enforces per-primitive, total-scene, and device buffer caps', () => {
  assert.doesNotThrow(() => validateViewerAttributeAwareLodBudget(1024, 2048, 4096));
  assert.throws(() => validateViewerAttributeAwareLodBudget(16 * 1024 * 1024 + 4, 0, 2 ** 30), /16 MiB/);
  assert.throws(() => validateViewerAttributeAwareLodBudget(1, 64 * 1024 * 1024 + 4, 2 ** 30), /64 MiB/);
  assert.throws(() => validateViewerAttributeAwareLodBudget(8, 8, 4), /maxBufferSize/);
});
