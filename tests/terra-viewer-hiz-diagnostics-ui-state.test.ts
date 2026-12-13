import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ViewerHiZDiagnosticsUiState,
  type ViewerHiZDiagnosticsCaptureToken,
} from '../src/terra/viewer/geometry/viewer-hiz-diagnostics-ui-state.ts';
import type { ViewerHiZGpuDiagnosticSample } from '../src/terra/viewer/geometry/viewer-hiz-gpu-diagnostics.ts';

function sample(captureId: number, overrides: Partial<ViewerHiZGpuDiagnosticSample> = {}): ViewerHiZGpuDiagnosticSample {
  return {
    captureId,
    clusterCount: 12,
    visibleClusterCount: 5,
    culledClusterCount: 7,
    submittedTriangleCount: 48,
    readbackMs: 2.75,
    ...overrides,
  };
}

function token(generation: number, captureId: number): ViewerHiZDiagnosticsCaptureToken {
  return { generation, captureId };
}

test('formats latest async command sample with pending, dropped and pixel-measurement caveat', () => {
  const state = new ViewerHiZDiagnosticsUiState();
  const first = state.beginCapture(10)!;
  const second = state.beginCapture(11)!;
  assert.equal(state.snapshot().pendingReadbacks, 2);
  assert.equal(state.recordDroppedCapture(), true);
  assert.match(state.format(), /awaiting asynchronous indirect-argument readback/);
  assert.match(state.format(), /not measurements of completed pixels/);
  assert.equal(state.acceptResult(second, sample(11)), 'accepted');
  assert.equal(state.acceptResult(first, sample(10)), 'stale');
  assert.equal(state.snapshot().pendingReadbacks, 0);
  assert.equal(state.snapshot().droppedCaptures, 1);
  assert.equal(state.snapshot().staleResults, 1);
  assert.match(state.format(), /5 visible clusters, 7 culled clusters, 48 submitted triangles/);
  assert.match(state.format(), /not rasterized pixel results/);
});

test('scene generation reset ignores a late old result without replacing new sample', () => {
  const state = new ViewerHiZDiagnosticsUiState();
  const old = state.beginCapture(1)!;
  const generation = state.resetGeneration();
  const current = state.beginCapture(1)!;
  assert.ok(generation > old.generation);
  assert.equal(state.acceptResult(current, sample(1, { submittedTriangleCount: 6 })), 'accepted');
  assert.equal(state.acceptResult(old, sample(1, { submittedTriangleCount: 99 })), 'stale');
  assert.equal(state.snapshot().latestSample?.submittedTriangleCount, 6);
  assert.equal(state.snapshot().staleResults, 1);
});

test('duplicate and out-of-order results are ignored and pending capture is cleared', () => {
  const state = new ViewerHiZDiagnosticsUiState();
  const oldToken = state.beginCapture(3)!;
  const newerToken = state.beginCapture(4)!;
  assert.equal(state.acceptResult(newerToken, sample(4)), 'accepted');
  assert.equal(state.acceptResult(oldToken, sample(3)), 'stale');
  assert.equal(state.acceptResult(newerToken, sample(4)), 'stale');
  assert.equal(state.snapshot().staleResults, 2);
  assert.equal(state.snapshot().pendingReadbacks, 0);
});

test('unsupported and disabled states are explicit and do not create pending captures', () => {
  const state = new ViewerHiZDiagnosticsUiState();
  assert.throws(() => state.setAvailability(false), /require a reason/);
  state.setAvailability(false, 'MAP_READ is unavailable');
  assert.equal(state.beginCapture(1), undefined);
  assert.equal(state.recordDroppedCapture(), false);
  assert.match(state.format(), /unsupported: MAP_READ is unavailable/);
  state.setAvailability(true);
  state.setEnabled(false);
  assert.equal(state.beginCapture(2), undefined);
  assert.match(state.format(), /diagnostics disabled/);
  state.setEnabled(true);
  const capture = state.beginCapture(3)!;
  assert.equal(state.rejectResult(capture), true);
  assert.equal(state.snapshot().pendingReadbacks, 0);
});

test('invalid sample shape is discarded and does not leak pending state', () => {
  const state = new ViewerHiZDiagnosticsUiState();
  const capture = state.beginCapture(8)!;
  assert.equal(state.acceptResult(capture, sample(8, { culledClusterCount: 6 })), 'stale');
  assert.equal(state.snapshot().pendingReadbacks, 0);
  assert.equal(state.snapshot().latestSample, undefined);
});

test('formats and snapshots actual selected LOD totals; late old-generation breakdown is stale', () => {
  const state = new ViewerHiZDiagnosticsUiState();
  const old = state.beginCapture(20)!;
  const generation = state.resetGeneration();
  const current = state.beginCapture(21)!;
  const levels = [
    { levelIndex: 0, commandCount: 1, visibleCommandCount: 1, culledCommandCount: 0, submittedTriangleCount: 100 },
    { levelIndex: 2, commandCount: 2, visibleCommandCount: 1, culledCommandCount: 1, submittedTriangleCount: 40 },
  ];
  const currentSample = sample(21, {
    clusterCount: 3,
    visibleClusterCount: 2,
    culledClusterCount: 1,
    submittedTriangleCount: 140,
    lodLevels: levels,
  });
  assert.equal(state.acceptResult(current, currentSample), 'accepted');
  levels[0]!.submittedTriangleCount = 999;
  assert.equal(state.snapshot().latestSample?.lodLevels?.[0]?.submittedTriangleCount, 100);
  assert.match(state.format(), /L0: 100 triangles/);
  assert.match(state.format(), /L2: 40 triangles, 1\/2 commands visible/);
  assert.equal(state.acceptResult(old, sample(20, {
    clusterCount: 1,
    visibleClusterCount: 1,
    culledClusterCount: 0,
    submittedTriangleCount: 3,
    lodLevels: [{ levelIndex: 1, commandCount: 1, visibleCommandCount: 1, culledCommandCount: 0, submittedTriangleCount: 3 }],
  })), 'stale');
  assert.equal(state.snapshot().generation, generation);
  assert.equal(state.snapshot().latestSample?.captureId, 21);
});

test('inconsistent selected LOD metadata is rejected as stale', () => {
  const state = new ViewerHiZDiagnosticsUiState();
  const capture = state.beginCapture(30)!;
  assert.equal(state.acceptResult(capture, sample(30, {
    lodLevels: [{ levelIndex: 1, commandCount: 12, visibleCommandCount: 5, culledCommandCount: 7, submittedTriangleCount: 47 }],
  })), 'stale');
  assert.equal(state.snapshot().latestSample, undefined);
});
