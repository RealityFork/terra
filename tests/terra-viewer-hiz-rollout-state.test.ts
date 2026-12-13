import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ViewerHiZDiagnosticsUiState,
  type ViewerHiZDiagnosticsCaptureToken,
} from '../src/terra/viewer/geometry/viewer-hiz-diagnostics-ui-state.ts';
import {
  evaluateViewerHiZViewerGate,
  type ViewerHiZViewerGateInput,
} from '../src/terra/viewer/geometry/viewer-hiz-viewer-gate.ts';

function eligible(overrides: Partial<ViewerHiZViewerGateInput> = {}): ViewerHiZViewerGateInput {
  return {
    requested: true,
    sceneReady: true,
    chainReady: true,
    canvasWidth: 512,
    canvasHeight: 288,
    chainWidth: 512,
    chainHeight: 288,
    hasAnimatedNodeTransforms: false,
    hasSkinnedGeometry: false,
    hasMorphedGeometry: false,
    allVisibleMaterialsOpaque: true,
    ssaoActive: false,
    shadowsActive: false,
    drawMode: 'direct',
    clusterCullingActive: false,
    workgroupCompactionActive: false,
    lodActive: false,
    depthColorGeometryConsistent: true,
    cameraSnapshotConsistent: true,
    ...overrides,
  };
}

function sample(captureId: number) {
  return {
    captureId,
    clusterCount: 4,
    visibleClusterCount: 3,
    culledClusterCount: 1,
    submittedTriangleCount: 120,
    readbackMs: 0.4,
  };
}

test('Hi-Z rollout remains opt-in and uses direct fallback until scene resources are ready', () => {
  assert.deepEqual(
    evaluateViewerHiZViewerGate(eligible({ requested: false })),
    { enabled: false, reasons: ['not-requested'] },
  );
  assert.deepEqual(
    evaluateViewerHiZViewerGate(eligible({ sceneReady: false, chainReady: false })),
    { enabled: false, reasons: ['scene-unavailable', 'chain-unavailable'] },
  );
});

test('scene change invalidates pending diagnostics and rejects late samples from the previous generation', () => {
  const ui = new ViewerHiZDiagnosticsUiState();
  const oldToken = ui.beginCapture(1)!;
  const oldGeneration = oldToken.generation;

  ui.resetGeneration();
  assert.equal(ui.generation, oldGeneration + 1);
  assert.equal(ui.snapshot().pendingReadbacks, 0);
  assert.equal(ui.snapshot().latestSample, undefined);
  assert.equal(ui.acceptResult(oldToken, sample(1)), 'stale');
  assert.equal(ui.snapshot().staleResults, 1);

  const sceneSwitchGate = evaluateViewerHiZViewerGate(eligible({
    sceneReady: false,
    chainReady: false,
  }));
  assert.deepEqual(sceneSwitchGate.reasons, ['scene-unavailable', 'chain-unavailable']);
});

test('resize disables Hi-Z until a matching chain is rebuilt; synchronized camera motion remains eligible', () => {
  const resized = evaluateViewerHiZViewerGate(eligible({
    canvasWidth: 640,
    canvasHeight: 360,
    chainWidth: 512,
    chainHeight: 288,
  }));
  assert.equal(resized.enabled, false);
  assert.deepEqual(resized.reasons, ['viewport-mismatch']);

  const rebuilt = evaluateViewerHiZViewerGate(eligible({
    canvasWidth: 640,
    canvasHeight: 360,
    chainWidth: 640,
    chainHeight: 360,
    // Camera may move when depth and culling use the current same-frame matrix.
    cameraSnapshotConsistent: true,
  }));
  assert.deepEqual(rebuilt, { enabled: true, reasons: [] });

  const staleCameraSnapshot = evaluateViewerHiZViewerGate(eligible({
    cameraSnapshotConsistent: false,
  }));
  assert.deepEqual(staleCameraSnapshot.reasons, ['camera-snapshot-mismatch']);
});

test('unsupported draw paths keep direct rendering and disable stale diagnostic capture', () => {
  const blocked = evaluateViewerHiZViewerGate(eligible({
    drawMode: 'cluster',
    ssaoActive: true,
    shadowsActive: true,
    allVisibleMaterialsOpaque: false,
  }));
  assert.deepEqual(blocked.reasons, [
    'non-opaque-materials', 'ssao-active', 'shadows-active', 'non-direct-draw',
  ]);

  const ui = new ViewerHiZDiagnosticsUiState();
  const pending: ViewerHiZDiagnosticsCaptureToken | undefined = ui.beginCapture(7);
  assert.ok(pending);
  ui.setEnabled(false);
  assert.equal(ui.snapshot().pendingReadbacks, 0);
  assert.equal(ui.beginCapture(8), undefined);
  assert.equal(ui.acceptResult(pending, sample(7)), 'stale');
  assert.equal(ui.snapshot().availability, 'disabled');
});
