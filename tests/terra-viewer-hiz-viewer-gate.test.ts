import assert from 'node:assert/strict';
import test from 'node:test';
import {
  evaluateViewerHiZViewerGate,
  type ViewerHiZViewerGateInput,
} from '../src/terra/viewer/geometry/viewer-hiz-viewer-gate.ts';

function eligibleInput(overrides: Partial<ViewerHiZViewerGateInput> = {}): ViewerHiZViewerGateInput {
  return {
    requested: true,
    sceneReady: true,
    chainReady: true,
    canvasWidth: 1280,
    canvasHeight: 720,
    chainWidth: 1280,
    chainHeight: 720,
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

test('viewer Hi-Z policy is opt-in and permits only a current static direct path', () => {
  assert.deepEqual(
    evaluateViewerHiZViewerGate(eligibleInput({ requested: false })),
    { enabled: false, reasons: ['not-requested'] },
  );
  assert.deepEqual(evaluateViewerHiZViewerGate(eligibleInput()), { enabled: true, reasons: [] });
});

test('viewer Hi-Z policy reports resource and viewport failures for direct fallback', () => {
  assert.deepEqual(
    evaluateViewerHiZViewerGate(eligibleInput({
      chainReady: false,
      chainWidth: 640,
      canvasWidth: 1280,
    })),
    { enabled: false, reasons: ['chain-unavailable', 'viewport-mismatch'] },
  );
  assert.deepEqual(
    evaluateViewerHiZViewerGate(eligibleInput({ canvasHeight: Number.NaN })),
    { enabled: false, reasons: ['invalid-viewport'] },
  );
  assert.throws(
    () => evaluateViewerHiZViewerGate(null as unknown as ViewerHiZViewerGateInput),
    TypeError,
  );
});

test('viewer Hi-Z policy blocks mismatched content, animation, and secondary/accelerated passes', () => {
  const result = evaluateViewerHiZViewerGate(eligibleInput({
    hasAnimatedNodeTransforms: true,
    hasSkinnedGeometry: true,
    hasMorphedGeometry: true,
    allVisibleMaterialsOpaque: false,
    ssaoActive: true,
    shadowsActive: true,
    drawMode: 'cluster',
    clusterCullingActive: true,
    workgroupCompactionActive: true,
    lodActive: true,
    depthColorGeometryConsistent: false,
    cameraSnapshotConsistent: false,
  }));
  assert.deepEqual(result, {
    enabled: false,
    reasons: [
      'animated-transforms', 'skinned-geometry', 'morphed-geometry',
      'non-opaque-materials', 'ssao-active', 'shadows-active',
      'non-direct-draw', 'cluster-culling-active', 'workgroup-compaction-active',
      'lod-active', 'depth-color-geometry-mismatch', 'camera-snapshot-mismatch',
    ],
  });
});
