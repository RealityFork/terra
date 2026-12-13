/**
 * Pure opt-in gate for the first GLB viewer Hi-Z path.
 *
 * This deliberately describes a narrow mode. The caller must keep the ordinary
 * direct renderer available whenever this gate is disabled or frame encoding
 * fails; this helper never changes viewer state or GPU resources.
 */
export type ViewerHiZViewerBlockReason =
  | 'not-requested'
  | 'scene-unavailable'
  | 'chain-unavailable'
  | 'invalid-viewport'
  | 'viewport-mismatch'
  | 'animated-transforms'
  | 'skinned-geometry'
  | 'morphed-geometry'
  | 'non-opaque-materials'
  | 'ssao-active'
  | 'shadows-active'
  | 'non-direct-draw'
  | 'cluster-culling-active'
  | 'workgroup-compaction-active'
  | 'lod-active'
  | 'depth-color-geometry-mismatch'
  | 'camera-snapshot-mismatch';

export interface ViewerHiZViewerGateInput {
  /** Explicit user opt-in. The default UI state should supply false. */
  readonly requested: boolean;
  readonly sceneReady: boolean;
  readonly chainReady: boolean;
  readonly canvasWidth: number;
  readonly canvasHeight: number;
  readonly chainWidth: number;
  readonly chainHeight: number;
  readonly hasAnimatedNodeTransforms: boolean;
  readonly hasSkinnedGeometry: boolean;
  readonly hasMorphedGeometry: boolean;
  /** First viewer slice requires every visible draw to be OPAQUE. */
  readonly allVisibleMaterialsOpaque: boolean;
  readonly ssaoActive: boolean;
  readonly shadowsActive: boolean;
  readonly drawMode: 'direct' | 'cluster' | 'workgroup';
  readonly clusterCullingActive: boolean;
  readonly workgroupCompactionActive: boolean;
  readonly lodActive: boolean;
  /** True only when depth and color passes use the same instance geometry/transform. */
  readonly depthColorGeometryConsistent: boolean;
  /** True only when the current color pass and depth pass use the same clip matrix snapshot. */
  readonly cameraSnapshotConsistent: boolean;
}

export interface ViewerHiZViewerGateResult {
  readonly enabled: boolean;
  readonly reasons: readonly ViewerHiZViewerBlockReason[];
}

/**
 * Returns all blockers for requested Hi-Z rendering. Resource/setup failure,
 * unsupported scene features, or a viewport mismatch must leave direct rendering
 * selected. Camera motion is allowed when both passes consume the same current
 * matrix snapshot; animated node transforms are excluded because the current
 * chain's cluster bounds are scene-static.
 */
export function evaluateViewerHiZViewerGate(input: ViewerHiZViewerGateInput): ViewerHiZViewerGateResult {
  if (!input || typeof input !== 'object') {
    throw new TypeError('ViewerHiZViewerGateInput is required');
  }
  if (!input.requested) {
    return Object.freeze({ enabled: false, reasons: Object.freeze(['not-requested'] as const) });
  }

  const reasons: ViewerHiZViewerBlockReason[] = [];
  if (!input.sceneReady) reasons.push('scene-unavailable');
  if (!input.chainReady) reasons.push('chain-unavailable');

  const canvasValid = Number.isSafeInteger(input.canvasWidth) && input.canvasWidth > 0 &&
    Number.isSafeInteger(input.canvasHeight) && input.canvasHeight > 0;
  const chainValid = Number.isSafeInteger(input.chainWidth) && input.chainWidth > 0 &&
    Number.isSafeInteger(input.chainHeight) && input.chainHeight > 0;
  if (!canvasValid || !chainValid) reasons.push('invalid-viewport');
  else if (input.canvasWidth !== input.chainWidth || input.canvasHeight !== input.chainHeight) {
    reasons.push('viewport-mismatch');
  }

  if (input.hasAnimatedNodeTransforms) reasons.push('animated-transforms');
  if (input.hasSkinnedGeometry) reasons.push('skinned-geometry');
  if (input.hasMorphedGeometry) reasons.push('morphed-geometry');
  if (!input.allVisibleMaterialsOpaque) reasons.push('non-opaque-materials');
  if (input.ssaoActive) reasons.push('ssao-active');
  if (input.shadowsActive) reasons.push('shadows-active');
  if (input.drawMode !== 'direct') reasons.push('non-direct-draw');
  if (input.clusterCullingActive) reasons.push('cluster-culling-active');
  if (input.workgroupCompactionActive) reasons.push('workgroup-compaction-active');
  if (input.lodActive) reasons.push('lod-active');
  if (!input.depthColorGeometryConsistent) reasons.push('depth-color-geometry-mismatch');
  if (!input.cameraSnapshotConsistent) reasons.push('camera-snapshot-mismatch');

  return Object.freeze({
    enabled: reasons.length === 0,
    reasons: Object.freeze(reasons),
  });
}
