import { runViewerCsmFrameGate, type ViewerCsmFrameGateInput } from './lighting/viewer-csm-frame-gate.ts';
import { decideTerraSpecularIblViewerFrame, type TerraSpecularIblViewerFrameConditions } from '../lighting/environment/specular-ibl-viewer-runtime.ts';

export interface ViewerFrameRoutingInput {
  readonly csm: ViewerCsmFrameGateInput;
  readSpecular(): TerraSpecularIblViewerFrameConditions;
  readonly timestamp: number;
  /** Checks scene, device and closing state captured at the frame boundary. */
  isCurrent(): boolean;
  publishSpecular(enabled: boolean, reason?: string): void;
  uploadUniforms(): void;
  selectPunctual(): void;
  updatePunctual(): Promise<void>;
  hizRequested(): boolean;
  lodRequested(): boolean;
  renderLod(timestamp: number): Promise<boolean>;
  disableLod(): void;
  reconcileStaticHiZ(): { readonly mode: 'hiz' | 'building' | 'direct'; readonly error?: string; readonly reasons: readonly string[] } | undefined;
  bloomBlocked(): boolean;
  edgeAaBlocked(): boolean;
  renderStaticHiZ(): boolean;
  hasClusterScene(): boolean;
  setHiZStatus(message: string): void;
}
export type ViewerFrameRoutingResult = 'submitted' | 'hold' | 'stale' | 'direct';

/**
 * Routes one prepared frame through CSM, punctual state, Hi-Z and direct fallback.
 * The caller owns direct submission and frame scheduling.
 */
export async function routeViewerFrame(input: ViewerFrameRoutingInput): Promise<ViewerFrameRoutingResult> {
  const csm = runViewerCsmFrameGate(input.csm);
  if (csm.mode === 'submitted') {
    input.selectPunctual();
    await input.updatePunctual();
    return input.isCurrent() ? 'submitted' : 'stale';
  }
  if (csm.mode === 'hold') return 'hold';

  const specular = decideTerraSpecularIblViewerFrame(input.readSpecular());
  input.publishSpecular(specular.enabled, specular.reason);
  input.uploadUniforms();
  input.selectPunctual();
  await input.updatePunctual();
  if (!input.isCurrent()) return 'stale';

  if (input.hizRequested() && input.lodRequested()) {
    const submitted = await input.renderLod(input.timestamp);
    if (!input.isCurrent()) return 'stale';
    if (!input.hizRequested() || !input.lodRequested()) input.disableLod();
    else if (submitted) return 'submitted';
  } else {
    input.disableLod();
  }
  const activation = input.reconcileStaticHiZ();
  if (input.hizRequested() && !input.lodRequested()) {
    if (input.bloomBlocked()) input.setHiZStatus('Direct fallback · disable Bloom while Hi-Z is requested.');
    else if (input.edgeAaBlocked()) input.setHiZStatus('Direct fallback · disable edge smoothing while Hi-Z is requested.');
    else if (activation?.mode === 'hiz' && input.renderStaticHiZ()) return 'submitted';
    else if (activation?.mode === 'building') input.setHiZStatus('Preparing bounded current-frame depth/pyramid resources · direct rendering continues.');
    else if (activation?.mode === 'direct') input.setHiZStatus('Direct fallback · ' + (activation.error ?? activation.reasons.join(', ')));
  } else if (!input.hizRequested()) {
    input.setHiZStatus(input.hasClusterScene() ? 'Disabled · source direct rendering.' : 'Unavailable until a static OPAQUE clustered scene is loaded.');
  }
  return input.isCurrent() ? 'direct' : 'stale';
}
