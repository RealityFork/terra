import type { ViewerCsmEligibilityInput } from './viewer-csm-eligibility.ts';
import type { ViewerCsmCasterBoundsFrame } from './viewer-csm-caster-bounds-lifecycle.ts';
import type { ViewerCsmController, ViewerCsmFramePlan } from './viewer-cascaded-shadow-controller.ts';
import { submitViewerCsmFrame, type ViewerCsmFrameSubmissionInput } from './viewer-csm-frame-submission.ts';

export interface ViewerCsmFrameGateInput {
  readonly eligibility: ViewerCsmEligibilityInput;
  readonly sceneGeneration: number;
  readonly previousCsmActive: boolean;
  readonly csmRequested: boolean;
  readonly shadowsRequested: boolean;
  readonly csmBlockReason?: string;
  readonly directionalReady: boolean;
  readonly hizRequested: boolean;
  readonly splitPending: boolean;
  readonly controller?: ViewerCsmController;
  readonly canSubmit: boolean;
  resolveBounds(generation: number, eligibility: ViewerCsmEligibilityInput): ViewerCsmCasterBoundsFrame;
  setCsmActive(active: boolean): void;
  setDirectionalActive(active: boolean): void;
  updateDrawModeControls(): void;
  /** Reconcile and disable Hi-Z immediately when directional shadows become active. */
  disableHiZ(): void;
  setStatus(message: string): void;
  /** Upload scene uniforms before entering the recoverable CSM submission branch. */
  beforeSubmission(): void;
  makeSubmission(bounds: ViewerCsmCasterBoundsFrame): ViewerCsmFrameSubmissionInput;
  describeSubmitted(plan: ViewerCsmFramePlan, bounds: ViewerCsmCasterBoundsFrame): string;
  /** Restore hard-box9/fraction-zero when the failed split mode requires it. */
  rollbackSplit(error: unknown): void;
  /** Disable CSM and expose the single-map fallback reason. */
  disableFailedCsm(error: unknown): void;
}
export type ViewerCsmFrameGateResult =
  | Readonly<{ mode: 'hold' }>
  | Readonly<{ mode: 'submitted'; plan: ViewerCsmFramePlan }>
  | Readonly<{ mode: 'continue' }>;

/** Resolve CSM gates and submit before any later punctual/Hi-Z frame work. */
export function runViewerCsmFrameGate(input: ViewerCsmFrameGateInput): ViewerCsmFrameGateResult {
  const bounds = input.resolveBounds(input.sceneGeneration, input.eligibility);
  const active = input.shadowsRequested && input.csmRequested && !input.csmBlockReason;
  const directional = input.shadowsRequested && input.directionalReady && !active;
  input.setCsmActive(active);
  input.controller?.setEnabled(active);
  if (input.previousCsmActive !== active) input.updateDrawModeControls();
  input.setDirectionalActive(directional);
  if ((active || directional) && input.hizRequested) input.disableHiZ();
  if (input.csmRequested && !active) {
    input.setStatus(input.csmBlockReason ?? 'Enable the directional-shadow checkbox to use CSM.');
  }
  if (active && input.splitPending) {
    input.setStatus('CSM pipeline/fits are switching; holding the previous submitted frame until both are ready.');
    return { mode: 'hold' };
  }
  if (!active || !input.controller || !input.canSubmit) return { mode: 'continue' };
  input.beforeSubmission();
  try {
    const plan = submitViewerCsmFrame(input.makeSubmission(bounds));
    if (plan) {
      input.setStatus(input.describeSubmitted(plan, bounds));
      return { mode: 'submitted', plan };
    }
    input.setCsmActive(false);
    input.setDirectionalActive(input.shadowsRequested && input.directionalReady);
  } catch (error) {
    input.rollbackSplit(error);
    input.setCsmActive(false);
    input.disableFailedCsm(error);
    input.setDirectionalActive(input.shadowsRequested && input.directionalReady);
  }
  return { mode: 'continue' };
}
