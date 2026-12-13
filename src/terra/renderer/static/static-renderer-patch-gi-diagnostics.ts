/**
 * Bounded public-status adapter for the static renderer's opt-in GI timings.
 *
 * It does not map or wait for GPU buffers. The renderer supplies the latest
 * submit status and already-polled coordinator results; this adapter only
 * translates lifecycle/status vocabulary and retains at most one frame status.
 */
import type {
  TerraPatchGiGpuDiagnosticsFrameStatus,
  TerraPatchGiGpuDiagnosticsPollResult,
} from '../../gi/patch/patch-gi-gpu-diagnostics.ts';

type AvailableDiagnostics = Extract<TerraPatchGiGpuDiagnosticsPollResult, { readonly status: 'available' }>;

export type TerraStaticRendererPatchGiDiagnosticsContext = {
  readonly rendererState: 'ready' | 'lost' | 'disposed';
  readonly patchGiState: 'idle' | 'ready' | 'unsupported' | 'lost' | 'disposed';
  readonly reason?: string | null;
};

export type TerraStaticRendererPatchGiDiagnosticsStatus =
  | { readonly state: 'disabled' }
  | { readonly state: 'idle' }
  | { readonly state: 'unsupported'; readonly reason: string }
  | { readonly state: 'lost'; readonly reason: string }
  | { readonly state: 'disposed' }
  | { readonly state: 'pending'; readonly frameIndex: number }
  | { readonly state: 'dropped'; readonly reason: string }
  | { readonly state: 'unavailable'; readonly frameIndex?: number; readonly reason: string }
  | { readonly state: 'stale'; readonly frameIndex: number; readonly ageFrames: number }
  | {
      readonly state: 'available';
      readonly frameIndex: number;
      readonly unit: 'nanoseconds';
      readonly passes: AvailableDiagnostics['passes'];
    };

/**
 * Keeps only the most recent frame reservation status. Completed results are
 * always supplied by caller polling and are never retained here.
 */
export class TerraStaticRendererPatchGiDiagnosticsAdapter {
  readonly enabled: boolean;
  private latestFrameStatus: TerraPatchGiGpuDiagnosticsFrameStatus | undefined;

  constructor(enabled: boolean) {
    this.enabled = Boolean(enabled);
  }

  recordFrameStatus(status: TerraPatchGiGpuDiagnosticsFrameStatus | undefined): void {
    if (!this.enabled) {
      this.latestFrameStatus = undefined;
      return;
    }
    this.latestFrameStatus = status;
  }

  poll(
    context: TerraStaticRendererPatchGiDiagnosticsContext,
    completed: readonly TerraPatchGiGpuDiagnosticsPollResult[] = [],
  ): readonly TerraStaticRendererPatchGiDiagnosticsStatus[] {
    if (context.rendererState === 'disposed' || context.patchGiState === 'disposed') {
      this.latestFrameStatus = undefined;
      return Object.freeze([{ state: 'disposed' }]);
    }
    if (context.rendererState === 'lost' || context.patchGiState === 'lost') {
      this.latestFrameStatus = undefined;
      return Object.freeze([{ state: 'lost', reason: context.reason ?? 'WebGPU device was lost' }]);
    }
    if (!this.enabled) return Object.freeze([{ state: 'disabled' }]);
    if (context.patchGiState === 'unsupported') {
      this.latestFrameStatus = undefined;
      return Object.freeze([{
        state: 'unsupported',
        reason: context.reason ?? 'Selected scene is outside the supported patch GI subset',
      }]);
    }
    if (context.patchGiState === 'idle') {
      this.latestFrameStatus = undefined;
      return Object.freeze([{ state: 'idle' }]);
    }

    const output: TerraStaticRendererPatchGiDiagnosticsStatus[] = completed.map(result => {
      switch (result.status) {
        case 'available':
          return Object.freeze({
            state: 'available',
            frameIndex: result.frameIndex,
            unit: result.unit,
            passes: result.passes,
          });
        case 'stale':
          return Object.freeze({
            state: 'stale',
            frameIndex: result.frameIndex,
            ageFrames: result.ageFrames,
          });
        case 'unavailable':
          return Object.freeze({
            state: 'unavailable',
            frameIndex: result.frameIndex,
            reason: result.reason,
          });
      }
    });

    const latest = this.latestFrameStatus;
    if (latest) {
      const resolved = 'frameIndex' in latest &&
        completed.some(result => result.frameIndex === latest.frameIndex);
      if (!resolved) output.push(this.translateFrameStatus(latest));
      if (resolved || latest.status !== 'pending') this.latestFrameStatus = undefined;
    }
    if (output.length === 0) output.push(Object.freeze({ state: 'idle' }));
    return Object.freeze(output);
  }

  private translateFrameStatus(
    status: TerraPatchGiGpuDiagnosticsFrameStatus,
  ): TerraStaticRendererPatchGiDiagnosticsStatus {
    switch (status.status) {
      case 'pending':
        return Object.freeze({ state: 'pending', frameIndex: status.frameIndex });
      case 'dropped':
        return Object.freeze({ state: 'dropped', reason: status.reason });
      case 'unavailable':
        return Object.freeze({
          state: 'unavailable',
          reason: status.reason,
        });
    }
  }
}
