import type { CascadedShadowWorldAabb } from '../../lighting/shadows/cascaded-shadow-caster-expansion.ts';
import {
  deriveViewerCsmWorldCasterBounds,
  type ViewerCsmStaticSceneBoundsInput,
  type ViewerCsmWorldCasterBoundsResult,
} from './viewer-cascaded-shadow-caster-bounds.ts';
import {
  viewerCsmBlockReason,
  type ViewerCsmEligibilityInput,
} from './viewer-csm-eligibility.ts';
import type { ViewerCsmFramePlan } from './viewer-cascaded-shadow-controller.ts';

export type ViewerCsmCasterBoundsFrame =
  | {
      readonly status: 'ready';
      readonly bounds: readonly CascadedShadowWorldAabb[];
    }
  | {
      readonly status: 'blocked' | 'baseline-fallback';
      readonly bounds: undefined;
      readonly reason: string;
    };

/**
 * Scene-scoped cache and gate for the existing static OPAQUE bounds adapter.
 *
 * Call beginScene() when the selected/imported scene changes, then prepare()
 * once after its static transforms and imported geometry are final. resolveFrame()
 * is allocation-free and should run at the existing CSM eligibility decision.
 * It returns no bounds for blocked/fallback input, so callers cannot accidentally
 * submit a partial set. Any scene change or explicit invalidate() drops the cache.
 *
 * The cache assumes the prepared scene is static. Animation, skinning, morphing,
 * singular instance filtering, and unsupported GLTF inputs remain outside this
 * helper's contract. Controller-side fit expansion may still reject otherwise
 * valid AABBs (including Float32-unrepresentable large-coordinate fits); callers
 * must report that baseline fallback does not guarantee off-camera coverage.
 */
export class ViewerCsmCasterBoundsLifecycle {
  private generation = 0;
  private prepared:
    | { readonly generation: number; readonly result: ViewerCsmWorldCasterBoundsResult }
    | undefined;

  beginScene(): number {
    this.generation += 1;
    this.prepared = undefined;
    return this.generation;
  }

  /**
   * Invalidates prepared bounds while keeping the current scene generation.
   * Use if the supposedly static node transforms or source geometry are replaced.
   */
  invalidate(): void {
    this.generation += 1;
    this.prepared = undefined;
  }

  prepare(generation: number, input: ViewerCsmStaticSceneBoundsInput): ViewerCsmWorldCasterBoundsResult {
    if (generation !== this.generation) {
      return {
        status: 'fallback',
        records: [],
        skippedNonOpaquePrimitiveCount: 0,
        scannedSourceVertexCount: 0,
        reason: 'stale scene generation; bounds were not prepared',
      };
    }
    if (this.prepared?.generation === generation) return this.prepared.result;
    const result = deriveViewerCsmWorldCasterBounds(input);
    this.prepared = { generation, result };
    return result;
  }

  resolveFrame(
    generation: number,
    eligibility: ViewerCsmEligibilityInput,
  ): ViewerCsmCasterBoundsFrame {
    const gateReason = viewerCsmBlockReason(eligibility);
    if (gateReason) {
      return { status: 'blocked', bounds: undefined, reason: gateReason };
    }
    if (generation !== this.generation) {
      return {
        status: 'baseline-fallback',
        bounds: undefined,
        reason: 'selected scene changed before static caster bounds were prepared',
      };
    }
    const result = this.prepared?.generation === generation ? this.prepared.result : undefined;
    if (!result) {
      return {
        status: 'baseline-fallback',
        bounds: undefined,
        reason: 'static caster bounds have not been prepared for this scene',
      };
    }
    if (result.status === 'fallback') {
      return { status: 'baseline-fallback', bounds: undefined, reason: result.reason };
    }
    return { status: 'ready', bounds: result.records };
  }

  /** Status text for the full path, including controller-side numerical fallback. */
  describeFrame(
    frame: ViewerCsmCasterBoundsFrame,
    plan?: Pick<ViewerCsmFramePlan, 'casterBoundsStatus' | 'casterBoundsFallbackReason'>,
  ): string {
    if (frame.status === 'blocked') return 'CSM is gated: ' + frame.reason + '.';
    if (frame.status === 'baseline-fallback') {
      return baselineFallbackMessage(frame.reason);
    }
    if (plan?.casterBoundsStatus === 'baseline-fallback') {
      return baselineFallbackMessage(
        plan.casterBoundsFallbackReason ?? 'cascade fit rejected the supplied bounds',
      );
    }
    if (plan?.casterBoundsStatus === 'not-requested') {
      return baselineFallbackMessage('prepared bounds were not passed to the controller for this frame');
    }
    if (plan?.casterBoundsStatus === 'applied') {
      return 'Static caster bounds were included in this frame’s cascade fit; this does not guarantee visible shadow coverage.';
    }
    return 'Static caster bounds are ready; no cascade frame was submitted.';
  }
}

function baselineFallbackMessage(reason: string): string {
  return 'Off-camera caster bounds unavailable; using the baseline cascade fit. This does not guarantee off-camera shadow coverage. ' + reason;
}
