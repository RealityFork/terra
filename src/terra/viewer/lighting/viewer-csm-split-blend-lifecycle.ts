import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';
import {
  resolveTerraViewerCsmSplitBlendSelection,
  type TerraViewerCsmSplitBlendPipelineSets,
  type TerraViewerCsmSplitBlendSelection,
} from './viewer-csm-split-blend-mode.ts';

export type TerraViewerCsmSplitBlendRequestResult<T> =
  | { readonly status: 'committed'; readonly active: TerraViewerCsmSplitBlendSelection<T> }
  | { readonly status: 'failed'; readonly active: TerraViewerCsmSplitBlendSelection<T>; readonly reason: string }
  | { readonly status: 'stale' | 'disposed'; readonly active: TerraViewerCsmSplitBlendSelection<T> };

/**
 * Coordinates a prepared shader/pipeline choice with the controller's receiver
 * fit fraction. Reconfigure callbacks are serialized so a late older commit
 * cannot overwrite a newer request. The previous active pair remains published
 * while a request is pending or fails; callers should skip CSM frame submission
 * while pending is set. Stale completions cannot publish after a newer UI choice.
 *
 * The callback must preserve other controller fields and resolve true only once
 * the controller has committed the requested fraction. Callers must generation-
 * check asynchronous pipeline builds before calling request(), so an older build
 * cannot become a newer lifecycle request when it resolves late. On device loss or
 * teardown, callers must invalidate this lifecycle and dispose the controller;
 * dispose() prevents queued callbacks/publication but cannot cancel a callback
 * that has already begun.
 */
export class TerraViewerCsmSplitBlendLifecycle<TPipelineGroup> {
  private revision = 0;
  private disposed = false;
  private pendingValue: TerraViewerCsmSplitBlendSelection<TPipelineGroup> | undefined;
  private reconfigureSerial: Promise<void> = Promise.resolve();
  private activeValue: TerraViewerCsmSplitBlendSelection<TPipelineGroup>;

  constructor(box9HardSplitPipelineGroup: TPipelineGroup) {
    this.activeValue = {
      requestedPattern: 'box9',
      requestedFraction: 0,
      activePattern: 'box9',
      activeFraction: 0,
      pipeline: box9HardSplitPipelineGroup,
      fellBack: false,
    };
  }

  get active(): TerraViewerCsmSplitBlendSelection<TPipelineGroup> {
    return this.activeValue;
  }

  get pending(): TerraViewerCsmSplitBlendSelection<TPipelineGroup> | undefined {
    return this.pendingValue;
  }

  private reconfigureAtRevision(
    revision: number,
    fraction: number,
    callback: (activeOverlapFraction: number) => Promise<boolean>,
  ): Promise<{ readonly status: 'stale' } | { readonly status: 'settled'; readonly committed: boolean }> {
    const operation = this.reconfigureSerial.then(async () => {
      if (this.disposed || revision !== this.revision) return { status: 'stale' as const };
      return { status: 'settled' as const, committed: await callback(fraction) };
    });
    this.reconfigureSerial = operation.then(() => undefined, () => undefined);
    return operation;
  }

  async request(
    requestedPattern: TerraDirectionalShadowPcfPattern,
    requestedFraction: number,
    pipelines: TerraViewerCsmSplitBlendPipelineSets<TPipelineGroup>,
    reconfigureController: (activeOverlapFraction: number) => Promise<boolean>,
  ): Promise<TerraViewerCsmSplitBlendRequestResult<TPipelineGroup>> {
    if (this.disposed) return { status: 'disposed', active: this.activeValue };

    const candidate = resolveTerraViewerCsmSplitBlendSelection(
      requestedPattern,
      requestedFraction,
      pipelines,
    );
    if (candidate.pipeline === undefined) {
      const requestRevision = ++this.revision;
      const hadPendingRequest = this.pendingValue !== undefined;
      if (hadPendingRequest) {
        try {
          const restoration = await this.reconfigureAtRevision(
            requestRevision,
            this.activeValue.activeFraction,
            reconfigureController,
          );
          if (this.disposed) return { status: 'disposed', active: this.activeValue };
          if (restoration.status === 'stale' || requestRevision !== this.revision) {
            return { status: 'stale', active: this.activeValue };
          }
          if (!restoration.committed) {
            this.pendingValue = undefined;
            return {
              status: 'failed',
              active: this.activeValue,
              reason: 'controller could not retain the active overlap fraction while no candidate pipeline was available',
            };
          }
          this.pendingValue = undefined;
        } catch (error) {
          if (this.disposed) return { status: 'disposed', active: this.activeValue };
          if (requestRevision !== this.revision) return { status: 'stale', active: this.activeValue };
          this.pendingValue = undefined;
          return {
            status: 'failed',
            active: this.activeValue,
            reason: error instanceof Error ? error.message : String(error),
          };
        }
      }
      return {
        status: 'failed',
        active: this.activeValue,
        reason: candidate.fallbackReason ?? 'no complete CSM pipeline group is available',
      };
    }

    const requestRevision = ++this.revision;
    const hadPendingRequest = this.pendingValue !== undefined;
    this.pendingValue = candidate;

    // A pattern-only change shares the currently active receiver fits. If an
    // earlier fraction update is pending, still enqueue a new controller
    // request so that the controller's own latest-wins policy is superseded.
    if (!hadPendingRequest && candidate.activeFraction === this.activeValue.activeFraction) {
      this.activeValue = candidate;
      this.pendingValue = undefined;
      return { status: 'committed', active: this.activeValue };
    }

    let committed: boolean;
    try {
      const result = await this.reconfigureAtRevision(
        requestRevision,
        candidate.activeFraction,
        reconfigureController,
      );
      if (result.status === 'stale') {
        return { status: this.disposed ? 'disposed' : 'stale', active: this.activeValue };
      }
      committed = result.committed;
    } catch (error) {
      if (requestRevision !== this.revision || this.disposed) {
        return { status: this.disposed ? 'disposed' : 'stale', active: this.activeValue };
      }
      this.pendingValue = undefined;
      return {
        status: 'failed',
        active: this.activeValue,
        reason: error instanceof Error ? error.message : String(error),
      };
    }

    if (this.disposed) return { status: 'disposed', active: this.activeValue };
    if (requestRevision !== this.revision) return { status: 'stale', active: this.activeValue };

    this.pendingValue = undefined;
    if (!committed) {
      return {
        status: 'failed',
        active: this.activeValue,
        reason: 'controller did not commit overlap fraction ' + candidate.activeFraction,
      };
    }
    this.activeValue = candidate;
    return { status: 'committed', active: this.activeValue };
  }

  dispose(): void {
    if (this.disposed) return;
    this.revision += 1;
    this.disposed = true;
    this.pendingValue = undefined;
  }
}
