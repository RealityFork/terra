import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';

export interface TerraViewerCsmOverlapPipelineSet<T> {
  /** Float32 fraction compiled into every pipeline in this atomic candidate set. */
  readonly fraction: number;
  /** A missing pattern pipeline is unavailable, never partially substituted. */
  readonly byPattern: Partial<Record<TerraDirectionalShadowPcfPattern, T>>;
}

export interface TerraViewerCsmSplitBlendPipelineSets<T> {
  /** Existing hard-split box9/cross5 pipelines; keep box9 as the rollback baseline. */
  readonly hardSplit: Partial<Record<TerraDirectionalShadowPcfPattern, T>>;
  /** Optional fully-created blend candidate. Its fraction is compiled into WGSL. */
  readonly overlap?: TerraViewerCsmOverlapPipelineSet<T>;
}

export interface TerraViewerCsmSplitBlendSelection<T> {
  readonly requestedPattern: TerraDirectionalShadowPcfPattern;
  readonly requestedFraction: number;
  readonly activePattern: TerraDirectionalShadowPcfPattern;
  readonly activeFraction: number;
  readonly pipeline: T | undefined;
  readonly fellBack: boolean;
  readonly fallbackReason?: string;
}

function checkedFraction(value: number): number {
  const packed = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(packed) || packed < 0 || packed > 0.5) {
    throw new RangeError('CSM overlap fraction must be finite Float32 in [0, 0.5]');
  }
  return packed;
}

/**
 * Resolves UI intent to one complete prepared receiver pipeline.
 *
 * Blend fractions are embedded in generated WGSL, so a request only uses a
 * candidate compiled for the same Float32 fraction. While it is unavailable,
 * selection falls back to the requested filter's hard-split pipeline and then
 * to the box9 baseline. Callers must pass the returned activeFraction to
 * controller.reconfigure; never widen receiver fits if the selected pipeline
 * still uses hard routing. Publish an overlap set only after all of its needed
 * sidedness/material pipelines have been built successfully.
 */
export function resolveTerraViewerCsmSplitBlendSelection<T>(
  requestedPattern: TerraDirectionalShadowPcfPattern,
  requestedFraction: number,
  pipelines: TerraViewerCsmSplitBlendPipelineSets<T>,
): TerraViewerCsmSplitBlendSelection<T> {
  const fraction = checkedFraction(requestedFraction);
  let candidateFraction: number | undefined;
  if (pipelines.overlap !== undefined) {
    // Invalid candidate metadata is treated as unavailable, preserving baseline.
    try {
      candidateFraction = checkedFraction(pipelines.overlap.fraction);
    } catch {
      candidateFraction = undefined;
    }
  }
  const overlapPipeline = fraction > 0 && candidateFraction === fraction
    ? pipelines.overlap?.byPattern[requestedPattern]
    : undefined;
  if (overlapPipeline !== undefined) {
    return {
      requestedPattern,
      requestedFraction: fraction,
      activePattern: requestedPattern,
      activeFraction: fraction,
      pipeline: overlapPipeline,
      fellBack: false,
    };
  }

  const requestedHardPipeline = pipelines.hardSplit[requestedPattern];
  if (requestedHardPipeline !== undefined) {
    const fellBack = fraction > 0;
    return {
      requestedPattern,
      requestedFraction: fraction,
      activePattern: requestedPattern,
      activeFraction: 0,
      pipeline: requestedHardPipeline,
      fellBack,
      ...(fellBack ? { fallbackReason: 'matching overlap pipeline is not ready; using hard-split ' + requestedPattern } : {}),
    };
  }

  const baseline = pipelines.hardSplit.box9;
  return {
    requestedPattern,
    requestedFraction: fraction,
    activePattern: 'box9',
    activeFraction: 0,
    pipeline: baseline,
    fellBack: true,
    fallbackReason: requestedPattern === 'box9'
      ? 'box9 hard-split baseline is unavailable'
      : 'requested CSM pipeline is unavailable; using box9 hard-split baseline',
  };
}
