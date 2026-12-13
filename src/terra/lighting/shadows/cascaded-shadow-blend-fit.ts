import {
  computeCascadedShadowSplits,
  fitPerspectiveCascadeToDirectionalLight,
  type CascadedShadowFit,
  type CascadedShadowSplitConfig,
  type CascadedShadowSplitRange,
  type CascadedShadowSplits,
  type CascadedShadowVec3,
  type PerspectiveShadowCamera,
} from './cascaded-shadow.ts';

export interface CascadedShadowBlendRangeSet {
  readonly splits: CascadedShadowSplits;
  /** Per hard split, half of the full visibility-blend band. */
  readonly halfWidths: readonly number[];
  /** Receiver slices expanded to cover every depth in the visibility blend band. */
  readonly receiverRanges: readonly CascadedShadowSplitRange[];
}

export interface CascadedShadowBlendFitConfig extends CascadedShadowSplitConfig {
  readonly width: number;
  readonly height: number;
  readonly lightDepthPadding?: number;
  /** Same fraction used by createCascadedDirectionalShadowPcfBlendWgsl. */
  readonly overlapFraction: number;
}

export interface CascadedShadowBlendFitSet extends CascadedShadowBlendRangeSet {
  readonly fits: readonly CascadedShadowFit[];
}

/**
 * Expand each receiver slice to cover both sides of the adjacent visibility
 * blend band. The full band at split i is
 * min(previousSpan, nextSpan) * overlapFraction, matching the blend shader.
 *
 * Boundaries and arithmetic used for positive overlap are Float32-quantized to
 * match WGSL's split uniforms. An exact zero fraction returns the original split
 * ranges unchanged, preserving the hard-split fitting inputs byte-for-byte.
 */
export function computeCascadedShadowBlendRanges(
  config: CascadedShadowSplitConfig,
  overlapFraction: number,
): CascadedShadowBlendRangeSet {
  const fraction = Math.fround(overlapFraction);
  if (!Number.isFinite(overlapFraction) || !Number.isFinite(fraction) ||
      fraction < 0 || fraction > 0.5) {
    throw new RangeError('overlapFraction must be finite Float32 in [0,0.5]');
  }
  const splits = computeCascadedShadowSplits(config);
  const count = splits.ranges.length;
  if (fraction === 0 || count === 1) {
    return {
      splits,
      halfWidths: Array.from({ length: Math.max(0, count - 1) }, () => 0),
      receiverRanges: splits.ranges,
    };
  }

  const shaderBoundaries = splits.boundaries.map(value => Math.fround(value));
  for (let index = 0; index < shaderBoundaries.length; index += 1) {
    const current = shaderBoundaries[index]!;
    if (!Number.isFinite(current) || !(current > 0) ||
        (index > 0 && !(current > shaderBoundaries[index - 1]!))) {
      throw new RangeError('cascade boundaries must remain strictly increasing as Float32 values');
    }
  }
  const halfFraction = Math.fround(fraction * 0.5);
  const halfWidths: number[] = [];
  for (let splitIndex = 1; splitIndex < count; splitIndex += 1) {
    const previousSpan = Math.fround(shaderBoundaries[splitIndex]! - shaderBoundaries[splitIndex - 1]!);
    const nextSpan = Math.fround(shaderBoundaries[splitIndex + 1]! - shaderBoundaries[splitIndex]!);
    const smallerSpan = Math.min(previousSpan, nextSpan);
    const halfWidth = Math.fround(halfFraction * smallerSpan);
    if (!Number.isFinite(halfWidth) || halfWidth < 0 || !(smallerSpan > 0)) {
      throw new RangeError('cascade overlap band is not representable as Float32');
    }
    halfWidths.push(halfWidth);
  }

  const receiverRanges: CascadedShadowSplitRange[] = splits.ranges.map((range, index) => ({
    index: range.index,
    nearDistance: index === 0
      ? range.nearDistance
      : Math.fround(shaderBoundaries[index]! - halfWidths[index - 1]!),
    farDistance: index === count - 1
      ? range.farDistance
      : Math.fround(shaderBoundaries[index + 1]! + halfWidths[index]!),
  }));
  for (const range of receiverRanges) {
    if (!Number.isFinite(range.nearDistance) || !Number.isFinite(range.farDistance) ||
        !(range.farDistance > range.nearDistance)) {
      throw new RangeError('expanded cascade receiver range is invalid');
    }
  }
  return { splits, halfWidths, receiverRanges };
}

/** Build shadow-map fits for slices widened to contain both maps in each blend band. */
export function fitCascadedShadowBlendMaps(
  camera: PerspectiveShadowCamera,
  lightDirection: CascadedShadowVec3,
  config: CascadedShadowBlendFitConfig,
): CascadedShadowBlendFitSet {
  const { receiverRanges, ...rangeSet } = computeCascadedShadowBlendRanges(config, config.overlapFraction);
  const fits = receiverRanges.map(range => fitPerspectiveCascadeToDirectionalLight(
    camera,
    lightDirection,
    {
      width: config.width,
      height: config.height,
      nearDistance: range.nearDistance,
      farDistance: range.farDistance,
      lightDepthPadding: config.lightDepthPadding,
    },
  ));
  return { ...rangeSet, receiverRanges, fits };
}
