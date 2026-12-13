/**
 * Experimental CPU alpha mip preparation for glTF MASK materials.
 *
 * Each unscaled lower mip is area-filtered from the previous unscaled level,
 * then one scalar is applied to its alpha values so its threshold coverage is
 * as close as its discrete texel count allows to the base-level coverage.
 *
 * This does not preserve spatial shape, color/alpha association, or coverage
 * after material/vertex alpha factors. Feed the effective alpha samples that
 * the MASK comparison should cover. It is not appropriate for OPAQUE/BLEND
 * textures and is not wired into Terra's normal texture upload path.
 */

export const MAX_TERRA_MASK_ALPHA_MIP_TEXELS = 4 * 1024 * 1024;

export interface TerraMaskAlphaMipLevel {
  readonly width: number;
  readonly height: number;
  /** Straight alpha in [0, 1], after per-level coverage scaling. */
  readonly alpha: Float32Array;
  /** Alpha >= cutoff texel fraction in this discrete mip. */
  readonly coverage: number;
  /** Base-level coverage target; quantization can make it unreachable. */
  readonly targetCoverage: number;
  /** Multiplier applied to this level's unscaled alpha values before clamping. */
  readonly alphaScale: number;
}

export interface TerraMaskAlphaMipOptions {
  /** Maximum sum of texels across returned levels. Defaults to 4,194,304. */
  readonly maxMipTexels?: number;
}

export class TerraMaskAlphaMipError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraMaskAlphaMipError';
  }
}

function validateDimension(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || (value as number) <= 0) {
    throw new TerraMaskAlphaMipError(label + ' must be a positive safe integer');
  }
  return value as number;
}

function countCoverage(alpha: Float32Array, cutoff: number): number {
  let covered = 0;
  for (let index = 0; index < alpha.length; index += 1) {
    if (alpha[index]! >= cutoff) covered += 1;
  }
  return covered;
}

function nextDimensions(width: number, height: number): [number, number] {
  return [Math.max(1, Math.floor(width / 2)), Math.max(1, Math.floor(height / 2))];
}

/** Generate an area-weighted lower alpha mip without applying coverage scaling. */
function downsampleArea(
  source: Float32Array,
  sourceWidth: number,
  sourceHeight: number,
  width: number,
  height: number,
): Float32Array {
  const output = new Float32Array(width * height);
  const scaleX = sourceWidth / width;
  const scaleY = sourceHeight / height;
  for (let y = 0; y < height; y += 1) {
    const startY = y * scaleY;
    const endY = (y + 1) * scaleY;
    const firstY = Math.floor(startY);
    const lastY = Math.ceil(endY);
    for (let x = 0; x < width; x += 1) {
      const startX = x * scaleX;
      const endX = (x + 1) * scaleX;
      const firstX = Math.floor(startX);
      const lastX = Math.ceil(endX);
      let sum = 0;
      let totalWeight = 0;
      for (let sourceY = firstY; sourceY < lastY; sourceY += 1) {
        const weightY = Math.max(
          Math.min(endY, sourceY + 1) - Math.max(startY, sourceY),
          0,
        );
        for (let sourceX = firstX; sourceX < lastX; sourceX += 1) {
          const weightX = Math.max(
            Math.min(endX, sourceX + 1) - Math.max(startX, sourceX),
            0,
          );
          const weight = weightX * weightY;
          sum += source[sourceY * sourceWidth + sourceX]! * weight;
          totalWeight += weight;
        }
      }
      output[y * width + x] = totalWeight > 0 ? sum / totalWeight : 0;
    }
  }
  return output;
}

function selectCoverageScale(
  unscaled: Float32Array,
  cutoff: number,
  desiredCoverage: number,
): { scale: number; alpha: Float32Array; coverage: number } {
  if (cutoff === 0) {
    const alpha = unscaled.slice();
    return { scale: 1, alpha, coverage: 1 };
  }
  if (desiredCoverage <= 0) {
    return { scale: 0, alpha: new Float32Array(unscaled.length), coverage: 0 };
  }

  const sorted = unscaled.slice();
  sorted.sort((a, b) => b - a);
  const desiredCount = Math.min(
    Math.round(desiredCoverage * unscaled.length),
    unscaled.length,
  );

  // Scaling cannot make exact zero alpha values pass a positive cutoff. Among
  // reachable counts, choose the group boundary nearest the desired count.
  let positiveCount = 0;
  while (positiveCount < sorted.length && sorted[positiveCount]! > 0) positiveCount += 1;
  let coveredCount = 0;
  let bestCount = 0;
  let bestDifference = Math.abs(desiredCount);
  while (coveredCount < positiveCount) {
    const value = sorted[coveredCount]!;
    let next = coveredCount + 1;
    while (next < positiveCount && sorted[next] === value) next += 1;
    const difference = Math.abs(next - desiredCount);
    if (difference < bestDifference) {
      bestCount = next;
      bestDifference = difference;
    }
    coveredCount = next;
  }

  if (bestCount === 0) {
    return { scale: 0, alpha: new Float32Array(unscaled.length), coverage: 0 };
  }

  const includedAlpha = sorted[bestCount - 1]!;
  const excludedAlpha = bestCount < positiveCount ? sorted[bestCount]! : 0;
  const minimumScale = cutoff / includedAlpha;
  const maximumScale = excludedAlpha > 0 ? cutoff / excludedAlpha : Number.POSITIVE_INFINITY;
  const scale = Number.isFinite(maximumScale)
    ? minimumScale + (maximumScale - minimumScale) * 0.5
    : minimumScale;

  const alpha = new Float32Array(unscaled.length);
  for (let index = 0; index < unscaled.length; index += 1) {
    alpha[index] = Math.min(1, unscaled[index]! * scale);
  }
  return {
    scale,
    alpha,
    coverage: countCoverage(alpha, cutoff) / alpha.length,
  };
}

/**
 * Create a bounded area-filtered alpha mip chain with best-effort alpha
 * coverage preservation relative to the base-level cutoff coverage.
 *
 * The base input is copied and validated as normalized alpha. Every lower mip
 * uses NPOT-safe area-weighted filtering, then independently scales its alpha
 * values. Because coverage is a discrete fraction, small mips can only match
 * rounded texel counts; zero alpha cannot be scaled above the cutoff. Cutoff
 * zero trivially covers every texel; cutoff one uses inclusive alpha >= 1.
 *
 * Output arrays contain straight alpha only. Returned texel cap counts all
 * output levels; one sort scratch and temporary unscaled mip are also allocated.
 * The cutoff is rounded to Float32 before coverage is measured, matching the
 * viewer's f32 material uniform. This helper does not color-filter RGBA pixels,
 * premultiply RGB, or preserve masked silhouette shape. Use only for an explicit
 * MASK-specific path.
 */
export function createTerraMaskAlphaMipChain(
  sourceAlpha: ArrayLike<number>,
  widthValue: number,
  heightValue: number,
  cutoffValue: number,
  options: TerraMaskAlphaMipOptions = {},
): readonly TerraMaskAlphaMipLevel[] {
  const width = validateDimension(widthValue, 'width');
  const height = validateDimension(heightValue, 'height');
  if (sourceAlpha === null || typeof sourceAlpha !== 'object' ||
      !Number.isSafeInteger(sourceAlpha.length) || sourceAlpha.length !== width * height) {
    throw new TerraMaskAlphaMipError('sourceAlpha length must equal width × height');
  }
  if (typeof cutoffValue !== 'number' || !Number.isFinite(cutoffValue) || cutoffValue < 0) {
    throw new TerraMaskAlphaMipError('cutoff must be a finite non-negative number');
  }
  const shaderCutoff = Math.fround(cutoffValue);
  if (!Number.isFinite(shaderCutoff)) {
    throw new TerraMaskAlphaMipError('cutoff must remain finite when converted to Float32');
  }
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new TerraMaskAlphaMipError('options must be an object');
  }
  const maxMipTexels = options.maxMipTexels ?? MAX_TERRA_MASK_ALPHA_MIP_TEXELS;
  if (!Number.isSafeInteger(maxMipTexels) || maxMipTexels < 1) {
    throw new TerraMaskAlphaMipError('maxMipTexels must be a positive safe integer');
  }

  let totalTexels = 0;
  let levelWidth = width;
  let levelHeight = height;
  while (true) {
    const levelTexels = levelWidth * levelHeight;
    if (!Number.isSafeInteger(levelTexels) || !Number.isSafeInteger(totalTexels + levelTexels)) {
      throw new TerraMaskAlphaMipError('mipmap dimensions exceed safe integer limits');
    }
    totalTexels += levelTexels;
    if (totalTexels > maxMipTexels) {
      throw new TerraMaskAlphaMipError(
        'alpha mip output exceeds maxMipTexels ' + maxMipTexels,
      );
    }
    if (levelWidth === 1 && levelHeight === 1) break;
    [levelWidth, levelHeight] = nextDimensions(levelWidth, levelHeight);
  }

  const base = new Float32Array(width * height);
  for (let index = 0; index < base.length; index += 1) {
    const value = sourceAlpha[index];
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
      throw new TerraMaskAlphaMipError('sourceAlpha[' + index + '] must be finite and in [0, 1]');
    }
    base[index] = value;
  }

  const targetCoverage = countCoverage(base, shaderCutoff) / base.length;
  const levels: TerraMaskAlphaMipLevel[] = [];
  const baseLevel = base.slice();
  levels.push(Object.freeze({
    width,
    height,
    alpha: baseLevel,
    coverage: targetCoverage,
    targetCoverage,
    alphaScale: 1,
  }));

  let rawLevel: Float32Array<ArrayBufferLike> = base;
  let rawWidth = width;
  let rawHeight = height;
  while (rawWidth !== 1 || rawHeight !== 1) {
    const [nextWidth, nextHeight] = nextDimensions(rawWidth, rawHeight);
    const unscaled = downsampleArea(rawLevel, rawWidth, rawHeight, nextWidth, nextHeight);
    const adjusted = selectCoverageScale(unscaled, shaderCutoff, targetCoverage);
    levels.push(Object.freeze({
      width: nextWidth,
      height: nextHeight,
      alpha: adjusted.alpha,
      coverage: adjusted.coverage,
      targetCoverage,
      alphaScale: adjusted.scale,
    }));
    rawLevel = unscaled;
    rawWidth = nextWidth;
    rawHeight = nextHeight;
  }

  return Object.freeze(levels);
}
