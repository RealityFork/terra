import { TERRA_CSM_GPU_MAX_CASCADES } from './cascaded-shadow-gpu.ts';
import { createCascadedDirectionalShadowPcfWgsl } from './cascaded-shadow-filter.ts';
import type { TerraDirectionalShadowPcfPattern } from './directional-shadow-filter.ts';

export interface TerraCascadedVisibilityBlendInput {
  readonly viewDepth: number;
  /** Increasing cascade far depths; the final value is the last cascade limit. */
  readonly splitFarDepths: readonly number[];
  readonly visibilities: readonly number[];
  /** False means this cascade has no valid clip-space coverage for the receiver. */
  readonly valid: readonly boolean[];
  /** Fraction of the smaller adjacent cascade span used as the full transition width. */
  readonly overlapFraction: number;
}

/**
 * CPU oracle for optional visibility-only blending around hard CSM splits.
 * Missing/out-of-coverage cascades are excluded: use the one valid neighbor, or
 * fully lit if neither has coverage. This avoids mixing a valid shadow sample
 * with an invalid map's "lit" sentinel.
 */
export function evaluateTerraCascadedVisibilityBlend(input: TerraCascadedVisibilityBlendInput): number {
  const count = input.splitFarDepths.length;
  if (!Number.isSafeInteger(count) || count < 1 || count > TERRA_CSM_GPU_MAX_CASCADES ||
      input.visibilities.length !== count || input.valid.length !== count) {
    throw new RangeError('split depths, visibility, and valid arrays must match a supported cascade count');
  }
  const viewDepth = Math.fround(input.viewDepth);
  const overlapFraction = Math.fround(input.overlapFraction);
  if (!Number.isFinite(input.viewDepth) || !Number.isFinite(viewDepth)) {
    throw new RangeError('viewDepth must be finite Float32');
  }
  if (!Number.isFinite(input.overlapFraction) || !Number.isFinite(overlapFraction) ||
      overlapFraction < 0 || overlapFraction > 0.5) {
    throw new RangeError('overlapFraction must be in [0,0.5]');
  }
  let previousSplit = 0;
  for (let index = 0; index < count; index += 1) {
    const split = input.splitFarDepths[index]!;
    const f32Split = Math.fround(split);
    const visibility = input.visibilities[index]!;
    if (!Number.isFinite(split) || !Number.isFinite(f32Split) || !(f32Split > previousSplit)) {
      throw new RangeError('splitFarDepths must be strictly increasing positive Float32 values');
    }
    if (!Number.isFinite(visibility) || visibility < 0 || visibility > 1) {
      throw new RangeError('cascade visibility values must be finite and in [0,1]');
    }
    if (typeof input.valid[index] !== 'boolean') {
      throw new RangeError('cascade valid entries must be booleans');
    }
    previousSplit = f32Split;
  }

  for (let index = 0; index < count - 1; index += 1) {
    const split = Math.fround(input.splitFarDepths[index]!);
    const nextSplit = Math.fround(input.splitFarDepths[index + 1]!);
    const currentSpan = Math.fround(split - (index === 0 ? 0 : Math.fround(input.splitFarDepths[index - 1]!)));
    const nextSpan = Math.fround(nextSplit - split);
    const smallerSpan = Math.min(currentSpan, nextSpan);
    const halfWidth = Math.fround(Math.fround(0.5 * overlapFraction) * smallerSpan);
    if (halfWidth > 0 && Math.abs(Math.fround(viewDepth - split)) <= halfWidth) {
      const lowerValid = input.valid[index]!;
      const upperValid = input.valid[index + 1]!;
      if (lowerValid && upperValid) {
        const start = Math.fround(split - halfWidth);
        const fullWidth = Math.fround(2 * halfWidth);
        const t = Math.max(0, Math.min(1, Math.fround(Math.fround(viewDepth - start) / fullWidth)));
        const lower = Math.fround(input.visibilities[index]!);
        const upper = Math.fround(input.visibilities[index + 1]!);
        return Math.fround(Math.fround(lower * Math.fround(1 - t)) + Math.fround(upper * t));
      }
      if (lowerValid) return Math.fround(input.visibilities[index]!);
      if (upperValid) return Math.fround(input.visibilities[index + 1]!);
      return 1;
    }
  }

  const selectedIndex = input.splitFarDepths.findIndex(split => viewDepth <= Math.fround(split));
  const index = selectedIndex < 0 ? count - 1 : selectedIndex;
  return input.valid[index] ? Math.fround(input.visibilities[index]!) : 1;
}

/**
 * Generates an opt-in CSM visibility blend function with the same depth-map
 * bindings as createCascadedDirectionalShadowPcfWgsl.
 *
 * The full transition width is overlapFraction × the smaller adjacent
 * cascade span. overlapFraction is limited to 0.5 so adjacent transition bands
 * cannot overlap. Only visibility is mixed; callers multiply direct light by
 * the returned value after selection. Existing hard-split CSM shader output is
 * unchanged unless a caller explicitly uses this function.
 */
export function createCascadedDirectionalShadowPcfBlendWgsl(
  cascadeCount: number,
  pattern: TerraDirectionalShadowPcfPattern,
  overlapFraction: number,
): string {
  if (!Number.isSafeInteger(cascadeCount) || cascadeCount < 1 ||
      cascadeCount > TERRA_CSM_GPU_MAX_CASCADES) {
    throw new RangeError('cascadeCount must be in [1, ' + TERRA_CSM_GPU_MAX_CASCADES + ']');
  }
  const fraction = Math.fround(overlapFraction);
  if (!Number.isFinite(overlapFraction) || !Number.isFinite(fraction) || fraction < 0 || fraction > 0.5) {
    throw new RangeError('overlapFraction must be in [0,0.5]');
  }

  const hardSource = createCascadedDirectionalShadowPcfWgsl(cascadeCount, pattern);
  const selectionStart = hardSource.indexOf('fn terraCascadedDirectionalShadow(');
  if (selectionStart < 0) throw new Error('generated CSM PCF helper is missing its hard selection function');
  const helpers = hardSource.slice(0, selectionStart);
  const validityFunctions: string[] = [];
  for (let index = 0; index < cascadeCount; index += 1) {
    validityFunctions.push(
      'fn terraCascadeClipValid' + index + '(clip: vec4<f32>) -> bool {\n' +
      '  if (clip.w <= 0.0) { return false; }\n' +
      '  let ndc = clip.xyz / clip.w;\n' +
      '  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);\n' +
      '  return !any(uv < vec2<f32>(0.0)) && !any(uv > vec2<f32>(1.0)) && ndc.z >= 0.0 && ndc.z <= 1.0;\n' +
      '}',
    );
  }

  const blendBranches: string[] = [];
  for (let index = 0; index < cascadeCount - 1; index += 1) {
    const previous = index === 0 ? '0.0' : 'splitFarDepths[' + (index - 1) + ']';
    const split = 'splitFarDepths[' + index + ']';
    const next = 'splitFarDepths[' + (index + 1) + ']';
    const lower = 'clipPositions[' + index + ']';
    const upper = 'clipPositions[' + (index + 1) + ']';
    const width = '(TERRA_CSM_OVERLAP_FRACTION * 0.5) * min(' + split + ' - ' + previous + ', ' + next + ' - ' + split + ')';
    blendBranches.push(
      '  let halfWidth' + index + ' = ' + width + ';\n' +
      '  if (halfWidth' + index + ' > 0.0 && abs(viewDepth - ' + split + ') <= halfWidth' + index + ') {\n' +
      '    let lowerValid = terraCascadeClipValid' + index + '(' + lower + ');\n' +
      '    let upperValid = terraCascadeClipValid' + (index + 1) + '(' + upper + ');\n' +
      '    if (lowerValid && upperValid) {\n' +
      '      let t = clamp((viewDepth - (' + split + ' - halfWidth' + index + ')) / (2.0 * halfWidth' + index + '), 0.0, 1.0);\n' +
      '      let lowerVisibility = terraCascadeVisibility' + index + '(' + lower + ', receiverBias);\n' +
      '      let upperVisibility = terraCascadeVisibility' + (index + 1) + '(' + upper + ', receiverBias);\n' +
      '      return mix(lowerVisibility, upperVisibility, t);\n' +
      '    }\n' +
      '    if (lowerValid) { return terraCascadeVisibility' + index + '(' + lower + ', receiverBias); }\n' +
      '    if (upperValid) { return terraCascadeVisibility' + (index + 1) + '(' + upper + ', receiverBias); }\n' +
      '    return 1.0;\n' +
      '  }',
    );
  }

  const hardBranches = Array.from({ length: cascadeCount - 1 }, (_, index) =>
    '  if (viewDepth <= splitFarDepths[' + index + ']) { return terraCascadeVisibility' +
      index + '(clipPositions[' + index + '], receiverBias); }',
  );
  hardBranches.push('  return terraCascadeVisibility' + (cascadeCount - 1) +
    '(clipPositions[' + (cascadeCount - 1) + '], receiverBias);');

  return [
    'const TERRA_CSM_OVERLAP_FRACTION: f32 = ' + fraction.toString() + ';',
    helpers,
    validityFunctions.join('\n'),
    'fn terraCascadedDirectionalShadowBlended(',
    '  viewDepth: f32,',
    '  splitFarDepths: array<f32, ' + cascadeCount + '>,',
    '  clipPositions: array<vec4<f32>, ' + cascadeCount + '>,',
    '  receiverBias: f32',
    ') -> f32 {',
    ...blendBranches,
    ...hardBranches,
    '}',
  ].join('\n');
}
