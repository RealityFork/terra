import { cascadedDirectionalShadowWgsl } from '../../lighting/shadows/cascaded-shadow-gpu.ts';
import {
  createCascadedDirectionalShadowPcfWgsl,
} from '../../lighting/shadows/cascaded-shadow-filter.ts';
import { createCascadedDirectionalShadowPcfBlendWgsl } from '../../lighting/shadows/cascaded-shadow-split-blend.ts';
import {
  TERRA_VIEWER_CSM_CASCADE_COUNT,
  terraViewerCsmShadowShader,
} from './viewer-csm-shader.ts';
import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';

/**
 * Builds the viewer CSM shader using the existing CSM body plus a selected
 * fixed-tap depth filter. box9 is byte-for-byte the current viewer shader and
 * remains the conservative fallback if a candidate pipeline cannot be built.
 *
 * This only creates WGSL text; callers must create a separate render pipeline
 * for each variant before enabling a mode switch. The pipeline layouts remain
 * compatible with the same CSM receiver bind group.
 */
export function createTerraViewerCsmPcfShader(pattern: TerraDirectionalShadowPcfPattern): string {
  if (pattern === 'box9') return terraViewerCsmShadowShader;
  const baselineSnippet = cascadedDirectionalShadowWgsl(TERRA_VIEWER_CSM_CASCADE_COUNT)
    .replaceAll('@group(0)', '@group(3)');
  const selectedSnippet = createCascadedDirectionalShadowPcfWgsl(
    TERRA_VIEWER_CSM_CASCADE_COUNT,
    pattern,
  ).replaceAll('@group(0)', '@group(3)');
  const firstIndex = terraViewerCsmShadowShader.indexOf(baselineSnippet);
  if (firstIndex < 0 || terraViewerCsmShadowShader.indexOf(baselineSnippet, firstIndex + 1) >= 0) {
    throw new Error('production viewer CSM shader does not contain one unique baseline cascade helper');
  }
  return terraViewerCsmShadowShader.slice(0, firstIndex) + selectedSnippet +
    terraViewerCsmShadowShader.slice(firstIndex + baselineSnippet.length);
}

/**
 * Builds an opt-in viewer CSM shader for a precompiled split-overlap fraction.
 * Fraction zero returns the existing hard-split source unchanged. Positive
 * fractions replace only the CSM visibility helper and its call; material
 * lighting, receiver bias, bind groups, and PCF tap pattern stay the same.
 */
export function createTerraViewerCsmPcfBlendShader(
  pattern: TerraDirectionalShadowPcfPattern,
  overlapFraction: number,
): string {
  const fraction = Math.fround(overlapFraction);
  if (!Number.isFinite(overlapFraction) || !Number.isFinite(fraction) || fraction < 0 || fraction > 0.5) {
    throw new RangeError('CSM overlap fraction must be finite Float32 in [0, 0.5]');
  }
  const hardShader = createTerraViewerCsmPcfShader(pattern);
  if (fraction === 0) return hardShader;

  const hardHelper = pattern === 'box9'
    ? cascadedDirectionalShadowWgsl(TERRA_VIEWER_CSM_CASCADE_COUNT).replaceAll('@group(0)', '@group(3)')
    : createCascadedDirectionalShadowPcfWgsl(TERRA_VIEWER_CSM_CASCADE_COUNT, pattern)
      .replaceAll('@group(0)', '@group(3)');
  const blendHelper = createCascadedDirectionalShadowPcfBlendWgsl(
    TERRA_VIEWER_CSM_CASCADE_COUNT,
    pattern,
    fraction,
  ).replaceAll('@group(0)', '@group(3)');
  const firstHelper = hardShader.indexOf(hardHelper);
  if (firstHelper < 0 || hardShader.indexOf(hardHelper, firstHelper + 1) >= 0) {
    throw new Error('viewer CSM shader must contain exactly one hard-split filter helper');
  }
  const withBlendHelper = hardShader.slice(0, firstHelper) + blendHelper +
    hardShader.slice(firstHelper + hardHelper.length);
  const hardCall = 'terraCascadedDirectionalShadow(viewDepth, splitFarDepths, clipPositions, 0.001)';
  const firstCall = withBlendHelper.indexOf(hardCall);
  if (firstCall < 0 || withBlendHelper.indexOf(hardCall, firstCall + 1) >= 0) {
    throw new Error('viewer CSM shader must contain exactly one receiver visibility call');
  }
  return withBlendHelper.slice(0, firstCall) +
    hardCall.replace('terraCascadedDirectionalShadow(', 'terraCascadedDirectionalShadowBlended(') +
    withBlendHelper.slice(firstCall + hardCall.length);
}

export const terraViewerCsmBox9ShadowShader = createTerraViewerCsmPcfShader('box9');
export const terraViewerCsmCross5ShadowShader = createTerraViewerCsmPcfShader('cross5');
