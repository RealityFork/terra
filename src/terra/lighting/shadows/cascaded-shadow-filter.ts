import { TERRA_CSM_GPU_MAX_CASCADES } from './cascaded-shadow-gpu.ts';
import {
  terraDirectionalShadowSoftPcfWgsl,
  type TerraDirectionalShadowPcfPattern,
} from './directional-shadow-filter.ts';

/**
 * Generates a drop-in WGSL replacement for cascadedDirectionalShadowWgsl.
 *
 * It preserves the CSM helper's group(0) layout (one depth view per cascade,
 * then one comparison sampler), cascade split selection, WebGPU [0,1] clip
 * depth, and normalized receiverBias units. Only the per-map fixed-tap pattern
 * changes. The sampler must use less-equal, nearest filtering and clamp-to-edge
 * addressing; createTerraDirectionalShadowPcfSampler provides that descriptor.
 *
 * This is a shader-source adapter only. It does not alter viewer pipelines or
 * allocate GPU resources.
 */
export function createCascadedDirectionalShadowPcfWgsl(
  cascadeCount: number,
  pattern: TerraDirectionalShadowPcfPattern,
): string {
  if (!Number.isSafeInteger(cascadeCount) || cascadeCount < 1 ||
      cascadeCount > TERRA_CSM_GPU_MAX_CASCADES) {
    throw new RangeError('cascadeCount must be in [1, ' + TERRA_CSM_GPU_MAX_CASCADES + ']');
  }
  if (pattern !== 'cross5' && pattern !== 'box9') {
    throw new RangeError('PCF pattern must be cross5 or box9');
  }

  const depthDeclaration = '@group(0) @binding(0) var terraSoftShadowDepth: texture_depth_2d;';
  const samplerDeclaration = '@group(0) @binding(1) var terraSoftShadowCompare: sampler_comparison;';
  const helpers = terraDirectionalShadowSoftPcfWgsl
    .replace(depthDeclaration, '')
    .replace(samplerDeclaration, '')
    .trim();
  const declarations = [
    ...Array.from({ length: cascadeCount }, (_, index) =>
      '@group(0) @binding(' + index + ') var terraCascadeDepth' + index + ': texture_depth_2d;'),
    '@group(0) @binding(' + cascadeCount + ') var terraCascadeCompare: sampler_comparison;',
  ];
  const perCascade: string[] = [];
  for (let index = 0; index < cascadeCount; index += 1) {
    const suffixedHelpers = helpers
      .replaceAll('terraSoftShadowDepth', 'terraCascadeDepth' + index)
      .replaceAll('terraSoftShadowCompareTap', 'terraCascadeCompareTap' + index)
      .replaceAll('terraSoftShadowReceiverInside', 'terraCascadeReceiverInside' + index)
      .replaceAll('terraSoftShadowCompare', 'terraCascadeCompare')
      .replaceAll('terraDirectionalShadowPcfCross5', 'terraCascadePcfCross5_' + index)
      .replaceAll('terraDirectionalShadowPcfBox9', 'terraCascadePcfBox9_' + index);
    const call = pattern === 'cross5'
      ? 'terraCascadePcfCross5_' + index
      : 'terraCascadePcfBox9_' + index;
    perCascade.push(suffixedHelpers);
    perCascade.push(
      'fn terraCascadeVisibility' + index + '(clip: vec4<f32>, receiverBias: f32) -> f32 {\n' +
      '  if (clip.w <= 0.0) { return 1.0; }\n' +
      '  let ndc = clip.xyz / clip.w;\n' +
      '  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);\n' +
      '  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }\n' +
      '  return ' + call + '(uv, ndc.z, receiverBias);\n' +
      '}',
    );
  }

  const selection = Array.from({ length: cascadeCount - 1 }, (_, index) =>
    '  if (viewDepth <= splitFarDepths[' + index + ']) { return terraCascadeVisibility' +
      index + '(clipPositions[' + index + '], receiverBias); }',
  );
  selection.push(
    '  return terraCascadeVisibility' + (cascadeCount - 1) +
      '(clipPositions[' + (cascadeCount - 1) + '], receiverBias);',
  );

  return [
    declarations.join('\n'),
    perCascade.join('\n'),
    'fn terraCascadedDirectionalShadow(',
    '  viewDepth: f32,',
    '  splitFarDepths: array<f32, ' + cascadeCount + '>,',
    '  clipPositions: array<vec4<f32>, ' + cascadeCount + '>,',
    '  receiverBias: f32',
    ') -> f32 {',
    ...selection,
    '}',
  ].join('\n');
}
