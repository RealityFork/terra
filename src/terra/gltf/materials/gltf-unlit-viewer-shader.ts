/**
 * KHR_materials_unlit variant of the production Terra viewer material shader.
 *
 * It preserves the viewer's vertex ABI, texture bindings, alpha coverage and
 * linear base-color product while replacing lit PBR/emissive output with the
 * extension's light-independent base color. Pipeline culling/blending/depth
 * still follow the parsed material descriptor.
 */
const ALPHA_DISCARD_MARKER = "  if (material.alpha.x > 0.5 && material.alpha.x < 1.5 && alpha < material.alpha.y) {";
const PBR_FRAGMENT_TAIL_MARKER = "  let normalTexel = textureSample(normalTexture";

export class GltfUnlitViewerShaderError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfUnlitViewerShaderError';
  }
}

/** Compose an unlit fragment body into the production viewer shader source. */
export function withGltfUnlitViewerShader(shader: string): string {
  if (typeof shader !== 'string') throw new TypeError('viewer shader source must be a string');
  const fragmentStart = shader.indexOf('@fragment\nfn fragmentMain(');
  const alphaDiscard = shader.indexOf(ALPHA_DISCARD_MARKER, fragmentStart);
  const pbrTail = shader.indexOf(PBR_FRAGMENT_TAIL_MARKER, alphaDiscard);
  const fragmentEnd = shader.lastIndexOf('\n}');
  if (fragmentStart < 0 || alphaDiscard < fragmentStart || pbrTail < alphaDiscard || fragmentEnd < pbrTail) {
    throw new GltfUnlitViewerShaderError('production viewer shader is missing expected fragment/alpha/PBR markers');
  }
  if (shader.slice(fragmentEnd + 2).trim() !== '') {
    throw new GltfUnlitViewerShaderError('production viewer fragment must be the final shader declaration');
  }
  const unlitTail = [
    '  let baseColorLinear = material.baseColorFactor.rgb * sampledBaseColor.rgb * input.color.rgb;',
    '  let linearColor = clamp(baseColorLinear, vec3<f32>(0.0), vec3<f32>(65504.0));',
    '  let outputAlpha = select(1.0, alpha, material.alpha.x > 1.5);',
    '  return vec4<f32>(linearColor, outputAlpha);',
    '}',
  ].join('\n');
  return shader.slice(0, pbrTail) + unlitTail + shader.slice(fragmentEnd + 2);
}
