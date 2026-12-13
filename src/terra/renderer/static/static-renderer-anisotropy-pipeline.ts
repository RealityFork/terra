import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { TERRA_PBR_LIGHTING_WGSL } from '../../lighting/pbr-lighting.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import {
  createStaticRendererDirectPipelines,
  rendererShader,
  type StaticRendererDirectPipelineLayouts,
  type StaticRendererDirectPipelines,
} from './static-renderer-extension-pipelines.ts';
import { terraViewerShader } from '../../viewer/materials/viewer-shader.ts';

export const TERRA_STATIC_ANISOTROPY_MATERIAL_BYTES = 208;
export const TERRA_STATIC_ANISOTROPY_BINDINGS = Object.freeze({ texture: 11, sampler: 12 });

const ANISOTROPY_WGSL = `
struct TerraStaticAnisotropyFrame {
  strength: f32,
  tangent: vec3<f32>,
  bitangent: vec3<f32>,
}

fn terraStaticPrepareAnisotropyFrame(
  sampled: vec3<f32>, factors: vec4<f32>, normal: vec3<f32>,
  meshTangent: vec3<f32>, meshBitangent: vec3<f32>, handedness: f32,
) -> TerraStaticAnisotropyFrame {
  let strength = factors.x * sampled.b;
  if (strength <= 0.0) {
    return TerraStaticAnisotropyFrame(0.0, vec3<f32>(0.0), vec3<f32>(0.0));
  }
  let encodedDirection = sampled.rg * 2.0 - vec2<f32>(1.0);
  let lengthSquared = dot(encodedDirection, encodedDirection);
  let direction = select(vec2<f32>(1.0, 0.0), encodedDirection * inverseSqrt(max(lengthSquared, 1.0e-12)),
    lengthSquared > 1.0e-12);
  let cosine = factors.y;
  let sine = factors.z;
  let rotated = vec2<f32>(cosine * direction.x - sine * direction.y, sine * direction.x + cosine * direction.y);

  // Interpret the map in the mesh's handed tangent space, then project its
  // axis into the plane of the normal-mapped shading normal.
  let axis = rotated.x * meshTangent + rotated.y * meshBitangent;
  let perpendicular = -rotated.y * meshTangent + rotated.x * meshBitangent;
  let sign = select(-1.0, 1.0, handedness >= 0.0);
  let projectedAxis = axis - normal * dot(axis, normal);
  let fallbackAxis = terraPbrSafeNormalize(sign * cross(perpendicular, normal));
  let tangent = safeNormalize(projectedAxis, fallbackAxis);
  return TerraStaticAnisotropyFrame(strength, tangent, sign * cross(normal, tangent));
}

// Evaluate anisotropic GGX in the projected, orthonormal shading frame.
fn terraStaticAnisotropyDistribution(
  h: vec3<f32>, noH: f32, frame: TerraStaticAnisotropyFrame, alphaT: f32, alphaB: f32,
) -> f32 {
  let alphaProduct = alphaT * alphaB;
  let scaledH = vec3<f32>(alphaB * dot(h, frame.tangent), alphaT * dot(h, frame.bitangent), alphaProduct * noH);
  let weight = alphaProduct / dot(scaledH, scaledH);
  return alphaProduct * weight * weight / TERRA_PBR_PI;
}

fn terraStaticAnisotropyVisibility(
  v: vec3<f32>, l: vec3<f32>, noV: f32, noL: f32,
  frame: TerraStaticAnisotropyFrame, alphaT: f32, alphaB: f32,
) -> f32 {
  let scaledV = vec3<f32>(alphaT * dot(v, frame.tangent), alphaB * dot(v, frame.bitangent), noV);
  let scaledL = vec3<f32>(alphaT * dot(l, frame.tangent), alphaB * dot(l, frame.bitangent), noL);
  let correlated = noL * length(scaledV) + noV * length(scaledL);
  return min(0.5 / max(correlated, TERRA_PBR_EPSILON), 1.0);
}
`;

function replaceOnce(source: string, seam: string, replacement: string): string {
  if (source.split(seam).length !== 2) {
    throw new TerraStaticGlbRendererError('Static anisotropy shader seam is missing or ambiguous: ' + seam.trim());
  }
  return source.replace(seam, replacement);
}

function anisotropicDirectLighting(): string {
  const declaration = 'fn terraPbrDirectLighting(';
  const start = TERRA_PBR_LIGHTING_WGSL.indexOf(declaration);
  if (start < 0) throw new TerraStaticGlbRendererError('Static anisotropy requires the base direct-light function');
  let direct = replaceOnce(TERRA_PBR_LIGHTING_WGSL.slice(start), declaration, 'fn terraStaticAnisotropyLight(');
  const normalParam = '  normal: vec3<f32>,\n';
  direct = replaceOnce(direct, normalParam, normalParam + '  frame: TerraStaticAnisotropyFrame,\n');
  const body = ') -> vec3<f32> {\n';
  direct = replaceOnce(direct, body, body + `  if (frame.strength <= 0.0) {
    return terraPbrDirectLighting(baseColor, metallic, roughness, normal, viewDirection,
      lightDirection, lightRadiance, distanceToLight, lightRange);
  }
`);
  return replaceOnce(direct,
    '  let distribution = terraPbrDistributionGgx(noH, alpha);\n  let visibility = terraPbrVisibilitySmithCorrelated(noV, noL, alpha);',
    `  let strength = clamp(frame.strength, 0.0, 1.0);
  let alphaT = max(mix(perceptualRoughness * perceptualRoughness, 1.0, strength * strength), TERRA_PBR_MIN_ALPHA);
  let distribution = terraStaticAnisotropyDistribution(h, noH, frame, alphaT, alpha);
  let visibility = terraStaticAnisotropyVisibility(v, l, noV, noL, frame, alphaT, alpha);`,
  );
}

export function composeStaticRendererAnisotropyShader(hdrLinear = false, bounded = false): string {
  const materialEnd = '  emissiveUvRow1: vec4<f32>,\n}';
  const normalStart = '  let toLight = scene.lightPositionRange.xyz - input.worldPosition;';
  const textureEnd = '@group(1) @binding(10) var occlusionSampler: sampler;';
  const directCall = '  let direct = terraPbrDirectLighting(\n    baseColorLinear,\n    metallic,\n    roughness,\n    normal,';
  let source = replaceOnce(terraViewerShader, materialEnd, `  emissiveUvRow1: vec4<f32>,
  anisotropyFactors: vec4<f32>,
  anisotropyUvRow0: vec4<f32>,
  anisotropyUvRow1: vec4<f32>,
}`);
  source = replaceOnce(source, textureEnd, textureEnd + `
@group(1) @binding(${TERRA_STATIC_ANISOTROPY_BINDINGS.texture}) var anisotropyTexture: texture_2d<f32>;
@group(1) @binding(${TERRA_STATIC_ANISOTROPY_BINDINGS.sampler}) var anisotropySampler: sampler;
${ANISOTROPY_WGSL}
${anisotropicDirectLighting()}`);
  source = replaceOnce(source, normalStart, `  let anisotropyFactors = material.anisotropyFactors;
  var sampledAnisotropy = vec3<f32>(1.0, 0.5, 1.0);
  if (anisotropyFactors.w > 0.5 && anisotropyFactors.x > 0.0) {
    let anisotropyUv = terraViewerTransformTextureUvRows(
      input.uv, material.anisotropyUvRow0, material.anisotropyUvRow1);
    sampledAnisotropy = textureSample(anisotropyTexture, anisotropySampler, anisotropyUv).rgb;
  }
  let anisotropyFrame = terraStaticPrepareAnisotropyFrame(
    sampledAnisotropy, anisotropyFactors, normal, tangent, bitangent, input.tangentSign);
${normalStart}`);
  source = replaceOnce(source, directCall,
    '  let direct = terraStaticAnisotropyLight(\n    baseColorLinear,\n    metallic,\n    roughness,\n    normal,\n    anisotropyFrame,');
  const shader = rendererShader(source, hdrLinear ? 'hdr-linear' : 'sdr');
  return bounded ? composeTerraPbrMultiLightShader(shader, 0, 'anisotropy') : shader;
}

export function createStaticRendererAnisotropyPipelines(
  device: GPUDevice,
  layouts: StaticRendererDirectPipelineLayouts,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticRendererDirectPipelines> {
  return createStaticRendererDirectPipelines(device, layouts, format, hdrLinear, {
    variant: 'anisotropy',
    materialBytes: TERRA_STATIC_ANISOTROPY_MATERIAL_BYTES,
    textureSlots: [TERRA_STATIC_ANISOTROPY_BINDINGS],
    compose: composeStaticRendererAnisotropyShader,
  });
}
