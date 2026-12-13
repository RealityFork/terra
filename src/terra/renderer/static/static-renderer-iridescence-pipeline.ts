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

export const TERRA_STATIC_IRIDESCENCE_MATERIAL_BYTES = 240;
export const TERRA_STATIC_IRIDESCENCE_BINDINGS = Object.freeze({
  factor: Object.freeze({ texture: 11, sampler: 12 }),
  thickness: Object.freeze({ texture: 13, sampler: 14 }),
});

// Thin-film interference equations from KHR_materials_iridescence, using the
// two-harmonic approximation to Belcour and Barla (2017), doi:10.1145/3072959.3073620.
// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_iridescence
const IRIDESCENCE_WGSL = `
struct TerraStaticIridescenceInterface {
  eta: f32,
  cosine: f32,
  reflection: f32,
  oddXyz: vec3<f32>,
  evenRgb: vec3<f32>,
}

fn terraStaticIridescenceSensitivity(phase: f32) -> vec3<f32> {
  // Fourier-domain Gaussian coefficients with normalized amplitudes and
  // wavenumbers in inverse micrometers.
  let phaseSquared = phase * phase;
  let centers = vec3<f32>(1.6810, 1.7953, 2.2084);
  let variances = vec3<f32>(0.0043278, 0.0093046, 0.0066121);
  let amplitudes = vec3<f32>(0.8465900023, 1.0002218936, 1.0011224857);
  let xyz = amplitudes * exp(-phaseSquared * variances) * cos(phase * centers);
  let extraX = 0.15386830651 * exp(-0.0045282 * phaseSquared) * cos(2.2399 * phase);
  return xyz + vec3<f32>(extraX, 0.0, 0.0);
}

fn terraStaticIridescenceRec709(xyz: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    dot(vec3<f32>(3.2404542, -1.5371385, -0.4985314), xyz),
    dot(vec3<f32>(-0.9692660, 1.8760108, 0.0415560), xyz),
    dot(vec3<f32>(0.0556434, -0.2040259, 1.0572252), xyz),
  );
}

fn terraStaticIridescenceInterface(eta: f32, thicknessNm: f32, cosIncident: f32) -> TerraStaticIridescenceInterface {
  // At sub-nanometer thickness, soften the boundary toward the air IOR.
  let filmEta = mix(1.0, eta, smoothstep(0.0, 0.03, thicknessNm));
  let inverseEta = 1.0 / filmEta;
  let cosRefracted = sqrt(max(0.0, 1.0 - (1.0 - cosIncident * cosIncident) * inverseEta * inverseEta));
  let contrast = (filmEta - 1.0) / (filmEta + 1.0);
  let reflection = terraPbrFresnelSchlick(vec3<f32>(contrast * contrast), cosIncident).x;

  // The Gaussian response is zero at Float32 precision beyond this optical path.
  let pathMicrometers = min((0.002 * thicknessNm * cosRefracted) * filmEta, 32.0);
  let opticalPhase = 2.0 * TERRA_PBR_PI * pathMicrometers;
  return TerraStaticIridescenceInterface(
    filmEta, cosRefracted, reflection,
    terraStaticIridescenceSensitivity(opticalPhase),
    terraStaticIridescenceRec709(terraStaticIridescenceSensitivity(2.0 * opticalPhase)),
  );
}

fn terraStaticIridescenceFresnel(surface: TerraStaticIridescenceInterface, baseReflectance: vec3<f32>) -> vec3<f32> {
  // A real-valued substrate IOR is inferred from normal-incidence reflectance.
  let root = sqrt(clamp(baseReflectance, vec3<f32>(0.0), vec3<f32>(0.9999)));
  let baseEta = (vec3<f32>(1.0) + root) / (vec3<f32>(1.0) - root);
  let contrast = (baseEta - vec3<f32>(surface.eta)) / (baseEta + vec3<f32>(surface.eta));
  let substrateReflection = terraPbrFresnelSchlick(contrast * contrast, surface.cosine);
  let reflectanceProduct = clamp(surface.reflection * substrateReflection, vec3<f32>(1.0e-5), vec3<f32>(0.9999));
  let transmitted = 1.0 - surface.reflection;

  // The round-trip phase is either pi or 2*pi in each channel. It only changes
  // the sign of the odd harmonic and is applied in XYZ before the RGB conversion.
  let phaseSign = select(vec3<f32>(1.0), vec3<f32>(-1.0), baseEta >= vec3<f32>(surface.eta));
  let oddRgb = terraStaticIridescenceRec709(surface.oddXyz * phaseSign);
  let average = transmitted * transmitted * substrateReflection / (vec3<f32>(1.0) - reflectanceProduct);
  let harmonics = 2.0 * (sqrt(reflectanceProduct) * oddRgb + reflectanceProduct * surface.evenRgb);
  let reflectance = vec3<f32>(surface.reflection) + average + (average - vec3<f32>(transmitted)) * harmonics;
  return max(reflectance, vec3<f32>(0.0));
}

fn terraStaticIridescenceResponse(
  film: vec3<f32>, albedo: vec3<f32>, metallic: f32, voH: f32,
) -> vec4<f32> {
  let surface = terraStaticIridescenceInterface(film.z, film.y, voH);
  var dielectric = vec3<f32>(0.0);
  var metal = vec3<f32>(0.0);
  if (metallic < 1.0) {
    dielectric = terraStaticIridescenceFresnel(surface, vec3<f32>(0.04));
  }
  if (metallic > 0.0) {
    metal = terraStaticIridescenceFresnel(surface, albedo);
  }
  let diffuseBudget = max(1.0 - max(dielectric.r, max(dielectric.g, dielectric.b)), 0.0);
  return vec4<f32>(mix(dielectric, metal, metallic), diffuseBudget);
}
`;

function replaceOnce(source: string, seam: string, replacement: string): string {
  if (source.split(seam).length !== 2) {
    throw new TerraStaticGlbRendererError('Static iridescence shader seam is missing or ambiguous: ' + seam.trim());
  }
  return source.replace(seam, replacement);
}

function iridescentDirectLighting(): string {
  const declaration = 'fn terraPbrDirectLighting(';
  const start = TERRA_PBR_LIGHTING_WGSL.indexOf(declaration);
  if (start < 0) throw new TerraStaticGlbRendererError('Static iridescence requires the base direct-light function');
  let direct = replaceOnce(TERRA_PBR_LIGHTING_WGSL.slice(start), declaration, 'fn terraStaticIridescenceLight(');
  const normalParam = '  normal: vec3<f32>,\n';
  direct = replaceOnce(direct, normalParam, normalParam + '  film: vec3<f32>,\n');
  const body = ') -> vec3<f32> {\n';
  direct = replaceOnce(direct, body, body + `  if (film.x <= 0.0 || film.y <= 0.0) {
    return terraPbrDirectLighting(baseColor, metallic, roughness, normal, viewDirection,
      lightDirection, lightRadiance, distanceToLight, lightRange);
  }
`);
  direct = replaceOnce(direct, '  let fresnel = terraPbrFresnelSchlick(f0, voH);', `  let baseFresnel = terraPbrFresnelSchlick(f0, voH);
  let iridescence = terraStaticIridescenceResponse(film, albedo, metalness, voH);
  let fresnel = mix(baseFresnel, iridescence.rgb, film.x);`);
  return replaceOnce(direct,
    '  let diffuseWeight = (vec3<f32>(1.0) - fresnel) * (1.0 - metalness);',
    '  let diffuseWeight = mix(vec3<f32>(1.0) - baseFresnel, vec3<f32>(iridescence.w), film.x) * (1.0 - metalness);',
  );
}

export function composeStaticRendererIridescenceShader(hdrLinear = false, bounded = false): string {
  const materialEnd = '  emissiveUvRow1: vec4<f32>,\n}';
  const textureEnd = '@group(1) @binding(10) var occlusionSampler: sampler;';
  const directCall = '  let direct = terraPbrDirectLighting(\n    baseColorLinear,\n    metallic,\n    roughness,\n    normal,';
  let source = replaceOnce(terraViewerShader, materialEnd, `  emissiveUvRow1: vec4<f32>,
  iridescenceFactors: vec4<f32>,
  iridescenceFactorUvRow0: vec4<f32>,
  iridescenceFactorUvRow1: vec4<f32>,
  iridescenceThicknessUvRow0: vec4<f32>,
  iridescenceThicknessUvRow1: vec4<f32>,
}`);
  const { factor, thickness } = TERRA_STATIC_IRIDESCENCE_BINDINGS;
  source = replaceOnce(source, textureEnd, textureEnd + `
@group(1) @binding(${factor.texture}) var iridescenceFactorTexture: texture_2d<f32>;
@group(1) @binding(${factor.sampler}) var iridescenceFactorSampler: sampler;
@group(1) @binding(${thickness.texture}) var iridescenceThicknessTexture: texture_2d<f32>;
@group(1) @binding(${thickness.sampler}) var iridescenceThicknessSampler: sampler;
${IRIDESCENCE_WGSL}
${iridescentDirectLighting()}`);
  source = replaceOnce(source, directCall, `  let iridescenceFactors = material.iridescenceFactors;
  var iridescenceFilm = vec3<f32>(0.0);
  if (iridescenceFactors.x > 0.0 && max(iridescenceFactors.z, iridescenceFactors.w) > 0.0) {
    let factorUv = terraViewerTransformTextureUvRows(
      input.uv, material.iridescenceFactorUvRow0, material.iridescenceFactorUvRow1);
    let thicknessUv = terraViewerTransformTextureUvRows(
      input.uv, material.iridescenceThicknessUvRow0, material.iridescenceThicknessUvRow1);
    let strength = iridescenceFactors.x * textureSample(iridescenceFactorTexture, iridescenceFactorSampler, factorUv).r;
    let thicknessAmount = textureSample(iridescenceThicknessTexture, iridescenceThicknessSampler, thicknessUv).g;
    let thicknessNm = mix(iridescenceFactors.z, iridescenceFactors.w, thicknessAmount);
    iridescenceFilm = vec3<f32>(strength, thicknessNm, iridescenceFactors.y);
  }
  let direct = terraStaticIridescenceLight(
    baseColorLinear,
    metallic,
    roughness,
    normal,
    iridescenceFilm,`);
  const shader = rendererShader(source, hdrLinear ? 'hdr-linear' : 'sdr');
  return bounded ? composeTerraPbrMultiLightShader(shader, 0, 'iridescence') : shader;
}

export function createStaticRendererIridescencePipelines(
  device: GPUDevice,
  layouts: StaticRendererDirectPipelineLayouts,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticRendererDirectPipelines> {
  return createStaticRendererDirectPipelines(device, layouts, format, hdrLinear, {
    variant: 'iridescence',
    materialBytes: TERRA_STATIC_IRIDESCENCE_MATERIAL_BYTES,
    textureSlots: Object.values(TERRA_STATIC_IRIDESCENCE_BINDINGS),
    compose: composeStaticRendererIridescenceShader,
  });
}
