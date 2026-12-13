import type { GltfIorSpecularMaterialDescriptor } from '../../gltf/materials/gltf-ior-specular-pbr.ts';
import { TERRA_GLTF_IOR_SPECULAR_WGSL } from '../../gltf/materials/gltf-ior-specular-pbr.ts';
import { terraViewerShader } from './viewer-shader.ts';
import { TERRA_PBR_LIGHTING_WGSL } from '../../lighting/pbr-lighting.ts';

export const TERRA_VIEWER_IOR_SPECULAR_PBR_ABI_ID = 'terra.viewer.pbr.ior-specular.direct.v1' as const;
export const TERRA_VIEWER_IOR_SPECULAR_PBR_ABI_BYTES = 176;
export const TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES = 256;
export const TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS = {
  color: { texture: 11, sampler: 12 },
  strength: { texture: 13, sampler: 14 },
} as const;
const MATERIAL_STRUCT_END = '  emissiveUvRow1: vec4<f32>,\n}';
const PBR_DIRECT_FUNCTION = 'fn terraPbrDirectLighting(';
const ROUGHNESS_SIGNATURE = '  roughness: f32,\n  normal: vec3<f32>,';
const F0_BLOCK = '  let f0 = mix(vec3<f32>(0.04), albedo, metalness);\n  let fresnel = terraPbrFresnelSchlick(f0, voH);';
const DIFFUSE_WEIGHT = '  let diffuseWeight = (vec3<f32>(1.0) - fresnel) * (1.0 - metalness);';
const DIRECT_CALL = '  let direct = terraPbrDirectLighting(\n    baseColorLinear,\n    metallic,\n    roughness,\n    normal,';

export class TerraViewerIorSpecularPbrError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraViewerIorSpecularPbrError';
  }
}

/** Builds the 176-byte material row consumed by the direct factor-only variant. */
export function prepareTerraViewerIorSpecularMaterial(
  baseMaterial160: Float32Array,
  descriptor: GltfIorSpecularMaterialDescriptor,
): Float32Array {
  if (!(baseMaterial160 instanceof Float32Array) || baseMaterial160.length !== 40) {
    throw new TerraViewerIorSpecularPbrError('base material must be a 160-byte Float32Array');
  }
  for (const value of baseMaterial160) {
    if (!Number.isFinite(value)) throw new TerraViewerIorSpecularPbrError('base material contains non-finite values');
  }
  if (!descriptor || !Array.isArray(descriptor.dielectricF0) || descriptor.dielectricF0.length !== 3 ||
      !descriptor.dielectricF0.every((value) => Number.isFinite(value) && value >= 0 && value <= 1) ||
      !Number.isFinite(descriptor.dielectricF90) || descriptor.dielectricF90 < 0 || descriptor.dielectricF90 > 1) {
    throw new TerraViewerIorSpecularPbrError('IOR/specular descriptor has invalid dielectric F0/F90');
  }
  const values = new Float32Array(TERRA_VIEWER_IOR_SPECULAR_PBR_ABI_BYTES / Float32Array.BYTES_PER_ELEMENT);
  values.set(baseMaterial160);
  values.set(descriptor.dielectricF0, 40);
  values[43] = Math.fround(descriptor.dielectricF90);
  return values;
}

function replaceOnce(source: string, oldText: string, newText: string, label: string): string {
  if (source.split(oldText).length !== 2) {
    throw new TerraViewerIorSpecularPbrError('production shader ' + label + ' marker is missing or ambiguous');
  }
  return source.replace(oldText, newText);
}

function removeSingleBlock(source: string, marker: string): string {
  const start = source.indexOf(marker);
  if (start < 0 || source.indexOf(marker, start + marker.length) >= 0) {
    throw new TerraViewerIorSpecularPbrError('production shader diffuse-IBL marker is missing or ambiguous');
  }
  const open = source.indexOf('{', start);
  let depth = 0;
  for (let index = open; index < source.length; index += 1) {
    if (source[index] === '{') depth += 1;
    if (source[index] === '}') {
      depth -= 1;
      if (depth === 0) {
        let end = index + 1;
        if (source[end] === '\n') end += 1;
        return source.slice(0, start) + source.slice(end);
      }
    }
  }
  throw new TerraViewerIorSpecularPbrError('production shader diffuse-IBL block is unterminated');
}

/**
 * Production PBR direct variant for factor-only KHR_materials_ior +
 * KHR_materials_specular. It uses the Khronos dielectric F0/F90 mix; metallic
 * Fresnel remains driven by baseColor and is not multiplied by specularFactor.
 * This shader removes diffuse IBL and is for the matching direct-only pipeline.
 */
export function composeTerraViewerIorSpecularShader(baseShader = terraViewerShader): string {
  let lighting = replaceOnce(
    TERRA_PBR_LIGHTING_WGSL,
    PBR_DIRECT_FUNCTION,
    'fn terraGltfIorSpecularDirectLighting(',
    'direct-light function',
  );
  lighting = replaceOnce(
    lighting,
    ROUGHNESS_SIGNATURE,
    '  roughness: f32,\n  dielectricF0: vec3<f32>,\n  dielectricF90: f32,\n  normal: vec3<f32>,',
    'direct-light signature',
  );
  lighting = replaceOnce(
    lighting,
    F0_BLOCK,
    `  let fresnelWeight = pow(1.0 - clamp(voH, 0.0, 1.0), 5.0);
  let dielectricFresnel = terraGltfIorSpecularFresnel(dielectricF0, dielectricF90, fresnelWeight);
  let metallicFresnel = terraGltfIorSpecularMetalFresnel(albedo, fresnelWeight);
  let fresnel = mix(dielectricFresnel, metallicFresnel, metalness);`,
    'dielectric Fresnel',
  );
  lighting = replaceOnce(
    lighting,
    DIFFUSE_WEIGHT,
    `  let dielectricFresnelMax = max(max(dielectricFresnel.r, dielectricFresnel.g), dielectricFresnel.b);
  let diffuseWeight = vec3<f32>(max(1.0 - dielectricFresnelMax, 0.0) * (1.0 - metalness));`,
    'dielectric diffuse energy',
  );
  let shader = replaceOnce(baseShader, TERRA_PBR_LIGHTING_WGSL, lighting, 'PBR library');
  let withMaterial = replaceOnce(shader, MATERIAL_STRUCT_END, '  emissiveUvRow1: vec4<f32>,\n  iorSpecular: vec4<f32>,\n}', '176-byte material ABI');
  let withHelper = replaceOnce(
    withMaterial,
    'struct SceneUniforms {',
    TERRA_GLTF_IOR_SPECULAR_WGSL + '\nstruct SceneUniforms {',
    'IOR/specular helper',
  );
  let withDirect = replaceOnce(
    withHelper,
    DIRECT_CALL,
    '  let direct = terraGltfIorSpecularDirectLighting(\n    baseColorLinear,\n    metallic,\n    roughness,\n    material.iorSpecular.rgb,\n    material.iorSpecular.w,\n    normal,',
    'material direct call',
  );
  return removeSingleBlock(withDirect, '  if (diffuseSh.controls.x > 0.5) {');
}

/** Direct specular lighting with independent sRGB color and linear strength maps. */
export function composeTerraViewerTexturedIorSpecularShader(baseShader = terraViewerShader): string {
  let shader = composeTerraViewerIorSpecularShader(baseShader);
  shader = replaceOnce(
    shader,
    '  iorSpecular: vec4<f32>,\n}',
    `  specularFactors: vec4<f32>,
  iorF0: vec4<f32>,
  specularColorUvRow0: vec4<f32>,
  specularColorUvRow1: vec4<f32>,
  specularStrengthUvRow0: vec4<f32>,
  specularStrengthUvRow1: vec4<f32>,
}`,
    '256-byte material ABI',
  );
  const bindings = TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS;
  const modelBinding = '@group(2) @binding(0) var<uniform> model: ModelUniforms;';
  shader = replaceOnce(
    shader,
    modelBinding,
    `@group(1) @binding(${bindings.color.texture}) var specularColorTexture: texture_2d<f32>;
@group(1) @binding(${bindings.color.sampler}) var specularColorSampler: sampler;
@group(1) @binding(${bindings.strength.texture}) var specularStrengthTexture: texture_2d<f32>;
@group(1) @binding(${bindings.strength.sampler}) var specularStrengthSampler: sampler;
${modelBinding}`,
    'specular texture bindings',
  );
  const directStart = '  let direct = terraGltfIorSpecularDirectLighting(';
  shader = replaceOnce(
    shader,
    directStart,
    `  let specularColorUv = terraViewerTransformTextureUvRows(
    input.uv, material.specularColorUvRow0, material.specularColorUvRow1);
  let specularStrengthUv = terraViewerTransformTextureUvRows(
    input.uv, material.specularStrengthUvRow0, material.specularStrengthUvRow1);
  let specularColor = material.specularFactors.rgb *
    textureSample(specularColorTexture, specularColorSampler, specularColorUv).rgb;
  let specularStrength = material.specularFactors.w *
    textureSample(specularStrengthTexture, specularStrengthSampler, specularStrengthUv).a;
  let dielectricF0 = min(material.iorF0.x * specularColor, vec3<f32>(1.0)) * specularStrength;
${directStart}`,
    'specular texture evaluation',
  );
  return replaceOnce(
    shader,
    '    material.iorSpecular.rgb,\n    material.iorSpecular.w,',
    '    dielectricF0,\n    specularStrength,',
    'sampled dielectric Fresnel',
  );
}

