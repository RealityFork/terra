import {
  terraViewerShader,
  terraViewerSsaoShader,
  terraViewerShadowShader,
  terraViewerShadowSsaoShader,
} from '../src/terra/viewer/materials/viewer-shader.ts';
import {
  terraViewerCsmBox9ShadowShader,
  terraViewerCsmCross5ShadowShader,
} from '../src/terra/viewer/lighting/viewer-csm-filter-shader.ts';
import { withTerraSpecularIbl } from '../src/terra/lighting/environment/specular-ibl-shader.ts';

export const TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS = Object.freeze([
  ['direct', terraViewerShader],
  ['ssao', terraViewerSsaoShader],
  ['directional-shadow', terraViewerShadowShader],
  ['directional-shadow+ssao', terraViewerShadowSsaoShader],
  ['csm-box9', terraViewerCsmBox9ShadowShader],
  ['csm-cross5', terraViewerCsmCross5ShadowShader],
  ['specular-ibl', withTerraSpecularIbl(terraViewerShader)],
] as const);

/** Kept for fixture callers: validates and returns the actual production WGSL unchanged. */
export function extendViewerShaderForPbrTextureUvProbe(shader: string): string {
  validateViewerPbrTextureUvVariantSource(shader);
  return shader;
}

export function validateViewerPbrTextureUvVariantSource(shader: string): void {
  const material = shader.match(/struct MaterialUniforms \{([\s\S]*?)\n\}/)?.[1];
  if (!material) throw new Error('viewer shader must retain MaterialUniforms');
  const vec4Fields = material.match(/:\s*vec4<f32>/g)?.length ?? 0;
  if (vec4Fields !== 10) throw new Error('production material ABI must contain ten vec4 fields (160 bytes)');
  for (const field of [
    'metallicRoughnessUvRow0',
    'metallicRoughnessUvRow1',
    'emissiveUvRow0',
    'emissiveUvRow1',
  ]) {
    if (!material.includes(field + ': vec4<f32>')) throw new Error('production material ABI is missing ' + field);
  }
  if (!shader.includes('fn terraViewerTransformTextureUvRows(') ||
      !shader.includes('input.uv, material.metallicRoughnessUvRow0, material.metallicRoughnessUvRow1') ||
      !shader.includes('input.uv, material.emissiveUvRow0, material.emissiveUvRow1')) {
    throw new Error('production shader must transform metallic-roughness and emissive UVs independently');
  }
  if (!shader.includes('textureSample(metallicRoughnessTexture, metallicRoughnessSampler, metallicRoughnessUv)') ||
      !shader.includes('textureSample(emissiveTexture, emissiveSampler, emissiveUv)')) {
    throw new Error('production MR and emissive samples must use their independent UVs');
  }
  if (!shader.includes('@group(1) @binding(0) var<uniform> material: MaterialUniforms;')) {
    throw new Error('material ABI must remain inside the existing material binding');
  }
  const groupNumbers = Array.from(shader.matchAll(/@group\\((\\d+)\\)/g), (match) => Number(match[1]));
  if (groupNumbers.some((group) => group < 0 || group > 3)) {
    throw new Error('material UV rows must not add a bind group');
  }
}
