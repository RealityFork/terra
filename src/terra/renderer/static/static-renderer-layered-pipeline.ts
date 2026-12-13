import { composeTerraGltfClearcoatShader } from '../../gltf/materials/gltf-clearcoat.ts';
import { TERRA_GLTF_CLEARCOAT_TEXTURE_WGSL } from '../../gltf/materials/gltf-clearcoat-texture-pbr.ts';
import { composeTerraGltfSheenShader } from '../../gltf/materials/gltf-sheen.ts';
import { terraGltfSheenDirectionalAlbedoWgsl } from '../../gltf/materials/gltf-sheen-directional-albedo-gpu.ts';
import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { rendererShader } from './static-renderer-extension-pipelines.ts';
import {
  createStaticRendererPipelinesWithSheenLut,
  terraStaticSheenBindingsWgsl,
  TERRA_STATIC_SHEEN_LIGHT_WGSL,
  TERRA_STATIC_SHEEN_SAMPLE_WGSL,
  type StaticRendererSheenPipelines,
} from './static-renderer-sheen-pipeline.ts';
import {
  terraViewerTexturedClearcoatBindingsWgsl,
  TERRA_VIEWER_TEXTURED_CLEARCOAT_FIELDS,
  TERRA_VIEWER_TEXTURED_CLEARCOAT_SAMPLES,
} from '../../viewer/materials/viewer-ior-clearcoat-pbr.ts';
import {
  composeTerraViewerTexturedIorSpecularShader,
  TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS,
} from '../../viewer/materials/viewer-ior-specular-pbr.ts';

// Base 160 bytes, textured specular 96 bytes (including the shared IOR),
// textured clearcoat 112 bytes, then sheen color and roughness 16 bytes.
export const TERRA_STATIC_LAYERED_MATERIAL_BYTES = 384;
export const TERRA_STATIC_LAYERED_BINDINGS = Object.freeze({
  specularColor: Object.freeze({ ...TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS.color }),
  specularStrength: Object.freeze({ ...TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS.strength }),
  clearcoatStrength: Object.freeze({ texture: 15, sampler: 16 }),
  clearcoatRoughness: Object.freeze({ texture: 17, sampler: 18 }),
  clearcoatNormal: Object.freeze({ texture: 19, sampler: 20 }),
  sheenColor: Object.freeze({ texture: 21, sampler: 22 }),
  sheenRoughness: Object.freeze({ texture: 23, sampler: 24 }),
});

const LUT_BINDING = 25;

const LAYERED_LIGHT_WGSL = `
struct TerraStaticLayeredSurface {
  specularFresnel: vec4<f32>,
  sheen: vec4<f32>,
  sheenViewAlbedo: f32,
  coatNormal: vec3<f32>,
  coatSamples: vec2<f32>,
}

fn terraStaticLayeredCoat(
  inner: vec3<f32>, incident: vec3<f32>, surface: TerraStaticLayeredSurface,
  viewDirection: vec3<f32>, toLight: vec3<f32>,
) -> vec3<f32> {
  let coatFactor = material.clearcoatFactors.x;
  if (coatFactor * surface.coatSamples.x <= 0.0) { return inner; }
  return terraGltfClearcoatDirect(
    inner, vec3<f32>(0.0), incident, coatFactor, surface.coatSamples.x,
    material.clearcoatFactors.y, surface.coatSamples.y, surface.coatNormal, viewDirection, toLight);
}

fn terraStaticLayeredLight(
  baseColor: vec3<f32>, metallic: f32, roughness: f32, normal: vec3<f32>,
  surface: TerraStaticLayeredSurface, viewDirection: vec3<f32>,
  toLight: vec3<f32>, radiance: vec3<f32>, distance: f32, range: f32,
) -> vec3<f32> {
  if (distance >= range || range <= 0.0) { return vec3<f32>(0.0); }
  let base = terraGltfIorSpecularDirectLighting(
    baseColor, metallic, roughness, surface.specularFresnel.rgb, surface.specularFresnel.w,
    normal, viewDirection, toLight, radiance, distance, range);
  let ratio = distance / range;
  let fade = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
  let incident = max(radiance, vec3<f32>(0.0)) * (fade * fade / max(distance * distance, 1.0e-4));
  let withSheen = terraStaticApplySheenLight(
    base, normal, surface.sheen, surface.sheenViewAlbedo, viewDirection, toLight, incident);
  return terraStaticLayeredCoat(withSheen, incident, surface, viewDirection, toLight);
}
`;

export function composeStaticRendererLayeredShader(hdrLinear = false, bounded = false): string {
  const specular = composeTerraViewerTexturedIorSpecularShader();
  const materialEnd = '  specularStrengthUvRow1: vec4<f32>,\n}';
  const modelBinding = '@group(2) @binding(0) var<uniform> model: ModelUniforms;';
  const baseNormalStart = '  let normalTexel = textureSample(normalTexture, normalSampler, input.uv)';
  const bitangent = '  let bitangent = input.tangentSign * cross(normal, tangent);';
  const direct = `  let direct = terraGltfIorSpecularDirectLighting(
    baseColorLinear,
    metallic,
    roughness,
    dielectricF0,
    specularStrength,
    normal,
    viewDirection,
    toLight,
    scene.lightRadiance.rgb,
    distanceToLight,
    scene.lightPositionRange.w
  );`;
  const finalColor = '  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));';
  for (const marker of [materialEnd, modelBinding, baseNormalStart, bitangent, direct, finalColor]) {
    if (specular.split(marker).length !== 2) {
      throw new TerraStaticGlbRendererError('Static layered shader seam is missing or ambiguous: ' + marker.trim());
    }
  }
  const bindings = TERRA_STATIC_LAYERED_BINDINGS;
  const coatBindings = terraViewerTexturedClearcoatBindingsWgsl({
    clearcoat: bindings.clearcoatStrength,
    roughness: bindings.clearcoatRoughness,
    normal: bindings.clearcoatNormal,
  });
  const sheenBindings = terraStaticSheenBindingsWgsl({
    color: bindings.sheenColor,
    roughness: bindings.sheenRoughness,
  });
  const source = specular
    .replace(materialEnd, `  specularStrengthUvRow1: vec4<f32>,
${TERRA_VIEWER_TEXTURED_CLEARCOAT_FIELDS}
  sheenColorRoughness: vec4<f32>,
}`)
    .replace(modelBinding, `${coatBindings}
${sheenBindings}
${terraGltfSheenDirectionalAlbedoWgsl(1, LUT_BINDING)}
${modelBinding}
${TERRA_STATIC_SHEEN_LIGHT_WGSL}
${LAYERED_LIGHT_WGSL}`)
    .replace(baseNormalStart, '  let clearcoatGeometricNormal = normal;\n' + baseNormalStart)
    .replace(bitangent, bitangent + TERRA_VIEWER_TEXTURED_CLEARCOAT_SAMPLES)
    .replace(direct, `${TERRA_STATIC_SHEEN_SAMPLE_WGSL}
  let layeredSurface = TerraStaticLayeredSurface(
    vec4<f32>(dielectricF0, specularStrength), sheen, sheenViewAlbedo, clearcoatNormal, clearcoatTextureSamples);
  let direct = terraStaticLayeredLight(
    baseColorLinear, metallic, roughness, normal, layeredSurface, viewDirection,
    toLight, scene.lightRadiance.rgb, distanceToLight, scene.lightPositionRange.w
  );`)
    .replace(finalColor, `  let layeredEmission = terraStaticLayeredCoat(
    emissiveLinear, vec3<f32>(0.0), layeredSurface, normalizedView, normalizedView);
  let linearColor = clamp(linearRadiance + layeredEmission, vec3<f32>(0.0), vec3<f32>(65504.0));`);
  const materialShader = composeTerraGltfSheenShader(
    composeTerraGltfClearcoatShader(TERRA_GLTF_CLEARCOAT_TEXTURE_WGSL + '\n' + source),
  );
  const shader = rendererShader(materialShader, hdrLinear ? 'hdr-linear' : 'sdr');
  return bounded ? composeTerraPbrMultiLightShader(shader, 0, 'layered') : shader;
}

export type StaticRendererLayeredPipelines = StaticRendererSheenPipelines;

export function createStaticRendererLayeredPipelines(
  device: GPUDevice,
  layouts: { readonly scene: GPUBindGroupLayout; readonly model: GPUBindGroupLayout; readonly lightLayout?: GPUBindGroupLayout },
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticRendererLayeredPipelines> {
  return createStaticRendererPipelinesWithSheenLut(device, layouts, format, hdrLinear, {
    variant: 'layered',
    materialBytes: TERRA_STATIC_LAYERED_MATERIAL_BYTES,
    textureSlots: Object.values(TERRA_STATIC_LAYERED_BINDINGS),
    lutBinding: LUT_BINDING,
    compose: composeStaticRendererLayeredShader,
  });
}
