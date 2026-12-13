import { composeTerraGltfSheenShader } from '../../gltf/materials/gltf-sheen.ts';
import { getTerraGltfSheenDefaultDirectionalAlbedoLut } from '../../gltf/materials/gltf-sheen-directional-albedo-lut.ts';
import {
  createTerraGltfSheenDirectionalAlbedoGpuResources,
  terraGltfSheenDirectionalAlbedoWgsl,
} from '../../gltf/materials/gltf-sheen-directional-albedo-gpu.ts';
import { composeTerraPbrMultiLightShader } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import {
  createStaticRendererDirectPipelines,
  rendererShader,
  type StaticRendererDirectPipelineLayouts,
  type StaticRendererDirectPipelines,
} from './static-renderer-extension-pipelines.ts';
import { terraViewerShader } from '../../viewer/materials/viewer-shader.ts';

export const TERRA_STATIC_SHEEN_MATERIAL_BYTES = 176;
export const TERRA_STATIC_SHEEN_BINDINGS = Object.freeze({
  color: Object.freeze({ texture: 11, sampler: 12 }),
  roughness: Object.freeze({ texture: 13, sampler: 14 }),
});

const LUT_BINDING = 15;

export interface StaticRendererSheenPipelines extends StaticRendererDirectPipelines {
  readonly lutEntries: readonly GPUBindGroupEntry[];
  dispose(): void;
}

export const TERRA_STATIC_SHEEN_LIGHT_WGSL = `
fn terraStaticApplySheenLight(
  base: vec3<f32>, normal: vec3<f32>, sheen: vec4<f32>, sheenViewAlbedo: f32,
  viewDirection: vec3<f32>, toLight: vec3<f32>, incident: vec3<f32>,
) -> vec3<f32> {
  if (all(sheen.rgb == vec3<f32>(0.0))) { return base; }
  let lightDirection = terraGltfSheenSafeNormalize(toLight);
  let noL = dot(normal, lightDirection);
  if (noL <= TERRA_GLTF_SHEEN_EPSILON) { return base; }
  let sheenLightAlbedo = terraSampleSheenDirectionalAlbedo(noL, sheen.w);
  return terraGltfSheenDirect(
    base, incident, sheen.rgb, sheen.w, normal, viewDirection, lightDirection, sheenViewAlbedo, sheenLightAlbedo);
}
`;

const SHEEN_LIGHT_WGSL = `
fn terraStaticSheenLight(
  baseColor: vec3<f32>, metallic: f32, roughness: f32, normal: vec3<f32>,
  sheen: vec4<f32>, sheenViewAlbedo: f32, viewDirection: vec3<f32>,
  toLight: vec3<f32>, lightRadiance: vec3<f32>, distance: f32, range: f32,
) -> vec3<f32> {
  let base = terraPbrDirectLighting(
    baseColor, metallic, roughness, normal, viewDirection, toLight, lightRadiance, distance, range);
  if (all(sheen.rgb == vec3<f32>(0.0)) || distance >= range || range <= 0.0) { return base; }
  let ratio = distance / range;
  let fade = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
  let incident = max(lightRadiance, vec3<f32>(0.0)) * (fade * fade / max(distance * distance, 1.0e-4));
  return terraStaticApplySheenLight(base, normal, sheen, sheenViewAlbedo, viewDirection, toLight, incident);
}
`;

type TextureBindingPair = { readonly texture: number; readonly sampler: number };

export function terraStaticSheenBindingsWgsl(bindings: {
  readonly color: TextureBindingPair;
  readonly roughness: TextureBindingPair;
}): string {
  return `@group(1) @binding(${bindings.color.texture}) var sheenColorTexture: texture_2d<f32>;
@group(1) @binding(${bindings.color.sampler}) var sheenColorSampler: sampler;
@group(1) @binding(${bindings.roughness.texture}) var sheenRoughnessTexture: texture_2d<f32>;
@group(1) @binding(${bindings.roughness.sampler}) var sheenRoughnessSampler: sampler;`;
}

export const TERRA_STATIC_SHEEN_SAMPLE_WGSL = `  let sheenColor = material.sheenColorRoughness.rgb *
    textureSample(sheenColorTexture, sheenColorSampler, input.uv).rgb;
  let sheenRoughness = material.sheenColorRoughness.w *
    textureSample(sheenRoughnessTexture, sheenRoughnessSampler, input.uv).a;
  let sheen = vec4<f32>(sheenColor, sheenRoughness);
  var sheenViewAlbedo = 0.0;
  if (any(sheenColor > vec3<f32>(0.0))) {
    sheenViewAlbedo = terraSampleSheenDirectionalAlbedo(dot(normal, normalizedView), sheenRoughness);
  }`;

export function composeStaticRendererSheenShader(hdrLinear = false, bounded = false): string {
  const materialEnd = '  emissiveUvRow1: vec4<f32>,\n}';
  const textureEnd = '@group(1) @binding(10) var occlusionSampler: sampler;';
  const directStart = '  let direct = terraPbrDirectLighting(\n';
  const directArguments = '    normal,\n    viewDirection,\n    toLight,\n';
  const diffuseIbl = '    linearRadiance += diffuseIbl;';
  for (const marker of [materialEnd, textureEnd, directStart, directArguments, diffuseIbl]) {
    if (terraViewerShader.split(marker).length !== 2) {
      throw new TerraStaticGlbRendererError('Static sheen shader seam is missing or ambiguous: ' + marker.trim());
    }
  }
  const source = terraViewerShader
    .replace(materialEnd, '  emissiveUvRow1: vec4<f32>,\n  sheenColorRoughness: vec4<f32>,\n}')
    .replace(textureEnd, textureEnd + `
${terraStaticSheenBindingsWgsl(TERRA_STATIC_SHEEN_BINDINGS)}
${terraGltfSheenDirectionalAlbedoWgsl(1, LUT_BINDING)}
${TERRA_STATIC_SHEEN_LIGHT_WGSL}
${SHEEN_LIGHT_WGSL}`)
    .replace(directStart, `${TERRA_STATIC_SHEEN_SAMPLE_WGSL}
  let direct = terraStaticSheenLight(
`)
    .replace(directArguments, '    normal,\n    sheen,\n    sheenViewAlbedo,\n    viewDirection,\n    toLight,\n')
    .replace(diffuseIbl, `    let diffuseScale = terraGltfSheenBaseAlbedoScale(sheen.rgb, sheenViewAlbedo, 0.0);
    linearRadiance += diffuseIbl * diffuseScale;`);
  const shader = rendererShader(composeTerraGltfSheenShader(source), hdrLinear ? 'hdr-linear' : 'sdr');
  return bounded ? composeTerraPbrMultiLightShader(shader, 0, 'sheen') : shader;
}

export function createStaticRendererSheenPipelines(
  device: GPUDevice,
  layouts: StaticRendererDirectPipelineLayouts,
  format: GPUTextureFormat,
  hdrLinear = false,
): Promise<StaticRendererSheenPipelines> {
  return createStaticRendererPipelinesWithSheenLut(device, layouts, format, hdrLinear, {
    variant: 'sheen',
    materialBytes: TERRA_STATIC_SHEEN_MATERIAL_BYTES,
    textureSlots: Object.values(TERRA_STATIC_SHEEN_BINDINGS),
    lutBinding: LUT_BINDING,
    compose: composeStaticRendererSheenShader,
  });
}

export async function createStaticRendererPipelinesWithSheenLut(
  device: GPUDevice,
  layouts: StaticRendererDirectPipelineLayouts,
  format: GPUTextureFormat,
  hdrLinear: boolean,
  plan: {
    readonly variant: string;
    readonly materialBytes: number;
    readonly textureSlots: readonly TextureBindingPair[];
    readonly lutBinding: number;
    readonly compose: (hdrLinear: boolean, bounded: boolean) => string;
  },
): Promise<StaticRendererSheenPipelines> {
  const { variant, lutBinding } = plan;
  let lut: Awaited<ReturnType<typeof createTerraGltfSheenDirectionalAlbedoGpuResources>> | undefined;
  try {
    const visibility = GPUShaderStage.FRAGMENT;
    const pipelines = await createStaticRendererDirectPipelines(device, layouts, format, hdrLinear, {
      ...plan,
      additionalMaterialEntries: [
        { binding: lutBinding, visibility, texture: { sampleType: 'unfilterable-float' } },
        { binding: lutBinding + 1, visibility, buffer: { type: 'read-only-storage' } },
        { binding: lutBinding + 2, visibility, buffer: { type: 'read-only-storage' } },
      ],
    });
    lut = await createTerraGltfSheenDirectionalAlbedoGpuResources(device, getTerraGltfSheenDefaultDirectionalAlbedoLut());
    return {
      ...pipelines,
      lutEntries: [
        { binding: lutBinding, resource: lut.textureView },
        { binding: lutBinding + 1, resource: { buffer: lut.noVAxisBuffer } },
        { binding: lutBinding + 2, resource: { buffer: lut.roughnessAxisBuffer } },
      ],
      dispose: lut.dispose,
    };
  } catch (error) {
    lut?.dispose();
    throw error instanceof TerraStaticGlbRendererError ? error :
      new TerraStaticGlbRendererError('Static ' + variant + ' pipeline setup failed', { cause: error });
  }
}
