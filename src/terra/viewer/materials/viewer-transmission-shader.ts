import type { GltfTextureInfoDescriptor } from '../../gltf/materials/gltf-materials.ts';
import { prepareGltfTextureTransformGpuInputs } from '../../gltf/materials/gltf-texture-transform.ts';
import type { GltfTransmissionMaterialDescriptor } from '../../gltf/materials/gltf-transmission-materials.ts';
import { packViewerBaseColorUvTransform } from './viewer-base-color-uv.ts';
import { terraViewerShader } from './viewer-shader.ts';

export const TERRA_VIEWER_TRANSMISSION_UNIFORM_BYTES = 96;
export const TERRA_VIEWER_TRANSMISSION_BINDINGS = Object.freeze({
  uniform: 11,
  transmissionTexture: 12,
  transmissionSampler: 13,
  thicknessTexture: 14,
  thicknessSampler: 15,
  backgroundTexture: 0,
  backgroundSampler: 1,
});

export function packTerraViewerTransmissionUniform(material: GltfTransmissionMaterialDescriptor): Float32Array {
  if (material.ior.specularGlossinessCompatibility) {
    throw new RangeError('viewer transmission does not support the IOR=0 compatibility mode');
  }
  const attenuationDistance = material.attenuationDistance === Infinity ? 0 : Math.fround(material.attenuationDistance);
  if ((attenuationDistance === 0 && material.attenuationDistance !== Infinity) ||
      ![attenuationDistance, material.thicknessFactor, material.ior.ior].every((value) => Number.isFinite(Math.fround(value)))) {
    throw new RangeError('viewer transmission optical parameters must fit in Float32 uniforms');
  }
  const textureRows = (texture: GltfTextureInfoDescriptor | null) => {
    if (texture !== null && texture.texCoord !== 0) {
      throw new RangeError('viewer transmission and thickness textures require TEXCOORD_0');
    }
    return packViewerBaseColorUvTransform(texture?.textureTransform && prepareGltfTextureTransformGpuInputs(texture.textureTransform));
  };
  const values = new Float32Array(TERRA_VIEWER_TRANSMISSION_UNIFORM_BYTES / 4);
  values.set([material.transmissionFactor, material.thicknessFactor, material.ior.ior, attenuationDistance], 0);
  values.set(material.attenuationColor, 4);
  values.set(textureRows(material.transmissionTexture), 8);
  values.set(textureRows(material.thicknessTexture), 16);
  return values;
}

function transmissionWgsl(backgroundTexture: number, backgroundSampler: number): string {
  return String.raw`
struct TransmissionUniforms {
  factors: vec4<f32>,
  attenuationColor: vec4<f32>,
  transmissionUvRow0: vec4<f32>,
  transmissionUvRow1: vec4<f32>,
  thicknessUvRow0: vec4<f32>,
  thicknessUvRow1: vec4<f32>,
}

@group(1) @binding(${TERRA_VIEWER_TRANSMISSION_BINDINGS.uniform}) var<uniform> glass: TransmissionUniforms;
@group(1) @binding(${TERRA_VIEWER_TRANSMISSION_BINDINGS.transmissionTexture}) var transmissionTexture: texture_2d<f32>;
@group(1) @binding(${TERRA_VIEWER_TRANSMISSION_BINDINGS.transmissionSampler}) var transmissionSampler: sampler;
@group(1) @binding(${TERRA_VIEWER_TRANSMISSION_BINDINGS.thicknessTexture}) var thicknessTexture: texture_2d<f32>;
@group(1) @binding(${TERRA_VIEWER_TRANSMISSION_BINDINGS.thicknessSampler}) var thicknessSampler: sampler;

@group(3) @binding(${backgroundTexture}) var transmissionBackground: texture_2d<f32>;
@group(3) @binding(${backgroundSampler}) var transmissionBackgroundSampler: sampler;

fn terraVolumeAttenuation(pathLength: f32, attenuationDistance: f32, attenuationColor: vec3<f32>) -> vec3<f32> {
  if (pathLength <= 0.0 || attenuationDistance <= 0.0) {
    return vec3<f32>(1.0);
  }
  let distanceRatio = min(pathLength / attenuationDistance, 1e6);
  return pow(attenuationColor, vec3<f32>(distanceRatio));
}

fn terraGlassBackground(uv: vec2<f32>, roughness: f32) -> vec3<f32> {
  let levelCount = textureNumLevels(transmissionBackground);
  if (levelCount > 1u || roughness <= 0.0) {
    return textureSampleLevel(transmissionBackground, transmissionBackgroundSampler, uv, roughness * f32(levelCount - 1u)).rgb;
  }
  // Use a bounded filter footprint when the renderer supplies a single-mip snapshot.
  let size = vec2<f32>(textureDimensions(transmissionBackground));
  let radius = min(size.x, size.y) * 0.033 * roughness * roughness;
  let offset = radius / size;
  let center = textureSampleLevel(transmissionBackground, transmissionBackgroundSampler, uv, 0.0).rgb;
  let horizontal =
    textureSampleLevel(transmissionBackground, transmissionBackgroundSampler, uv + vec2<f32>(offset.x, 0.0), 0.0).rgb +
    textureSampleLevel(transmissionBackground, transmissionBackgroundSampler, uv - vec2<f32>(offset.x, 0.0), 0.0).rgb;
  let vertical =
    textureSampleLevel(transmissionBackground, transmissionBackgroundSampler, uv + vec2<f32>(0.0, offset.y), 0.0).rgb +
    textureSampleLevel(transmissionBackground, transmissionBackgroundSampler, uv - vec2<f32>(0.0, offset.y), 0.0).rgb;
  return center * 0.4 + (horizontal + vertical) * 0.15;
}

fn terraGlassTransmittedRadiance(
  pixel: vec2<f32>, worldPosition: vec3<f32>, normal: vec3<f32>, view: vec3<f32>,
  baseColor: vec3<f32>, roughness: f32, thickness: f32, ior: f32,
) -> vec3<f32> {
  let size = vec2<f32>(textureDimensions(transmissionBackground));
  var uv = pixel / size;
  var pathLength = 0.0;
  if (thickness > 0.0) {
    let rayOriginToExit = refract(-view, normal, 1.0 / ior);
    // Convert the world direction by the inverse model transform before measuring
    // mesh-space thickness. This handles nonuniform and inherited node scale.
    let localDirection = (transpose(model.normalMatrix) * vec4<f32>(rayOriginToExit, 0.0)).xyz;
    let localLength = length(localDirection);
    if (localLength > 0.0) {
      pathLength = thickness / localLength;
      let exitClip = scene.viewProjection * vec4<f32>(worldPosition + rayOriginToExit * pathLength, 1.0);
      if (exitClip.w > 1e-6) {
        let shifted = exitClip.xy / exitClip.w * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
        if (all(shifted >= vec2<f32>(0.0)) && all(shifted <= vec2<f32>(1.0))) {
          uv = shifted;
        }
      }
    }
  }
  let blur = clamp(roughness, 0.0, 1.0) * clamp(2.0 * (ior - 1.0), 0.0, 1.0);
  let absorption = terraVolumeAttenuation(pathLength, glass.factors.w, glass.attenuationColor.rgb);
  return terraGlassBackground(uv, blur) * absorption * baseColor;
}
`;
}

function replaceShaderSection(shader: string, source: string, replacement: string): string {
  if (shader.split(source).length !== 2) throw new Error('viewer transmission shader seam changed: ' + source);
  return shader.replace(source, replacement);
}

function composeTerraViewerTransmissionShader(shader: string, inputs: {
  readonly backgroundTexture: number;
  readonly backgroundSampler: number;
}, directFunction: 'terraPbrDirectLighting' | 'terraPatchGiPbrDirect'): string {
  const directCall = '  let direct = ' + directFunction + '(';
  const sections: Array<readonly [string, string]> = [
    ['  metallic: f32,\n  roughness: f32,\n  normal: vec3<f32>,\n  viewDirection: vec3<f32>,\n  lightDirection: vec3<f32>,',
      '  metallic: f32,\n  roughness: f32,\n  dielectricF0: f32,\n  transmission: f32,\n  normal: vec3<f32>,\n  viewDirection: vec3<f32>,\n  lightDirection: vec3<f32>,'],
    ['  let f0 = mix(vec3<f32>(0.04), albedo, metalness);', '  let f0 = mix(vec3<f32>(dielectricF0), albedo, metalness);'],
    ['  let diffuse = diffuseWeight * albedo / TERRA_PBR_PI;', '  let diffuse = diffuseWeight * albedo * (1.0 - transmission) / TERRA_PBR_PI;'],
    ['@group(2) @binding(0) var<uniform> model: ModelUniforms;',
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;\n' + transmissionWgsl(inputs.backgroundTexture, inputs.backgroundSampler)],
    [directCall, `  let transmissionUv = terraViewerTransformTextureUvRows(input.uv, glass.transmissionUvRow0, glass.transmissionUvRow1);
  let thicknessUv = terraViewerTransformTextureUvRows(input.uv, glass.thicknessUvRow0, glass.thicknessUvRow1);
  let transmission = glass.factors.x * textureSample(transmissionTexture, transmissionSampler, transmissionUv).r;
  let thickness = glass.factors.y * textureSample(thicknessTexture, thicknessSampler, thicknessUv).g;
  let ior = glass.factors.z;
  let reflectance = 1.0 - 2.0 / (ior + 1.0);
  let dielectricF0 = reflectance * reflectance;
` + directCall],
    ['    let f0 = mix(vec3<f32>(0.04), max(baseColorLinear, vec3<f32>(0.0)), metallic);',
      '    let f0 = mix(vec3<f32>(dielectricF0), max(baseColorLinear, vec3<f32>(0.0)), metallic);'],
    ['    let diffuseWeight = (vec3<f32>(1.0) - viewFresnel) * (1.0 - metallic);',
      '    let diffuseWeight = (vec3<f32>(1.0) - viewFresnel) * (1.0 - metallic) * (1.0 - transmission);'],
    ['  let linearColor = clamp(linearRadiance + emissiveLinear', `  let transmittedWeight = transmission * (1.0 - metallic);
  if (transmittedWeight > 0.0) {
    let fresnel = terraPbrFresnelSchlick(vec3<f32>(dielectricF0), clamp(dot(normal, normalizedView), 0.0, 1.0));
    let transmitted = terraGlassTransmittedRadiance(
      input.clipPosition.xy, input.worldPosition, normal, normalizedView, baseColorLinear, roughness, thickness, ior,
    );
    linearRadiance += transmitted * transmittedWeight * (vec3<f32>(1.0) - fresnel);
  }
  let linearColor = clamp(linearRadiance + emissiveLinear`],
  ];
  return sections.reduce((source, [from, to]) => replaceShaderSection(source, from, to), shader);
}

export function composeTerraViewerBoundedTransmissionShader(shader: string, textureBinding: number, samplerBinding: number): string {
  let source = composeTerraViewerTransmissionShader(shader, {
    backgroundTexture: textureBinding, backgroundSampler: samplerBinding,
  }, 'terraPatchGiPbrDirect');
  source = replaceShaderSection(source,
    '  worldPosition: vec3<f32>,\n) -> vec3<f32> {\n  let countValue = terraPatchGiLights[0].x;',
    '  worldPosition: vec3<f32>,\n  dielectricF0: f32,\n  transmission: f32,\n) -> vec3<f32> {\n  let countValue = terraPatchGiLights[0].x;');
  source = replaceShaderSection(source, 'normal, viewDirection, input.worldPosition);',
    'normal, viewDirection, input.worldPosition, dielectricF0, transmission);');
  const lightArguments = 'baseColor, metallic, roughness, normal, viewDirection,';
  // Four general light calls, plus the single-directional shortcut in the baseline shader.
  const calls = source.split(lightArguments).length - 1;
  if (calls !== 5) {
    throw new Error('viewer transmission bounded light call seams changed');
  }
  return source.replaceAll(lightArguments,
    'baseColor, metallic, roughness, dielectricF0, transmission, normal, viewDirection,');
}

export const terraViewerTransmissionShader = composeTerraViewerTransmissionShader(
  replaceShaderSection(terraViewerShader, '    roughness,\n    normal,\n    viewDirection,\n    toLight,',
    '    roughness,\n    dielectricF0,\n    transmission,\n    normal,\n    viewDirection,\n    toLight,'),
  TERRA_VIEWER_TRANSMISSION_BINDINGS,
  'terraPbrDirectLighting',
);
