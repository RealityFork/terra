import { composeTerraPbrLightingShader } from '../../lighting/pbr-lighting.ts';
import { TERRA_DIFFUSE_SH_EVALUATOR_WGSL } from '../../lighting/environment/diffuse-ibl-shader.ts';
import { directionalShadowPcfWgsl } from '../../lighting/shadows/directional-shadow.ts';
import { TERRA_GLTF_EMISSIVE_STRENGTH_WGSL } from '../../gltf/materials/gltf-emissive-strength.ts';
import { TERRA_VIEWER_PBR_TEXTURE_UV_WGSL } from './viewer-pbr-texture-uv.ts';

export const terraViewerShader = composeTerraPbrLightingShader(`
struct SceneUniforms {
  viewProjection: mat4x4<f32>,
  cameraPosition: vec4<f32>,
  lightPositionRange: vec4<f32>,
  lightRadiance: vec4<f32>,
}
struct DiffuseShUniforms {
  coefficients: array<vec4<f32>, 9>,
  controls: vec4<f32>,
}
struct MaterialUniforms {
  baseColorFactor: vec4<f32>,
  emissiveFactor: vec4<f32>,
  factors: vec4<f32>,
  alpha: vec4<f32>,
  baseColorUvRow0: vec4<f32>,
  baseColorUvRow1: vec4<f32>,
  metallicRoughnessUvRow0: vec4<f32>,
  metallicRoughnessUvRow1: vec4<f32>,
  emissiveUvRow0: vec4<f32>,
  emissiveUvRow1: vec4<f32>,
}
struct ModelUniforms {
  model: mat4x4<f32>,
  normalMatrix: mat4x4<f32>,
  orientation: vec4<f32>,
}
@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<uniform> diffuseSh: DiffuseShUniforms;
@group(1) @binding(0) var<uniform> material: MaterialUniforms;
@group(1) @binding(1) var baseColorTexture: texture_2d<f32>;
@group(1) @binding(2) var baseColorSampler: sampler;
@group(1) @binding(3) var metallicRoughnessTexture: texture_2d<f32>;
@group(1) @binding(4) var metallicRoughnessSampler: sampler;
@group(1) @binding(5) var emissiveTexture: texture_2d<f32>;
@group(1) @binding(6) var emissiveSampler: sampler;
@group(1) @binding(7) var normalTexture: texture_2d<f32>;
@group(1) @binding(8) var normalSampler: sampler;
@group(1) @binding(9) var occlusionTexture: texture_2d<f32>;
@group(1) @binding(10) var occlusionSampler: sampler;
@group(2) @binding(0) var<uniform> model: ModelUniforms;

${TERRA_DIFFUSE_SH_EVALUATOR_WGSL}

${TERRA_GLTF_EMISSIVE_STRENGTH_WGSL}

${TERRA_VIEWER_PBR_TEXTURE_UV_WGSL}

struct VertexInput {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) tangent: vec4<f32>,
  @location(4) color: vec4<f32>,
}
struct VertexOutput {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) worldPosition: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) worldTangent: vec3<f32>,
  @location(4) tangentSign: f32,
  @location(5) color: vec4<f32>,
}

fn safeNormalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let lengthSquared = dot(value, value);
  if (lengthSquared <= 1e-20) {
    return fallback;
  }
  return value * inverseSqrt(lengthSquared);
}

@vertex
fn vertexMain(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  let worldPosition = model.model * vec4<f32>(input.position, 1.0);
  output.clipPosition = scene.viewProjection * worldPosition;
  output.worldPosition = worldPosition.xyz;
  output.worldNormal = safeNormalize((model.normalMatrix * vec4<f32>(input.normal, 0.0)).xyz, vec3<f32>(0.0, 0.0, 1.0));
  output.worldTangent = (model.model * vec4<f32>(input.tangent.xyz, 0.0)).xyz;
  output.tangentSign = input.tangent.w * model.orientation.x;
  output.color = input.color;
  output.uv = input.uv;
  return output;
}

@fragment
fn fragmentMain(
  input: VertexOutput,
  @builtin(front_facing) frontFacing: bool
) -> @location(0) vec4<f32> {
  var normal = safeNormalize(input.worldNormal, vec3<f32>(0.0, 0.0, 1.0));
  if (material.factors.z > 0.5 && !frontFacing) {
    normal = -normal;
  }
  let uvHomogeneous = vec3<f32>(input.uv, 1.0);
  let baseColorUv = vec2<f32>(
    dot(material.baseColorUvRow0.xyz, uvHomogeneous),
    dot(material.baseColorUvRow1.xyz, uvHomogeneous),
  );
  let metallicRoughnessUv = terraViewerTransformTextureUvRows(
    input.uv, material.metallicRoughnessUvRow0, material.metallicRoughnessUvRow1);
  let emissiveUv = terraViewerTransformTextureUvRows(
    input.uv, material.emissiveUvRow0, material.emissiveUvRow1);
  let sampledBaseColor = textureSample(baseColorTexture, baseColorSampler, baseColorUv);
  let alpha = material.baseColorFactor.a * sampledBaseColor.a * input.color.a;
  if (material.alpha.x > 0.5 && material.alpha.x < 1.5 && alpha < material.alpha.y) {
    discard;
  }
  let normalTexel = textureSample(normalTexture, normalSampler, input.uv).xyz * 2.0 - vec3<f32>(1.0);
  let tangentNormal = safeNormalize(
    vec3<f32>(normalTexel.x * material.factors.w, normalTexel.y * material.factors.w, normalTexel.z),
    vec3<f32>(0.0, 0.0, 1.0),
  );
  let projectedTangent = input.worldTangent - normal * dot(normal, input.worldTangent);
  let tangentFallback = safeNormalize(
    cross(normal, vec3<f32>(0.0, 0.0, 1.0)),
    safeNormalize(cross(normal, vec3<f32>(0.0, 1.0, 0.0)), vec3<f32>(1.0, 0.0, 0.0)),
  );
  let tangent = safeNormalize(projectedTangent, tangentFallback);
  let bitangent = input.tangentSign * cross(normal, tangent);
  normal = safeNormalize(
    tangent * tangentNormal.x + bitangent * tangentNormal.y + normal * tangentNormal.z,
    normal,
  );
  let toLight = scene.lightPositionRange.xyz - input.worldPosition;
  let distanceToLight = length(toLight);
  let viewDirection = scene.cameraPosition.xyz - input.worldPosition;
  let normalizedView = safeNormalize(viewDirection, vec3<f32>(0.0, 0.0, 1.0));
  let baseColorLinear = material.baseColorFactor.rgb * sampledBaseColor.rgb * input.color.rgb;
  let sampledMetallicRoughness = textureSample(metallicRoughnessTexture, metallicRoughnessSampler, metallicRoughnessUv).gb;
  let roughness = material.factors.y * sampledMetallicRoughness.x;
  let metallic = clamp(material.factors.x * sampledMetallicRoughness.y, 0.0, 1.0);
  let sampledEmissive = textureSample(emissiveTexture, emissiveSampler, emissiveUv).rgb;
  let emissiveLinear = terraGltfEmissiveRadiance(
    material.emissiveFactor.rgb,
    sampledEmissive,
    material.emissiveFactor.a,
  );
  let direct = terraPbrDirectLighting(
    baseColorLinear,
    metallic,
    roughness,
    normal,
    viewDirection,
    toLight,
    scene.lightRadiance.rgb,
    distanceToLight,
    scene.lightPositionRange.w
  );

  var linearRadiance = direct;
  if (diffuseSh.controls.x > 0.5) {
    let sampledOcclusion = textureSample(occlusionTexture, occlusionSampler, input.uv).r;
    let occlusion = 1.0 + material.alpha.z * (sampledOcclusion - 1.0);
    let noV = clamp(dot(normal, normalizedView), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), max(baseColorLinear, vec3<f32>(0.0)), metallic);
    let viewFresnel = terraPbrFresnelSchlick(f0, noV);
    let diffuseWeight = (vec3<f32>(1.0) - viewFresnel) * (1.0 - metallic);
    var irradiance = diffuseSh.coefficients[0].rgb * 0.2820947918 * TERRA_SH_PI;
    if (diffuseSh.controls.y < 0.5) {
      irradiance = terraEvaluateDiffuseIrradianceSH(normal, diffuseSh.coefficients);
    }
    irradiance = max(irradiance, vec3<f32>(0.0));
    let diffuseIbl = irradiance * occlusion * baseColorLinear * diffuseWeight / TERRA_SH_PI;
    linearRadiance += diffuseIbl;
  }
  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));
  let outputAlpha = select(1.0, alpha, material.alpha.x > 1.5);
  return vec4<f32>(linearColor, outputAlpha);
}
`);

const TERRA_VIEWER_SSAO_BINDING = '@group(3) @binding(0) var ssaoVisibility: texture_2d<f32>;';

function withSsaoVisibility(shader: string, group: number, binding = 0): string {
  return shader
    .replace(
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;',
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;' + String.fromCharCode(10) +
        TERRA_VIEWER_SSAO_BINDING.replace('@group(3) @binding(0)', '@group(' + group + ') @binding(' + binding + ')'),
    )
    .replace(
      '    let diffuseIbl = irradiance * occlusion * baseColorLinear * diffuseWeight / TERRA_SH_PI;',
      '    let pixel = vec2<i32>(input.clipPosition.xy);' + String.fromCharCode(10) +
        '    let ssao = textureLoad(ssaoVisibility, pixel, 0).r;' + String.fromCharCode(10) +
        '    let diffuseIbl = irradiance * occlusion * baseColorLinear * diffuseWeight * ssao / TERRA_SH_PI;',
    );
}

export const terraViewerSsaoShader = withSsaoVisibility(terraViewerShader, 3);

export const terraViewerShadowShader = terraViewerShader
  .replace(
    '@group(0) @binding(1) var<uniform> diffuseSh: DiffuseShUniforms;',
    '@group(0) @binding(1) var<uniform> diffuseSh: DiffuseShUniforms;' + String.fromCharCode(10) +
      'struct ShadowLightUniforms { lightViewProjection: mat4x4<f32>, direction: vec4<f32>, radiance: vec4<f32> };' + String.fromCharCode(10) +
      '@group(0) @binding(2) var<uniform> shadowLight: ShadowLightUniforms;',
  )
  .replace(
    '@group(2) @binding(0) var<uniform> model: ModelUniforms;',
    `@group(2) @binding(0) var<uniform> model: ModelUniforms;

${directionalShadowPcfWgsl
  .replaceAll('@group(0) @binding(0)', '@group(3) @binding(0)')
  .replaceAll('@group(0) @binding(1)', '@group(3) @binding(1)')}`,
  )
  .replace(
    '  var linearRadiance = direct;',
    `  var linearRadiance = direct;
  if (material.alpha.x < 0.5) {
    let lightDirection = safeNormalize(shadowLight.direction.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let directionalDirect = terraPbrDirectLighting(
      baseColorLinear, metallic, roughness, normal, viewDirection, lightDirection,
      shadowLight.radiance.rgb, 1.0, 1000000.0);
    let shadowClip = shadowLight.lightViewProjection * vec4<f32>(input.worldPosition, 1.0);
    linearRadiance = directionalDirect * terraDirectionalShadow(shadowClip, 0.001);
  }`,
  );

export const terraViewerShadowSsaoShader = withSsaoVisibility(terraViewerShadowShader, 3, 2);

