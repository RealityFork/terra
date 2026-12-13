import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateSpecularSplitSum, integrateSpecularBrdfLut } from '../src/terra/lighting/environment/specular-ibl.ts';
import { convertRadianceStandardRgbToLinearSrgb } from '../src/terra/lighting/environment/radiance-color.ts';
import {
  terraViewerShader,
  terraViewerShadowShader,
  terraViewerSsaoShader,
  terraViewerShadowSsaoShader,
} from '../src/terra/viewer/materials/viewer-shader.ts';
import {
  MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK,
  TERRA_SPECULAR_IBL_BINDINGS,
  TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
  TERRA_SPECULAR_IBL_OCCLUSION_POLICY,
  TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE,
  TERRA_SPECULAR_IBL_ROUGHNESS_ALPHA_FLOORS,
  TERRA_SPECULAR_IBL_ROUGHNESS_NOTE,
  assertTerraSpecularIblDeviceLimits,
  assertTerraSpecularIblSampleWork,
  estimateTerraSpecularIblRecommendedSampleWork,
  estimateTerraSpecularIblSampleWork,
  estimateTerraSpecularIblTextureFootprint,
  resolveTerraSpecularIblNoV,
  rotateTerraSpecularReflectionForEnvironmentYaw,
  validateTerraSpecularIblDeviceLimits,
  withTerraSpecularIbl,
  type TerraSpecularIblTextureRequest,
} from '../src/terra/lighting/environment/specular-ibl-shader.ts';

const textureRequest: TerraSpecularIblTextureRequest = {
  faceSize: 32,
  mipCount: 6,
  brdfWidth: 64,
  brdfHeight: 64,
};

const viewerLikeShader = `
struct ModelUniforms { model: mat4x4<f32>, }
@group(2) @binding(0) var<uniform> model: ModelUniforms;
fn fragmentMain() -> vec4<f32> {
  let baseColorLinear = vec3<f32>(0.5);
  let normalizedView = vec3<f32>(0.0, 0.0, 1.0);
  let roughness = 0.4;
  let metallic = 0.7;
  let normal = vec3<f32>(0.0, 0.0, 1.0);
  var linearRadiance = direct;
  if (diffuseSh.controls.x > 0.5) {
    let diffuseIbl = irradiance * occlusion * baseColorLinear;
    linearRadiance += diffuseIbl;
  }
  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));
  return vec4<f32>(linearColor, 1.0);
}
`;

test('specular source composition uses reserved group-zero slots and injects once before the final HDR clamp', () => {
  const shader = withTerraSpecularIbl(viewerLikeShader);
  assert.match(shader, /@group\(0\) @binding\(3\) var terraSpecularEnvironment:/);
  assert.match(shader, /@group\(0\) @binding\(4\) var terraSpecularEnvironmentSampler:/);
  assert.match(shader, /@group\(0\) @binding\(5\) var terraSpecularBrdfLut:/);
  assert.match(shader, /@group\(0\) @binding\(6\) var terraSpecularBrdfSampler:/);
  assert.match(shader, /@group\(0\) @binding\(7\) var<uniform> terraSpecularIblControls:/);
  assert.equal((shader.match(/terraEvaluateSpecularIbl\(normal, normalizedView, roughness, specularF0\)/g) ?? []).length, 1);
  assert.ok(shader.indexOf('linearRadiance += diffuseIbl;') < shader.indexOf('linearRadiance += terraEvaluateSpecularIbl'));
  assert.ok(shader.indexOf('linearRadiance += terraEvaluateSpecularIbl') < shader.indexOf('let linearColor = clamp'));
  assert.match(shader, /terraSpecularIblRotateY/);
  assert.match(shader, /return environment \* \(f0 \* dfg\.x \+ vec3<f32>\(dfg\.y\)\);/);
  assert.doesNotMatch(shader, /return max\(environment/);
  assert.match(shader, /mix\(vec3<f32>\(0.04\), max\(baseColorLinear, vec3<f32>\(0.0\)\), metallic\)/);
  assert.equal(TERRA_SPECULAR_IBL_BINDINGS.group, 0);
  assert.equal(TERRA_SPECULAR_IBL_BINDINGS.requiredBindGroupCount, 4);
  assert.equal(TERRA_SPECULAR_IBL_BINDINGS.controls, 7);
  assert.doesNotMatch(shader, /@group\(4\)/);
});

test('Radiance RGB sampling converts to signed linear sRGB without clipping before final output clamp', () => {
  const convertedGreen = convertRadianceStandardRgbToLinearSrgb([0, 1, 0]);
  assert.ok(convertedGreen[0]! < 0, 'standard Radiance green is outside the sRGB gamut');
  assert.equal(
    TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
    'radiance-standard-rgb-to-linear-srgb-preserve-xyz-no-adaptation-v1',
  );
  const shader = withTerraSpecularIbl(terraViewerShader);
  assert.match(shader, /dot\(vec3<f32>\(1\.24674125, -0\.0417652466, 0\.0\), radiance\)/);
  assert.match(shader, /0\.948278923 \* radiance\.y/);
  assert.match(shader, /dot\(vec3<f32>\(0\.0, 0\.0111834121, 0\.897441223\), radiance\)/);
  assert.match(shader, /let environment = terraRadianceStandardRgbToLinearSrgb\(environmentRadiance\);/);
  assert.match(shader, /return environment \* \(f0 \* dfg\.x \+ vec3<f32>\(dfg\.y\)\);/);
  assert.ok(shader.indexOf('linearRadiance += terraEvaluateSpecularIbl') < shader.indexOf('let linearColor = clamp'));
});

test('the helper composes against the actual viewer PBR source without changing its baseline export', () => {
  const variant = withTerraSpecularIbl(terraViewerShader);
  assert.ok(variant.startsWith(terraViewerShader.slice(0, terraViewerShader.indexOf('@group(2) @binding(0) var<uniform> model: ModelUniforms;'))));
  assert.match(variant, /terraEvaluateSpecularIbl\(normal, normalizedView, roughness, specularF0\)/);
  assert.equal((terraViewerShader.match(/terraEvaluateSpecularIbl/g) ?? []).length, 0);
  assert.equal((variant.match(/terraEvaluateSpecularIbl\(normal, normalizedView, roughness, specularF0\)/g) ?? []).length, 1);
});

test('back-facing views return black while exact grazing keeps the LUT endpoint', () => {
  const lut = integrateSpecularBrdfLut({ width: 16, height: 16, sampleCount: 32 });
  const grazing = resolveTerraSpecularIblNoV([0, 0, 1], [1, 0, 0]);
  const backFacing = resolveTerraSpecularIblNoV([0, 0, 1], [0, 0, -1]);
  assert.equal(grazing, 0);
  assert.equal(backFacing, null);
  assert.equal(resolveTerraSpecularIblNoV([1e308, 0, 0], [1e308, 0, 0]), 1);
  assert.equal(resolveTerraSpecularIblNoV([1e-320, 0, 0], [1e-320, 0, 0]), 1);
  const grazingResponse = evaluateSpecularSplitSum(lut, grazing!, 0.5, [0.04, 0.04, 0.04]);
  assert.ok(grazingResponse.some((value) => value > 0), 'CPU split-sum retains grazing-angle response');
  const backFacingResponse: [number, number, number] = backFacing === null
    ? [0, 0, 0]
    : evaluateSpecularSplitSum(lut, backFacing, 0.5, [0.04, 0.04, 0.04]);
  assert.deepEqual(backFacingResponse, [0, 0, 0], 'CPU oracle rejects raw N·V < 0 before LUT lookup');
  const shader = withTerraSpecularIbl(terraViewerShader);
  assert.match(shader, /clamp\(noV, 0\.5 \/ lutDimensions\.x, 1.0 - 0\.5 \/ lutDimensions\.x\)/);
  assert.match(shader, /let rawNoV = dot\(normal, viewDirection\);\s*if \(rawNoV < 0\.0\) \{ return vec3<f32>\(0\.0\); \}\s*let noV = clamp\(rawNoV, 0\.0, 1\.0\);/);
});

test('inverse lookup maps a +yaw-rotated -Z direction back to base +X', () => {
  const direction = rotateTerraSpecularReflectionForEnvironmentYaw([0, 0, -1], Math.PI / 2);
  assert.ok(Math.abs(direction[0] - 1) < 1e-12);
  assert.ok(Math.abs(direction[1]) < 1e-12);
  assert.ok(Math.abs(direction[2]) < 1e-12);
  const shader = withTerraSpecularIbl(terraViewerShader);
  assert.match(shader, /let inverseYaw = -environmentYaw;/);
});

test('specular bindings compose with direct, shadow, SSAO and combined shadow-SSAO shader sources', () => {
  const variants = [terraViewerShader, terraViewerShadowShader, terraViewerSsaoShader, terraViewerShadowSsaoShader];
  for (const source of variants) {
    const shader = withTerraSpecularIbl(source);
    assert.match(shader, /@group\(0\) @binding\(7\) var<uniform> terraSpecularIblControls:/);
    assert.doesNotMatch(shader, /@group\(4\)/);
  }
});

test('composition fails closed for stale base shaders or occupied binding slots', () => {
  assert.throws(
    () => withTerraSpecularIbl('fn fragmentMain() -> vec4<f32> { return vec4<f32>(0.0); }'),
    /composition markers/,
  );
  assert.throws(
    () => withTerraSpecularIbl(viewerLikeShader.replace(
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;',
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;\n@group(0) @binding(3) var terraSpecularEnvironment: texture_cube<f32>;',
    )),
    /reserved specular IBL group-zero binding/,
  );
  assert.throws(
    () => withTerraSpecularIbl(viewerLikeShader.replace(
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;',
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;\\n@group(0) @binding(3) var otherTexture: texture_2d<f32>;',
    )),
    /reserved specular IBL group-zero binding/,
  );
  assert.throws(
    () => withTerraSpecularIbl(viewerLikeShader + '\\n' + '@group(2) @binding(0) var<uniform> model: ModelUniforms;'),
    /each specular IBL insertion marker exactly once/,
  );
  assert.throws(
    () => withTerraSpecularIbl(viewerLikeShader.replace('let roughness = 0.4;', 'let surfaceRoughness = 0.4;')),
    /metallic-roughness fragment inputs/,
  );
});

test('fixed viewer work profile is below the aggregate CPU sample-work cap', () => {
  assert.deepEqual(TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE, {
    faceSize: 32,
    prefilterSamples: 64,
    brdfWidth: 64,
    brdfHeight: 64,
    brdfSamples: 128,
  });
  const request = { ...TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE, mipCount: 6 };
  assert.equal(estimateTerraSpecularIblSampleWork(request), 661_376);
  assert.equal(estimateTerraSpecularIblRecommendedSampleWork(), 661_376);
  assert.ok(estimateTerraSpecularIblRecommendedSampleWork() < MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK);
  assert.doesNotThrow(() => assertTerraSpecularIblSampleWork(request));

  const maximalRequest = {
    faceSize: 128,
    mipCount: 8,
    prefilterSamples: 4096,
    brdfWidth: 512,
    brdfHeight: 512,
    brdfSamples: 4096,
  };
  assert.ok(estimateTerraSpecularIblSampleWork(maximalRequest) > MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK);
  assert.throws(() => assertTerraSpecularIblSampleWork(maximalRequest), /sample-work units; limit is/);
  assert.throws(
    () => estimateTerraSpecularIblSampleWork({ ...request, mipCount: 99 }),
    /cube mip count/,
  );
});

test('texture limits require existing four bind groups, six cube layers and bounded dimensions', () => {
  const limits = {
    maxBindGroups: 4,
    maxTextureDimension2D: 8192,
    maxTextureArrayLayers: 256,
  };
  assert.doesNotThrow(() => validateTerraSpecularIblDeviceLimits(limits, textureRequest));
  assert.doesNotThrow(() => assertTerraSpecularIblDeviceLimits(limits, textureRequest));
  assert.throws(
    () => validateTerraSpecularIblDeviceLimits({ ...limits, maxBindGroups: 3 }, textureRequest),
    /four-group/,
  );
  assert.throws(
    () => validateTerraSpecularIblDeviceLimits({ ...limits, maxTextureArrayLayers: 5 }, textureRequest),
    /six cubemap/,
  );
  assert.throws(
    () => validateTerraSpecularIblDeviceLimits({ ...limits, maxTextureDimension2D: 31 }, textureRequest),
    /maxTextureDimension2D/,
  );
  assert.throws(
    () => validateTerraSpecularIblDeviceLimits(limits, { ...textureRequest, brdfWidth: 513 }),
    /BRDF LUT width/,
  );
});

test('rgba16float payload and padded upload footprint are distinct and exact', () => {
  const footprint = estimateTerraSpecularIblTextureFootprint({
    faceSize: 4,
    mipCount: 3,
    brdfWidth: 8,
    brdfHeight: 4,
  });
  assert.equal(footprint.cubeTextureBytes, 1_008);
  assert.equal(footprint.brdfTextureBytes, 256);
  assert.equal(footprint.totalTextureBytes, 1_264);
  assert.equal(footprint.cubeUploadBytes, 10_752);
  assert.equal(footprint.brdfUploadBytes, 1_024);
  assert.equal(footprint.totalUploadBytes, 11_776);
  assert.ok(footprint.totalUploadBytes > footprint.totalTextureBytes);
  assert.throws(
    () => estimateTerraSpecularIblTextureFootprint({ ...textureRequest, mipCount: 99 }),
    /cube mip count/,
  );
});

test('roughness alpha mismatch and diffuse-only occlusion policy are explicit', () => {
  assert.equal(TERRA_SPECULAR_IBL_ROUGHNESS_ALPHA_FLOORS.prototype, 1e-4);
  assert.equal(TERRA_SPECULAR_IBL_ROUGHNESS_ALPHA_FLOORS.viewerDirectPbr, 2.5e-3);
  assert.equal(TERRA_SPECULAR_IBL_ROUGHNESS_ALPHA_FLOORS.agreementFromPerceptualRoughness, 0.05);
  assert.match(TERRA_SPECULAR_IBL_ROUGHNESS_NOTE, /differ below perceptual roughness 0\.05/);
  assert.match(TERRA_SPECULAR_IBL_OCCLUSION_POLICY, /not multiplied by material occlusion or screen-space AO/);
});
