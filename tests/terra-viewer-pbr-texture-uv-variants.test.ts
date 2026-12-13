import assert from 'node:assert/strict';
import test from 'node:test';
import {
  TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS,
  extendViewerShaderForPbrTextureUvProbe,
  validateViewerPbrTextureUvVariantSource,
} from './terra-viewer-pbr-texture-uv-variants.ts';

test('production 160-byte MaterialUniforms ABI is present across every viewer shader variant', () => {
  assert.deepEqual(
    TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS.map(([name]) => name),
    ['direct', 'ssao', 'directional-shadow', 'directional-shadow+ssao', 'csm-box9', 'csm-cross5', 'specular-ibl'],
  );
  for (const [name, shader] of TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS) {
    assert.doesNotThrow(() => validateViewerPbrTextureUvVariantSource(shader), name);
  }
});

test('MR and emissive production samples keep independent transformed coordinates in the existing binding', () => {
  const shader = TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS.find(([name]) => name === 'specular-ibl')![1];
  const production = extendViewerShaderForPbrTextureUvProbe(shader);
  assert.equal(production, shader);
  assert.match(production, /metallicRoughnessUvRow0: vec4<f32>/);
  assert.match(production, /metallicRoughnessUvRow1: vec4<f32>/);
  assert.match(production, /emissiveUvRow0: vec4<f32>/);
  assert.match(production, /emissiveUvRow1: vec4<f32>/);
  assert.match(production, /textureSample\(metallicRoughnessTexture, metallicRoughnessSampler, metallicRoughnessUv\)/);
  assert.match(production, /textureSample\(emissiveTexture, emissiveSampler, emissiveUv\)/);
  assert.match(production, /@group\(1\) @binding\(0\) var<uniform> material: MaterialUniforms;/);
  assert.ok(Array.from(production.matchAll(/@group\((\d+)\)/g)).every(
    (match) => Number(match[1]) <= 3,
  ));
});

test('variant probe fails closed if the production shader material/sample seams drift', () => {
  const source = TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS[0]![1];
  assert.throws(() => extendViewerShaderForPbrTextureUvProbe(source.replace('metallicRoughnessUvRow1', 'renamedRow')), /missing metallicRoughnessUvRow1/);
  assert.throws(() => extendViewerShaderForPbrTextureUvProbe(source.replace('metallicRoughnessSampler, metallicRoughnessUv', 'metallicRoughnessSampler, someOtherUv')), /samples must use their independent UVs/);
});
