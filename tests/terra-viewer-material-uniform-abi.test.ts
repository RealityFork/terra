import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assertTerraViewerMaterialUniformAbi,
  assertTerraViewerMaterialUniformLayoutEntry,
  assertTerraViewerMaterialUniformPayload,
  createTerraViewerMaterialUniformBindingEntry,
  createTerraViewerMaterialUniformLayoutEntry,
  inspectTerraViewerMaterialUniformAbi,
  TerraViewerMaterialAbiError,
  TERRA_VIEWER_MATERIAL_ABI_160_ID,
  TERRA_VIEWER_MATERIAL_ABI_224_ID,
} from '../src/terra/viewer/materials/viewer-material-uniform-abi.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { composeTerraGltfPunctualPbrViewerShader } from '../src/terra/gltf/lighting/gltf-punctual-pbr-renderer.ts';
import { TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES } from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import { withTerraViewerNormalOcclusionTextureUv } from '../src/terra/viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { withTerraViewerPbrTextureUv1 } from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS } from './terra-viewer-pbr-texture-uv-variants.ts';

test('direct, SSAO, directional shadow, CSM and specular production paths retain the 160-byte ABI', () => {
  for (const [name, shader] of TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS) {
    const abi = inspectTerraViewerMaterialUniformAbi(shader);
    assert.equal(abi.id, TERRA_VIEWER_MATERIAL_ABI_160_ID, name);
    assert.equal(abi.byteLength, 160, name);
    assert.equal(assertTerraViewerMaterialUniformAbi(shader, 160).id, abi.id, name);
    assert.equal(
      inspectTerraViewerMaterialUniformAbi(withTerraViewerPbrTextureUv1(shader)).byteLength,
      160,
      name + ' with MR/emissive UV1',
    );
    assert.equal(
      inspectTerraViewerMaterialUniformAbi(withTerraViewerNormalOcclusionTextureUv(shader)).byteLength,
      224,
      name + ' with normal/occlusion UV0 transforms',
    );
    assert.equal(
      inspectTerraViewerMaterialUniformAbi(
        withTerraViewerNormalOcclusionTextureUv(withTerraViewerPbrTextureUv1(shader)),
      ).byteLength,
      224,
      name + ' combined UV1 plus normal/occlusion transform path',
    );
  }
  const hizColorShader = terraViewerShader;
  assert.equal(inspectTerraViewerMaterialUniformAbi(hizColorShader).byteLength, 160,
    'Hi-Z uses the existing viewer color shader ABI');
  assert.equal(TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES, 160,
    'punctual renderer retains its declared 160-byte material binding');
  assert.equal(
    inspectTerraViewerMaterialUniformAbi(composeTerraGltfPunctualPbrViewerShader()).byteLength,
    160,
    'punctual shader composition preserves the baseline material ABI',
  );
});

test('normal/occlusion extension is a distinct 224-byte ABI and composes with or without UV1', () => {
  const extended = withTerraViewerNormalOcclusionTextureUv(terraViewerShader);
  const combined = withTerraViewerNormalOcclusionTextureUv(withTerraViewerPbrTextureUv1(terraViewerShader));
  assert.equal(inspectTerraViewerMaterialUniformAbi(extended).id, TERRA_VIEWER_MATERIAL_ABI_224_ID);
  assert.equal(inspectTerraViewerMaterialUniformAbi(extended).byteLength, 224);
  assert.equal(inspectTerraViewerMaterialUniformAbi(combined).byteLength, 224);
  assert.equal(assertTerraViewerMaterialUniformAbi(combined, TERRA_VIEWER_MATERIAL_ABI_224_ID).byteLength, 224);

  assert.throws(
    () => assertTerraViewerMaterialUniformAbi(extended, TERRA_VIEWER_MATERIAL_ABI_160_ID),
    /caller expected/,
  );
  assert.throws(
    () => assertTerraViewerMaterialUniformAbi(terraViewerShader, TERRA_VIEWER_MATERIAL_ABI_224_ID),
    /caller expected/,
  );
});

test('payload and GPU binding contracts reject a 160-byte material buffer for a 224-byte shader', () => {
  const baseline = terraViewerShader;
  const extended = withTerraViewerNormalOcclusionTextureUv(baseline);
  assert.equal(assertTerraViewerMaterialUniformPayload(baseline, new Uint8Array(160)).byteLength, 160);
  assert.equal(assertTerraViewerMaterialUniformPayload(extended, new Uint8Array(224)).byteLength, 224);
  assert.throws(
    () => assertTerraViewerMaterialUniformPayload(extended, new Uint8Array(160)),
    /payload has 160 bytes; shader ABI requires 224/,
  );
  assert.throws(
    () => assertTerraViewerMaterialUniformPayload(baseline, new Uint8Array(224)),
    /payload has 224 bytes; shader ABI requires 160/,
  );

  const baselineLayout = createTerraViewerMaterialUniformLayoutEntry(baseline, 2);
  const extendedLayout = createTerraViewerMaterialUniformLayoutEntry(extended, 2);
  assert.equal(baselineLayout.buffer?.minBindingSize, 160);
  assert.equal(extendedLayout.buffer?.minBindingSize, 224);
  assert.equal(assertTerraViewerMaterialUniformLayoutEntry(baseline, baselineLayout).byteLength, 160);
  assert.equal(assertTerraViewerMaterialUniformLayoutEntry(extended, extendedLayout).byteLength, 224);
  assert.throws(
    () => assertTerraViewerMaterialUniformLayoutEntry(extended, baselineLayout),
    /minBindingSize 224/,
  );
  assert.throws(
    () => assertTerraViewerMaterialUniformLayoutEntry(baseline, extendedLayout),
    /minBindingSize 160/,
  );

  const baselineBuffer = { size: 160 } as GPUBuffer;
  const extendedBuffer = { size: 224 } as GPUBuffer;
  assert.equal(
    (createTerraViewerMaterialUniformBindingEntry(baseline, baselineBuffer).resource as GPUBufferBinding).size,
    160,
  );
  assert.equal(
    (createTerraViewerMaterialUniformBindingEntry(extended, extendedBuffer).resource as GPUBufferBinding).size,
    224,
  );
  assert.throws(
    () => createTerraViewerMaterialUniformBindingEntry(extended, baselineBuffer),
    /buffer has 160 bytes; shader ABI requires at least 224/,
  );
});

test('unknown material field counts and partially extended layouts fail closed', () => {
  const tooMany = terraViewerShader.replace(
    '  emissiveUvRow1: vec4<f32>,',
    '  emissiveUvRow1: vec4<f32>,\n  accidental: vec4<f32>,',
  );
  assert.throws(() => inspectTerraViewerMaterialUniformAbi(tooMany), TerraViewerMaterialAbiError);

  const partialExtension = withTerraViewerNormalOcclusionTextureUv(terraViewerShader)
    .replace('  occlusionUvRow1: vec4<f32>,\n', '');
  assert.throws(() => inspectTerraViewerMaterialUniformAbi(partialExtension), /expected 10 or 14 vec4 fields/);

  const reordered = withTerraViewerNormalOcclusionTextureUv(terraViewerShader)
    .replace('  normalUvRow0: vec4<f32>,\n  normalUvRow1: vec4<f32>,',
      '  normalUvRow1: vec4<f32>,\n  normalUvRow0: vec4<f32>,');
  assert.throws(() => inspectTerraViewerMaterialUniformAbi(reordered), /field order/);
});
