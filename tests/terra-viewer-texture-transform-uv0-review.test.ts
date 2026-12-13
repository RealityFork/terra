import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';
import { buildViewerTextureTransformFixtureGlb } from './support/terra/fixtures/viewer-texture-transform-fixture.ts';
import { prepareViewerBaseColorTextureTransforms } from '../src/terra/viewer/materials/viewer-base-color-texture-transform.ts';
import { prepareViewerPbrTextureUvTransforms } from '../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';

function pbrSource(): { document: Record<string, any>; primitive: ReturnType<typeof parseStaticGLB>['primitives'][number] } {
  const bytes = buildViewerPbrTextureUvFixtureGlb();
  const document = parseGLB(bytes).json as Record<string, any>;
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  return { document, primitive: imported.primitives[0]! };
}

function texturedInfoAt(document: Record<string, any>, path: 'baseColor' | 'metallicRoughness' | 'emissive' | 'normal' | 'occlusion'): Record<string, any> {
  const material = document.materials[0];
  switch (path) {
    case 'baseColor':
      return material.pbrMetallicRoughness.baseColorTexture;
    case 'metallicRoughness':
      return material.pbrMetallicRoughness.metallicRoughnessTexture;
    case 'emissive':
      return material.emissiveTexture;
    case 'normal':
      return material.normalTexture;
    case 'occlusion':
      return material.occlusionTexture;
  }
}

function setTextureInfo(document: Record<string, any>, path: 'baseColor' | 'metallicRoughness' | 'emissive' | 'normal' | 'occlusion', info: Record<string, any>): void {
  const material = document.materials[0];
  switch (path) {
    case 'baseColor':
      material.pbrMetallicRoughness.baseColorTexture = info;
      break;
    case 'metallicRoughness':
      material.pbrMetallicRoughness.metallicRoughnessTexture = info;
      break;
    case 'emissive':
      material.emissiveTexture = info;
      break;
    case 'normal':
      material.normalTexture = info;
      break;
    case 'occlusion':
      material.occlusionTexture = info;
      break;
  }
}

test('baseColor core texCoord 1 without KHR transform is rejected by the UV0-only viewer adapter', () => {
  const { document, primitive } = pbrSource();
  const info = { index: 0, texCoord: 1 };
  setTextureInfo(document, 'baseColor', info);
  const descriptors = resolveGltfMaterialDescriptors(document, 2, { textureTransformHandling: 'external' });
  assert.equal(descriptors.materials[0]!.textures.baseColor?.texCoord, 1);
  assert.throws(
    () => prepareViewerBaseColorTextureTransforms(document, [primitive], { enabled: true }),
    /TEXCOORD_0/,
  );
});

test('metallicRoughness core texCoord 1 without KHR transform is rejected instead of packing identity UV0 rows', () => {
  const { document, primitive } = pbrSource();
  setTextureInfo(document, 'metallicRoughness', { index: 0, texCoord: 1 });
  const descriptors = resolveGltfMaterialDescriptors(document, 2, { textureTransformHandling: 'external' });
  assert.equal(descriptors.materials[0]!.textures.metallicRoughness?.texCoord, 1);
  assert.throws(
    () => prepareViewerPbrTextureUvTransforms(document, [primitive], { enabled: true }),
    /TEXCOORD_0/,
  );
});

test('emissive core texCoord 1 without KHR transform is rejected instead of sampling TEXCOORD_0', () => {
  const { document, primitive } = pbrSource();
  setTextureInfo(document, 'emissive', { index: 1, texCoord: 1 });
  const descriptors = resolveGltfMaterialDescriptors(document, 2, { textureTransformHandling: 'external' });
  assert.equal(descriptors.materials[0]!.textures.emissive?.texCoord, 1);
  assert.throws(
    () => prepareViewerPbrTextureUvTransforms(document, [primitive], { enabled: true }),
    /TEXCOORD_0/,
  );
});

for (const slot of ['normal', 'occlusion'] as const) {
  test(slot + ' core texCoord 1 without KHR transform is rejected instead of silently using UV0', () => {
    const { document, primitive } = pbrSource();
    setTextureInfo(document, slot, { index: 0, texCoord: 1 });
    const descriptors = resolveGltfMaterialDescriptors(document, 2, { textureTransformHandling: 'external' });
    assert.equal(descriptors.materials[0]!.textures[slot]?.texCoord, 1);
    assert.throws(
      () => prepareViewerPbrTextureUvTransforms(document, [primitive], { enabled: true }),
      /TEXCOORD_0/,
    );
  });
}

test('UV0 baseline and KHR extension override to UV0 remain accepted', () => {
  const { document: pbrDocument, primitive: pbrPrimitive } = pbrSource();
  const mrInfo = texturedInfoAt(pbrDocument, 'metallicRoughness');
  mrInfo.texCoord = 1;
  const mrExtensions = mrInfo.extensions as Record<string, Record<string, any>>;
  mrExtensions[KHR_TEXTURE_TRANSFORM]!.texCoord = 0;
  const pbrDescriptors = resolveGltfMaterialDescriptors(pbrDocument, 2, { textureTransformHandling: 'external' });
  assert.equal(pbrDescriptors.materials[0]!.textures.metallicRoughness?.texCoord, 0);
  const preparedPbr = prepareViewerPbrTextureUvTransforms(pbrDocument, [pbrPrimitive], { enabled: true });
  assert.equal(preparedPbr.get(0)?.metallicRoughness?.texCoord, 0);

  const baseBytes = buildViewerTextureTransformFixtureGlb();
  const baseDocument = parseGLB(baseBytes).json as Record<string, any>;
  const importedBase = parseStaticGLB(baseBytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const baseInfo = texturedInfoAt(baseDocument, 'baseColor');
  baseInfo.texCoord = 1;
  const baseExtensions = baseInfo.extensions as Record<string, Record<string, any>>;
  baseExtensions[KHR_TEXTURE_TRANSFORM]!.texCoord = 0;
  const baseDescriptors = resolveGltfMaterialDescriptors(baseDocument, 1, { textureTransformHandling: 'external' });
  assert.equal(baseDescriptors.materials[0]!.textures.baseColor?.texCoord, 0);
  const preparedBase = prepareViewerBaseColorTextureTransforms(
    baseDocument,
    importedBase.primitives,
    { enabled: true, usedMeshIndices: new Set([0]) },
  );
  assert.equal(preparedBase.get(0)?.texCoord, 0);
});
