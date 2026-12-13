import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';
import {
  packViewerPbrTextureUvTransforms,
  prepareViewerPbrTextureUvTransforms,
  TERRA_VIEWER_PBR_TEXTURE_UV_UNIFORM_BYTES,
} from '../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';

function source(): { document: Record<string, unknown>; primitive: ReturnType<typeof parseStaticGLB>['primitives'][number] } {
  const bytes = buildViewerPbrTextureUvFixtureGlb();
  const document = parseGLB(bytes).json as Record<string, unknown>;
  const imported = parseStaticGLB(bytes, { textureHandling: 'external', textureTransformHandling: 'external' });
  assert.equal(imported.primitives.length, 1);
  const scene = importGltfScene(document);
  assert.equal(scene.meshInstances.length, 1);
  assert.equal(scene.meshInstances[0]?.meshIndex, 0);
  return { document, primitive: imported.primitives[0]! };
}

test('sample GLB embeds both images and the production resolver decodes them', async () => {
  const parsed = parseGLB(buildViewerPbrTextureUvFixtureGlb());
  assert.ok(parsed.bin);
  const document = parsed.json as Record<string, unknown>;
  const imageDefs = document.images as Array<Record<string, unknown>>;
  assert.equal(imageDefs.length, 2);
  assert.ok(imageDefs.every((image) => typeof image.bufferView === 'number' && image.mimeType === 'image/png'));
  let decodeCalls = 0;
  const resolution = await resolveGltfTextureImages(
    document as unknown as Parameters<typeof resolveGltfTextureImages>[0],
    [parsed.bin],
    { createImageBitmap: async (blob) => {
      decodeCalls += 1;
      assert.equal(blob.type, 'image/png');
      const header = new Uint8Array(await blob.slice(0, 8).arrayBuffer());
      assert.deepEqual(Array.from(header), [137, 80, 78, 71, 13, 10, 26, 10]);
      return { width: 2, height: 2, close() {} } as unknown as ImageBitmap;
    } },
  );
  try {
    assert.equal(decodeCalls, 2);
    assert.equal(resolution.textures.length, 2);
    assert.deepEqual(resolution.textures.map((texture) => texture.imageIndex), [0, 1]);
    assert.ok(resolution.textures.every(({ image }) => image.width === 2 && image.height === 2));
  } finally {
    resolution.dispose();
  }
});

test('parses independent metallic-roughness and emissive TextureInfo transforms on TEXCOORD_0', () => {
  const { document, primitive } = source();
  const descriptors = resolveGltfMaterialDescriptors(document, 2, { textureTransformHandling: 'external' });
  const material = descriptors.materials[0]!;
  assert.deepEqual(material.textures.metallicRoughness?.textureTransform?.offset, [0.5, 0]);
  assert.deepEqual(material.textures.emissive?.textureTransform?.offset, [0, 0.5]);
  assert.equal(material.textures.metallicRoughness?.texCoord, 0);
  assert.equal(material.textures.emissive?.texCoord, 0);

  const transforms = prepareViewerPbrTextureUvTransforms(document, [primitive], { enabled: true });
  assert.equal(transforms.size, 1);
  const packed = packViewerPbrTextureUvTransforms(transforms.get(0));
  assert.equal(packed.byteLength, TERRA_VIEWER_PBR_TEXTURE_UV_UNIFORM_BYTES);
  assert.deepEqual(Array.from(packed), [
    1, 0, 0.5, 0, 0, 1, 0, 0,
    1, 0, 0, 0, 0, 1, 0.5, 0,
  ]);
});

test('requires explicit enablement and fails closed for other UV sets and texture slots', () => {
  const { document, primitive } = source();
  assert.throws(
    () => prepareViewerPbrTextureUvTransforms(document, [primitive], { enabled: false }),
    /requires the explicit viewer option/,
  );

  const texCoord1 = structuredClone(document) as Record<string, unknown>;
  const materials = texCoord1.materials as Array<Record<string, unknown>>;
  const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
  const mr = pbr.metallicRoughnessTexture as Record<string, unknown>;
  const mrExtensions = mr.extensions as Record<string, Record<string, unknown>>;
  mrExtensions[KHR_TEXTURE_TRANSFORM]!.texCoord = 1;
  assert.throws(
    () => prepareViewerPbrTextureUvTransforms(texCoord1, [primitive], { enabled: true }),
    /only TEXCOORD_0 is supported/,
  );

  const normal = structuredClone(document) as Record<string, unknown>;
  const normalMaterials = normal.materials as Array<Record<string, unknown>>;
  const normalPbr = normalMaterials[0]!.pbrMetallicRoughness as Record<string, unknown>;
  normalMaterials[0]!.normalTexture = structuredClone(normalPbr.metallicRoughnessTexture);
  assert.throws(
    () => prepareViewerPbrTextureUvTransforms(normal, [primitive], { enabled: true }),
    /normalTexture KHR_texture_transform is unsupported/,
  );
});

test('ignores unused transformed materials and packs identity defaults independently', () => {
  const { document, primitive } = source();
  assert.equal(prepareViewerPbrTextureUvTransforms(
    document,
    [primitive],
    { enabled: false, usedMeshIndices: new Set([99]) },
  ).size, 0);
  assert.deepEqual(Array.from(packViewerPbrTextureUvTransforms()), [
    1, 0, 0, 0, 0, 1, 0, 0,
    1, 0, 0, 0, 0, 1, 0, 0,
  ]);
});
