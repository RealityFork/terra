import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { prepareViewerBaseColorTextureTransforms } from '../src/terra/viewer/materials/viewer-base-color-texture-transform.ts';
import { prepareViewerPbrTextureUvTransforms } from '../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

type MaterialSlot = 'baseColor' | 'metallicRoughness' | 'emissive';
type Fixture = { document: Record<string, any>; primitive: ReturnType<typeof parseStaticGLB>['primitives'][number] };

function fixture(): Fixture {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(bytes);
  const document = structuredClone(parsed.json) as Record<string, any>;
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  assert.equal(imported.primitives.length, 1);
  const primitive = imported.primitives[0]!;
  const uv0 = primitive.attributes.TEXCOORD_0?.values;
  const uv1 = primitive.attributes.TEXCOORD_1?.values;
  assert.ok(uv0 && uv1, 'source GLB must actually contain TEXCOORD_0 and TEXCOORD_1');
  assert.notDeepEqual(uv0, uv1, 'source GLB must distinguish the two UV sets');

  const material = document.materials[0] as Record<string, any>;
  const pbr = material.pbrMetallicRoughness as Record<string, any>;
  pbr.baseColorTexture = { index: 0, texCoord: 0 };
  pbr.metallicRoughnessTexture = { index: 0, texCoord: 0 };
  material.emissiveTexture = { index: 0, texCoord: 0 };
  return { document, primitive };
}

function setSlot(document: Record<string, any>, slot: MaterialSlot, info: Record<string, unknown>): void {
  const material = document.materials[0] as Record<string, any>;
  if (slot === 'baseColor') material.pbrMetallicRoughness.baseColorTexture = info;
  else if (slot === 'metallicRoughness') material.pbrMetallicRoughness.metallicRoughnessTexture = info;
  else material.emissiveTexture = info;
}

test('real GLB UV1 material references are decoded, identified, and rejected by the UV0-only viewer path', () => {
  for (const slot of ['baseColor', 'metallicRoughness', 'emissive'] as const) {
    const { document, primitive } = fixture();
    setSlot(document, slot, { index: 0, texCoord: 1 });
    const descriptors = resolveGltfMaterialDescriptors(
      document,
      (document.textures as unknown[]).length,
      { textureTransformHandling: 'external' },
    );
    const key = slot === 'baseColor' ? 'baseColor' : slot;
    assert.equal(descriptors.materials[0]!.textures[key]?.texCoord, 1,
      slot + ' descriptor must preserve core TEXCOORD_1');

    if (slot === 'baseColor') {
      assert.throws(
        () => prepareViewerBaseColorTextureTransforms(document, [primitive], { enabled: true }),
        /TEXCOORD_0/,
      );
    } else {
      assert.throws(
        () => prepareViewerPbrTextureUvTransforms(document, [primitive], { enabled: true }),
        /TEXCOORD_0/,
      );
    }
  }
});

test('real GLB TextureInfo core UV1 overridden to UV0 by KHR transform stays on UV0', () => {
  const { document, primitive } = fixture();
  const transformInfo = (offset: number[]): Record<string, unknown> => ({
    index: 0,
    texCoord: 1,
    extensions: {
      [KHR_TEXTURE_TRANSFORM]: {
        texCoord: 0,
        offset,
        rotation: 0,
        scale: [1, 1],
      },
    },
  });
  setSlot(document, 'baseColor', transformInfo([0.25, 0]));
  setSlot(document, 'metallicRoughness', transformInfo([0.5, 0]));
  setSlot(document, 'emissive', transformInfo([0, 0.5]));

  const descriptors = resolveGltfMaterialDescriptors(
    document,
    (document.textures as unknown[]).length,
    { textureTransformHandling: 'external' },
  );
  assert.deepEqual(
    [
      descriptors.materials[0]!.textures.baseColor?.texCoord,
      descriptors.materials[0]!.textures.metallicRoughness?.texCoord,
      descriptors.materials[0]!.textures.emissive?.texCoord,
    ],
    [0, 0, 0],
  );
  assert.equal(
    prepareViewerBaseColorTextureTransforms(document, [primitive], { enabled: true }).get(0)?.texCoord,
    0,
  );
  const pbr = prepareViewerPbrTextureUvTransforms(document, [primitive], { enabled: true }).get(0);
  assert.equal(pbr?.metallicRoughness?.texCoord, 0);
  assert.equal(pbr?.emissive?.texCoord, 0);
});
