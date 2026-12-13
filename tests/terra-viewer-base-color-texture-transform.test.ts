import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB, type StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';
import { prepareViewerBaseColorTextureTransforms } from '../src/terra/viewer/materials/viewer-base-color-texture-transform.ts';

function sourceFixture(): { document: Record<string, unknown>; primitive: StaticPrimitive } {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(bytes);
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  if (imported.primitives.length !== 1) throw new Error('expected one imported primitive');
  return { document: parsed.json as Record<string, unknown>, primitive: imported.primitives[0]! };
}

test('viewer base-color transform subset supports enabled TEXCOORD_0 only', () => {
  const { document, primitive } = sourceFixture();
  const materials = structuredClone(document.materials) as Array<Record<string, unknown>>;
  const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
  const baseColorInfo = structuredClone(pbr.baseColorTexture) as Record<string, unknown>;
  const extensions = baseColorInfo.extensions as Record<string, Record<string, unknown>>;
  extensions[KHR_TEXTURE_TRANSFORM]!.texCoord = 0;
  pbr.baseColorTexture = baseColorInfo;
  const texCoord1 = primitive.attributes.TEXCOORD_1!;
  const primitiveWithSelectedUv0: StaticPrimitive = {
    ...primitive,
    attributes: {
      ...primitive.attributes,
      TEXCOORD_0: texCoord1,
    },
  };
  const documentWithTexCoord0 = { ...document, materials };
  const result = prepareViewerBaseColorTextureTransforms(
    documentWithTexCoord0,
    [primitiveWithSelectedUv0],
    { enabled: true, usedMeshIndices: new Set([0]) },
  );
  assert.equal(result.size, 1);
  assert.deepEqual(result.get(0), {
    offset: [Math.fround(0.1), Math.fround(0.05)],
    rotation: Math.fround(Math.PI / 2),
    scale: [2, -1.5],
    texCoord: 0,
  });
  assert.throws(() => prepareViewerBaseColorTextureTransforms(
    documentWithTexCoord0,
    [primitiveWithSelectedUv0],
    { enabled: false, usedMeshIndices: new Set([0]) },
  ), /requires the experimental viewer option/);
});

test('viewer fails closed for TEXCOORD_1 and unsupported normal/occlusion transforms', () => {
  const { document, primitive } = sourceFixture();
  assert.throws(() => prepareViewerBaseColorTextureTransforms(
    document,
    [primitive],
    { enabled: true, usedMeshIndices: new Set([0]) },
  ), /only TEXCOORD_0 is supported/);

  const materials = structuredClone(document.materials) as Array<Record<string, unknown>>;
  const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
  const baseColorInfo = pbr.baseColorTexture as Record<string, unknown>;
  materials[0]!.normalTexture = structuredClone(baseColorInfo);
  assert.throws(() => prepareViewerBaseColorTextureTransforms(
    { ...document, materials },
    [primitive],
    { enabled: true, usedMeshIndices: new Set([0]) },
  ), /normalTexture KHR_texture_transform is unsupported/);
});

test('base-color transform preparation permits other slots handled by independent UV rows', () => {
  const { document, primitive } = sourceFixture();
  const materials = structuredClone(document.materials) as Array<Record<string, unknown>>;
  const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
  const baseColor = structuredClone(pbr.baseColorTexture) as Record<string, unknown>;
  const baseColorExtensions = baseColor.extensions as Record<string, Record<string, unknown>>;
  baseColorExtensions[KHR_TEXTURE_TRANSFORM]!.texCoord = 0;
  pbr.baseColorTexture = baseColor;
  pbr.metallicRoughnessTexture = structuredClone(baseColor);
  materials[0]!.emissiveTexture = structuredClone(baseColor);
  const result = prepareViewerBaseColorTextureTransforms(
    { ...document, materials },
    [primitive],
    { enabled: true, usedMeshIndices: new Set([0]) },
  );
  assert.equal(result.size, 1);
});

test('unused transformed materials do not affect the selected viewer scene', () => {
  const { document, primitive } = sourceFixture();
  const result = prepareViewerBaseColorTextureTransforms(
    document,
    [primitive],
    { enabled: false, usedMeshIndices: new Set([99]) },
  );
  assert.equal(result.size, 0);
});
