import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import {
  packViewerPbrUv1MaterialRows,
  prepareViewerPbrTextureUv1,
  TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
  ViewerPbrUv1Error,
  withTerraViewerPbrTextureUv1,
} from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS } from './terra-viewer-pbr-texture-uv-variants.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';

function importedFixture() {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(bytes);
  const document = structuredClone(parsed.json) as Record<string, any>;
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  assert.equal(imported.primitives.length, 1);
  const primitive = imported.primitives[0]!;
  assert.ok(primitive.attributes.TEXCOORD_0);
  assert.ok(primitive.attributes.TEXCOORD_1);
  assert.notDeepEqual(
    primitive.attributes.TEXCOORD_0!.values,
    primitive.attributes.TEXCOORD_1!.values,
    'GLB fixture must have distinct UV0 and UV1',
  );
  const material = document.materials[0] as Record<string, any>;
  material.pbrMetallicRoughness.baseColorTexture = { index: 0, texCoord: 0 };
  material.pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 0 };
  material.emissiveTexture = { index: 0, texCoord: 0 };
  return { document, primitive };
}

function addTransform(info: Record<string, unknown>, texCoord: 0 | 1, offset: [number, number]) {
  return {
    ...info,
    texCoord: texCoord === 1 ? 0 : 1,
    extensions: {
      [KHR_TEXTURE_TRANSFORM]: {
        texCoord,
        offset,
        rotation: Math.PI / 3,
        scale: [2, -0.5],
      },
    },
  };
}

test('actual GLB imports distinct UV sets and prepares independent MR/emissive UV1 selectors and transforms', () => {
  const { document, primitive } = importedFixture();
  const material = document.materials[0] as Record<string, any>;
  material.pbrMetallicRoughness.metallicRoughnessTexture = {
    index: 0,
    texCoord: 1,
  };
  material.emissiveTexture = addTransform({ index: 0 }, 1, [0.25, -0.125]);
  document.extensionsUsed = [KHR_TEXTURE_TRANSFORM];

  const prepared = prepareViewerPbrTextureUv1(document, [primitive], {
    enabled: true,
    isStatic: true,
  });
  assert.deepEqual([...prepared.materials.keys()], [0]);
  const binding = prepared.materials.get(0)!;
  assert.equal(binding.metallicRoughness?.texCoord, 1, 'core MR TextureInfo selects UV1');
  assert.equal(binding.emissive?.texCoord, 1, 'emissive KHR override selects UV1 independently');
  assert.deepEqual(binding.metallicRoughness?.transform, {
    offset: [0, 0],
    rotation: 0,
    scale: [1, 1],
    texCoord: 1,
  });
  assert.deepEqual(binding.emissive?.transform.offset, [0.25, -0.125]);
  assert.equal(binding.emissive?.transform.rotation, Math.fround(Math.PI / 3));
  assert.deepEqual(binding.emissive?.transform.scale, [2, -0.5]);

  const stream = prepared.streams.get(primitive)!;
  assert.equal(stream.vertexCount, primitive.indices.length, 'UV1 follows geometry triangle expansion');
  for (let outputVertex = 0; outputVertex < stream.vertexCount; outputVertex += 1) {
    const sourceVertex = primitive.indices[outputVertex]!;
    assert.equal(
      stream.texcoord1[outputVertex * 2],
      Math.fround(primitive.attributes.TEXCOORD_1!.values[sourceVertex * 2]!),
    );
    assert.equal(
      stream.texcoord1[outputVertex * 2 + 1],
      Math.fround(primitive.attributes.TEXCOORD_1!.values[sourceVertex * 2 + 1]!),
    );
  }

  const rows = packViewerPbrUv1MaterialRows(binding);
  assert.equal(rows.length, 16);
  assert.equal(rows[3], 1, 'MR row0.w selects UV1');
  assert.equal(rows[11], 1, 'emissive row0.w independently selects UV1');
  assert.equal(rows[2], 0);
  assert.equal(rows[10], 0.25);
  assert.equal(rows[14], -0.125);
});

test('MR and emissive can independently select UV0 and UV1, including core UV1 without an extension', () => {
  const { document, primitive } = importedFixture();
  const material = document.materials[0] as Record<string, any>;
  material.pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 1 };
  material.emissiveTexture = addTransform({ index: 0 }, 0, [0.125, 0.25]);
  document.extensionsUsed = [KHR_TEXTURE_TRANSFORM];

  const result = prepareViewerPbrTextureUv1(document, [primitive], { enabled: true, isStatic: true });
  const binding = result.materials.get(0)!;
  assert.equal(binding.metallicRoughness?.texCoord, 1);
  assert.equal(binding.emissive?.texCoord, 0);
  const packed = packViewerPbrUv1MaterialRows(binding);
  assert.equal(packed[3], 1);
  assert.equal(packed[11], 0);
  assert.equal(result.streams.has(primitive), true, 'one UV1 slot causes one separate stream');
});

test('TEXCOORD_1 subset is opt-in, static OPAQUE only, and fails closed for missing or unsupported UVs', () => {
  const { document, primitive } = importedFixture();
  const material = document.materials[0] as Record<string, any>;
  material.pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 1 };

  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [primitive], { enabled: false, isStatic: true }),
    ViewerPbrUv1Error,
  );
  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [primitive], { enabled: true, isStatic: false }),
    /static scenes only/,
  );
  material.alphaMode = 'MASK';
  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [primitive], { enabled: true, isStatic: true }),
    /must be OPAQUE/,
  );
  material.alphaMode = 'OPAQUE';

  const noUv1 = {
    ...primitive,
    attributes: Object.fromEntries(Object.entries(primitive.attributes).filter(([name]) => name !== 'TEXCOORD_1')),
  };
  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [noUv1], { enabled: true, isStatic: true }),
    /requires TEXCOORD_1/,
  );

  material.normalTexture = { index: 0, texCoord: 1 };
  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [primitive], { enabled: true, isStatic: true }),
    /normalTexture selects TEXCOORD_1/,
  );
  delete material.normalTexture;
  material.occlusionTexture = {
    index: 0,
    extensions: { [KHR_TEXTURE_TRANSFORM]: { texCoord: 1 } },
  };
  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [primitive], { enabled: true, isStatic: true }),
    /occlusionTexture KHR_texture_transform is unsupported/,
  );
});

test('prepared UV1 geometry, indices, and sidecar are preflighted under one aggregate output cap', () => {
  const { document, primitive } = importedFixture();
  const material = document.materials[0] as Record<string, any>;
  material.pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 1 };
  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [primitive], {
      enabled: true,
      isStatic: true,
      maxPreparedBytes: 128,
    }),
    /prepared geometry, index, and TEXCOORD_1 output exceeds the 128-byte limit/,
  );
});

test('viewer UV1 sample GLB keeps MR on UV1 and emissive on its independent transformed UV0', () => {
  const bytes = buildViewerPbrTextureUvFixtureGlb({ metallicRoughnessTexCoord: 1 });
  const container = parseGLB(bytes);
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  assert.equal(imported.primitives.length, 1);
  const primitive = imported.primitives[0]!;
  assert.notDeepEqual(
    primitive.attributes.TEXCOORD_0!.values,
    primitive.attributes.TEXCOORD_1!.values,
  );
  const material = (container.json.materials as Array<Record<string, any>>)[0]!;
  assert.equal(material.pbrMetallicRoughness.metallicRoughnessTexture.texCoord, 1);
  assert.equal(material.emissiveTexture.texCoord, undefined);
  assert.equal(container.json.nodes instanceof Array, true);
  assert.equal((container.json.nodes as unknown[]).length, 1);

  const prepared = prepareViewerPbrTextureUv1(container.json, [primitive], {
    enabled: true,
    isStatic: true,
    usedMeshIndices: new Set([0]),
  });
  const bindings = prepared.materials.get(0)!;
  assert.equal(bindings.metallicRoughness?.texCoord, 1);
  assert.equal(bindings.emissive?.texCoord, 0);
  assert.deepEqual(bindings.emissive?.transform.offset, [0, 0.5]);
  assert.equal(prepared.streams.has(primitive), true);
});

test('production shader composition carries UV1 in a separate vertex input and selects each slot independently', () => {
  assert.equal(TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT.arrayStride, 8);
  assert.equal(TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT.attributes?.[0]?.shaderLocation, 5);
  assert.equal(TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT.attributes?.[0]?.format, 'float32x2');
  for (const [name, source] of TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS) {
    const composed = withTerraViewerPbrTextureUv1(source);
    assert.match(composed, /@location\(5\) uv1: vec2<f32>/, name);
    assert.match(composed, /@location\(6\) uv1: vec2<f32>/, name);
    assert.match(composed, /output\.uv1 = input\.uv1;/, name);
    assert.match(composed, /select\(input\.uv, input\.uv1, material\.metallicRoughnessUvRow0\.w > 0\.5\)/, name);
    assert.match(composed, /select\(input\.uv, input\.uv1, material\.emissiveUvRow0\.w > 0\.5\)/, name);
    assert.equal((composed.match(/:\s*vec4<f32>/g) ?? []).length >= 10, true, name);
    const groupIds = Array.from(composed.matchAll(/@group\((\d+)\)/g), (match) => Number(match[1]));
    assert.ok(groupIds.every((group) => group <= 3), name + ' must not add a bind group');
  }
});
