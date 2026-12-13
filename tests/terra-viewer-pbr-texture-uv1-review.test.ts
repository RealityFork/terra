import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB, type StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  packViewerPbrUv1MaterialRows,
  prepareViewerPbrTextureUv1,
} from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

function fixture() {
  const bytes = createGltfTextureTransformGpuFixtureGlb();
  const document = structuredClone(parseGLB(bytes).json) as Record<string, any>;
  const material = document.materials[0];
  material.pbrMetallicRoughness.baseColorTexture = { index: 0, texCoord: 0 };
  material.pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 0 };
  material.emissiveTexture = { index: 0, texCoord: 0 };
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  return { document, primitive: imported.primitives[0]! };
}

test('interleaved UV1 streams follow indexed source order for shared mesh primitives with normals', () => {
  const { document, primitive } = fixture();
  document.materials[0].pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 1 };
  const normalStream = new Float32Array(primitive.positions.length);
  for (let index = 2; index < normalStream.length; index += 3) normalStream[index] = 1;

  const first: StaticPrimitive = { ...primitive, normals: normalStream };
  const second: StaticPrimitive = { ...primitive, primitiveIndex: primitive.primitiveIndex + 1, normals: normalStream };
  const prepared = prepareViewerPbrTextureUv1(document, [first, second], {
    enabled: true,
    isStatic: true,
  });

  assert.equal(prepared.streams.size, 2);
  for (const source of [first, second]) {
    const stream = prepared.streams.get(source)!;
    assert.equal(stream.vertexCount, source.positions.length / 3);
    assert.equal(stream.geometry.vertices.length / 16, stream.vertexCount);
    assert.deepEqual(
      stream.texcoord1,
      Float32Array.from(source.attributes.TEXCOORD_1!.values),
      'indexed geometry retains source-vertex ordering when NORMAL is present',
    );
    assert.notEqual(stream.texcoord1.buffer, source.attributes.TEXCOORD_1!.values.buffer);
  }
  assert.notEqual(
    prepared.streams.get(first)!.texcoord1.buffer,
    prepared.streams.get(second)!.texcoord1.buffer,
    'distinct primitive identities receive owned streams even when the mesh data is shared',
  );
});

test('prepared-byte cap includes expanded geometry, generated index payload, and UV1 before accepting output', () => {
  const { document, primitive } = fixture();
  document.materials[0].pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 1 };
  const expectedBytes = primitive.indices.length * (64 + 4 + 8);

  assert.throws(
    () => prepareViewerPbrTextureUv1(document, [primitive], {
      enabled: true,
      isStatic: true,
      maxPreparedBytes: expectedBytes - 1,
    }),
    /prepared geometry, index, and TEXCOORD_1 output exceeds/,
  );
  const accepted = prepareViewerPbrTextureUv1(document, [primitive], {
    enabled: true,
    isStatic: true,
    maxPreparedBytes: expectedBytes,
  });
  const stream = accepted.streams.get(primitive)!;
  assert.equal(
    stream.geometry.vertices.byteLength + stream.geometry.indices.byteLength + stream.byteLength,
    expectedBytes,
  );
});

test('UV0-only material selectors leave reserved material-row w fields at zero and allocate no UV1 stream', () => {
  const { document, primitive } = fixture();
  document.materials[0].pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 0 };
  document.materials[0].emissiveTexture = { index: 0, texCoord: 0 };

  const prepared = prepareViewerPbrTextureUv1(document, [primitive], {
    enabled: true,
    isStatic: true,
  });
  assert.equal(prepared.streams.size, 0);
  const rows = packViewerPbrUv1MaterialRows(prepared.materials.get(0)!);
  assert.equal(rows.length, 16, 'only the existing four MR/emissive vec4 rows are returned');
  assert.equal(rows[3], 0);
  assert.equal(rows[7], 0);
  assert.equal(rows[11], 0);
  assert.equal(rows[15], 0);

  const materialUniform = new Float32Array(40).fill(37);
  materialUniform.set(rows, 24);
  assert.ok(materialUniform.slice(0, 24).every(value => value === 37),
    'packing UV selectors must not overwrite factor, alpha, or baseColor UV fields');
  assert.equal(materialUniform[24 + 3], 0);
  assert.equal(materialUniform[24 + 11], 0);
});
