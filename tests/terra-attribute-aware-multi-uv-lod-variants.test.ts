import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import {
  assessAttributeAwareMultiUvLodBindings,
  repackAttributeAwareMultiUvLodSet,
} from '../src/terra/geometry/attribute-aware-multi-uv-lod.ts';
import {
  prepareViewerPbrTextureUv1,
  TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
  withTerraViewerPbrTextureUv1,
} from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { createViewerAttributeAwareMultiUvTangentLodGlb } from './support/terra/fixtures/viewer-attribute-aware-multi-uv-tangent-lod-fixture.ts';

test('each prepared multi-UV LOD is paired with its own UV1 stream and explicit UV1 shader layout', () => {
  const bytes = createViewerAttributeAwareMultiUvTangentLodGlb();
  const document = parseGLB(bytes).json as Record<string, any>;
  const loaded = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const source = loaded.primitives[0]!;
  const material = resolveGltfMaterialDescriptors(document, 1, {
    textureTransformHandling: 'external',
  }).materials[0]!;
  assert.equal(assessAttributeAwareMultiUvLodBindings(source, material).eligible, true);

  const input = adaptStaticPrimitiveForAttributeAwareLod(source);
  const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: [70, 42] });
  assert.equal(prepared.status, 'prepared');
  const packedLevels = repackAttributeAwareMultiUvLodSet(prepared);
  assert.equal(packedLevels.length, prepared.levels.length);
  assert.ok(packedLevels.length >= 2);
  assert.ok(packedLevels[1]!.geometry.triangleCount < packedLevels[0]!.geometry.triangleCount);
  assert.equal(TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT.arrayStride, 8);
  assert.equal(TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT.attributes?.[0]?.shaderLocation, 5);
  assert.match(withTerraViewerPbrTextureUv1(terraViewerShader), /@location\(5\) uv1: vec2<f32>/);

  for (let index = 0; index < packedLevels.length; index += 1) {
    const level = prepared.levels[index]!;
    const packed = packedLevels[index]!;
    assert.equal(packed.levelIndex, index);
    assert.equal(packed.geometry.triangleCount, level.triangleCount);
    assert.deepEqual(packed.geometry.indices, level.indices);
    assert.equal(packed.geometry.vertexCount, level.positions.length / 3);
    assert.equal(packed.texcoord1Stream.length, packed.geometry.vertexCount * 2);
    assert.notStrictEqual(packed.texcoord1Stream, level.attributes.TEXCOORD_1,
      'each output owns a separate UV1 upload snapshot');
    assert.deepEqual(packed.texcoord1Stream, level.attributes.TEXCOORD_1);
    assert.ok(packed.geometry.vertices.every(Number.isFinite));
    assert.ok(packed.texcoord1Stream.every(Number.isFinite));
    assert.equal(packed.geometry.vertices.length, packed.geometry.vertexCount * 16);
    for (let vertex = 0; vertex < packed.geometry.vertexCount; vertex += 1) {
      const row = vertex * 16;
      const no = row + 3, to = row + 8;
      const dot = packed.geometry.vertices[no]! * packed.geometry.vertices[to]! +
        packed.geometry.vertices[no + 1]! * packed.geometry.vertices[to + 1]! +
        packed.geometry.vertices[no + 2]! * packed.geometry.vertices[to + 2]!;
      assert.ok(Math.abs(dot) < 1e-5);
      assert.ok(packed.geometry.vertices[to + 3] === 1 || packed.geometry.vertices[to + 3] === -1);
    }
  }

  const uvBindings = prepareViewerPbrTextureUv1(document, loaded.primitives, {
    enabled: true,
    isStatic: true,
    usedMeshIndices: new Set([source.meshIndex]),
  });
  const binding = uvBindings.materials.get(0)!;
  assert.equal(binding.metallicRoughness?.texCoord, 1);
  assert.equal(binding.metallicRoughness?.transform.texCoord, 1);
  assert.equal(uvBindings.streams.has(source), true);
  assert.deepEqual([...uvBindings.streams.get(source)!.texcoord1], [...source.attributes.TEXCOORD_1!.values]);
  assert.strictEqual(packedLevels[0]!.texcoord1VertexBufferLayout, TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT);

  assert.throws(
    () => repackAttributeAwareMultiUvLodSet(prepared, { maxBytes: 1 }),
    /exceeds the 1-byte limit/,
    'aggregate output cap rejects before allocating packed level arrays',
  );
});
