import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { simplifyAttributeAwareMesh } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { assessViewerAttributeAwareLodEligibility } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { assessAttributeAwareMultiUvLodBindings, repackAttributeAwareMultiUvLodSet } from '../src/terra/geometry/attribute-aware-multi-uv-lod.ts';
import { transformGltfUv, prepareGltfTextureTransformGpuInputs } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { createViewerAttributeAwareMultiUvTangentLodGlb } from './support/terra/fixtures/viewer-attribute-aware-multi-uv-tangent-lod-fixture.ts';

function assertFrameAttributes(attributes: Readonly<Record<string, Float32Array | undefined>>, vertexCount: number): void {
  const normals = attributes.NORMAL!;
  const tangents = attributes.TANGENT!;
  assert.equal(normals.length, vertexCount * 3);
  assert.equal(tangents.length, vertexCount * 4);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const n = vertex * 3, t = vertex * 4;
    const nl = Math.hypot(normals[n]!, normals[n + 1]!, normals[n + 2]!);
    const tl = Math.hypot(tangents[t]!, tangents[t + 1]!, tangents[t + 2]!);
    const dot = normals[n]! * tangents[t]! +
      normals[n + 1]! * tangents[t + 1]! +
      normals[n + 2]! * tangents[t + 2]!;
    assert.ok(Math.abs(nl - 1) < 1e-5, 'NORMAL remains normalized');
    assert.ok(Math.abs(tl - 1) < 1e-5, 'TANGENT.xyz remains normalized');
    assert.ok(Math.abs(dot) < 1e-5, 'TANGENT remains orthogonal to NORMAL');
    assert.ok(tangents[t + 3] === 1 || tangents[t + 3] === -1, 'TANGENT.w remains exactly ±1');
  }
}

function findSharedPositionUvSeam(
  positions: Float32Array,
  uv0: Float32Array,
  uv1: Float32Array,
): readonly [number, number] {
  const vertexCount = positions.length / 3;
  for (let a = 0; a < vertexCount; a += 1) {
    for (let b = a + 1; b < vertexCount; b += 1) {
      const p = a * 3, q = b * 3, u0 = a * 2, v0 = b * 2;
      if (positions[p] === positions[q] && positions[p + 1] === positions[q + 1] &&
          positions[p + 2] === positions[q + 2] &&
          (uv0[u0] !== uv0[v0] || uv0[u0 + 1] !== uv0[v0 + 1]) &&
          (uv1[u0] !== uv1[v0] || uv1[u0 + 1] !== uv1[v0 + 1])) {
        return [a, b];
      }
    }
  }
  assert.fail('fixture must contain duplicated-position vertices with discontinuities in both UV sets');
}

function importFixture() {
  const bytes = createViewerAttributeAwareMultiUvTangentLodGlb();
  const parsed = parseGLB(bytes);
  const scene = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const primitive = scene.primitives[0]!;
  const materials = resolveGltfMaterialDescriptors(parsed.json, 1, {
    textureTransformHandling: 'external',
  });
  return { bytes, parsed, primitive, material: materials.materials[0]! };
}

test('imports a real GLB with UV0 normal map and transformed UV1 metallic-roughness binding', () => {
  const { parsed, primitive, material } = importFixture();
  assert.ok(parsed.bin);
  assert.equal(primitive.attributes.TEXCOORD_0?.count, primitive.positions.length / 3);
  assert.equal(primitive.attributes.TEXCOORD_1?.count, primitive.positions.length / 3);
  assert.ok(primitive.attributes.TANGENT);
  assert.equal(material.parameters.alphaMode, 'OPAQUE');
  assert.equal(material.textures.normal?.texCoord, 0);
  assert.equal(material.textures.metallicRoughness?.texCoord, 1);

  const transform = material.textures.metallicRoughness?.textureTransform;
  assert.ok(transform);
  assert.deepEqual(transform.offset, [0.125, 0.25]);
  assert.equal(transform.rotation, 0.2);
  assert.deepEqual(transform.scale, [0.75, 0.5]);
  assert.equal(prepareGltfTextureTransformGpuInputs(transform).texCoord, 1);
  const transformed = transformGltfUv([0.4, 0.6], transform);
  assert.ok(Math.abs(transformed[0] - (0.125 + Math.cos(0.2) * 0.3 - Math.sin(0.2) * 0.3)) < 1e-12);
  assert.ok(Math.abs(transformed[1] - (0.25 + Math.sin(0.2) * 0.3 + Math.cos(0.2) * 0.3)) < 1e-12);

  const result = assessAttributeAwareMultiUvLodBindings(primitive, material);
  assert.equal(result.eligible, true, result.reasons.join(', '));
  assert.match(result.warnings.join(' '), /texture appearance error is not bounded/);
});

test('UV1-only seams stay split and every packed LOD uses zero UV0 and its own UV1 stream', () => {
  const { primitive } = importFixture();
  const full = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const seam = findSharedPositionUvSeam(full.positions, full.attributes.TEXCOORD_0!, full.attributes.TEXCOORD_1!);
  const normals = new Float32Array(full.positions.length);
  for (let i = 2; i < normals.length; i += 3) normals[i] = 1;
  const input = { positions: full.positions, indices: full.indices, attributes: { NORMAL: normals, TEXCOORD_1: full.attributes.TEXCOORD_1! } };
  const reduced = simplifyAttributeAwareMesh(input, { targetTriangleCount: 70 });
  assert.ok(reduced.outputTriangleCount < reduced.inputTriangleCount);
  const a = reduced.sourceVertexToOutputVertex[seam[0]]!, b = reduced.sourceVertexToOutputVertex[seam[1]]!;
  assert.notEqual(a, 0xffff_ffff); assert.notEqual(b, 0xffff_ffff); assert.notEqual(a, b);
  assert.ok(reduced.attributes.TEXCOORD_1![a * 2] !== reduced.attributes.TEXCOORD_1![b * 2] ||
    reduced.attributes.TEXCOORD_1![a * 2 + 1] !== reduced.attributes.TEXCOORD_1![b * 2 + 1]);
  const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: [70, 42] });
  assert.ok(prepared.levels.length > 1);
  const packed = repackAttributeAwareMultiUvLodSet(prepared);
  for (let level = 0; level < packed.length; level++) {
    assert.equal(prepared.levels[level]!.attributes.TEXCOORD_0, undefined);
    assert.deepEqual(packed[level]!.texcoord1Stream, prepared.levels[level]!.attributes.TEXCOORD_1);
    const vertices = packed[level]!.geometry.vertices;
    for (let i = 0; i < vertices.length; i += 16) {
      assert.equal(vertices[i + 6], 0); assert.equal(vertices[i + 7], 0);
    }
  }
  assert.notEqual(packed[0]!.texcoord1Stream, packed[1]!.texcoord1Stream);
});

test('one collapse mapping preserves both UV seams and orthogonal signed tangent frames', () => {
  const { primitive, material } = importFixture();
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  assert.ok(input.attributes.TEXCOORD_0);
  assert.ok(input.attributes.TEXCOORD_1);
  assert.ok(input.attributes.TANGENT);

  const seam = findSharedPositionUvSeam(
    input.positions,
    input.attributes.TEXCOORD_0!,
    input.attributes.TEXCOORD_1!,
  );
  const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: [70, 42] });
  assert.equal(prepared.status, 'prepared');
  assert.ok(prepared.levels.length >= 2);
  assert.ok(prepared.levels[1]!.triangleCount < prepared.levels[0]!.triangleCount);

  const reduced = simplifyAttributeAwareMesh(input, { targetTriangleCount: 70 });
  assert.ok(reduced.outputTriangleCount < reduced.inputTriangleCount);
  const mappedA = reduced.sourceVertexToOutputVertex[seam[0]]!;
  const mappedB = reduced.sourceVertexToOutputVertex[seam[1]]!;
  assert.notEqual(mappedA, 0xffff_ffff);
  assert.notEqual(mappedB, 0xffff_ffff);
  assert.notEqual(mappedA, mappedB, 'a coincident position UV seam stays split');
  const uvA = mappedA * 2, uvB = mappedB * 2;
  assert.ok(reduced.attributes.TEXCOORD_0![uvA] !== reduced.attributes.TEXCOORD_0![uvB] ||
    reduced.attributes.TEXCOORD_0![uvA + 1] !== reduced.attributes.TEXCOORD_0![uvB + 1]);
  assert.ok(reduced.attributes.TEXCOORD_1![uvA] !== reduced.attributes.TEXCOORD_1![uvB] ||
    reduced.attributes.TEXCOORD_1![uvA + 1] !== reduced.attributes.TEXCOORD_1![uvB + 1]);
  assert.notEqual(
    reduced.attributes.TANGENT![mappedA * 4 + 3],
    reduced.attributes.TANGENT![mappedB * 4 + 3],
    'opposite tangent handedness is not merged',
  );
  assertFrameAttributes(reduced.attributes, reduced.positions.length / 3);

  for (const level of prepared.levels) {
    assert.ok(level.attributes.TEXCOORD_0);
    assert.ok(level.attributes.TEXCOORD_1);
    assert.ok(level.attributes.TANGENT);
    assertFrameAttributes(level.attributes, level.positions.length / 3);
  }

  // UV1 is intentionally rejected by the current viewer ABI; this standalone
  // preparation gate does not imply the viewer has a matching UV1 vertex stream.
  const viewerResult = assessViewerAttributeAwareLodEligibility({
    primitive,
    material,
    isStatic: true,
    hasAnimation: false,
    hasSkin: false,
    morphTargetCount: 0,
    sourceAttributesAreStable: true,
    requestedTargets: [70, 42],
    instanceCount: 2,
  });
  assert.equal(viewerResult.eligible, false);
  assert.ok(viewerResult.reasons.includes('unsupported-attribute'));
});

test('fails closed for missing UV streams, UV2, and a normal map bound away from explicit tangent UV0', () => {
  const { primitive, material } = importFixture();
  const withoutUv1 = {
    ...primitive,
    attributes: { ...primitive.attributes, TEXCOORD_1: undefined },
  };
  assert.ok(assessAttributeAwareMultiUvLodBindings(withoutUv1, material).reasons.includes('missing-texcoord1'));

  const uv2Material = {
    ...material,
    textures: {
      ...material.textures,
      metallicRoughness: material.textures.metallicRoughness
        ? { ...material.textures.metallicRoughness, texCoord: 2 }
        : null,
    },
  };
  assert.ok(assessAttributeAwareMultiUvLodBindings(primitive, uv2Material).reasons.includes('unsupported-texcoord-set'));

  const uv1NormalMap = {
    ...material,
    textures: {
      ...material.textures,
      normal: material.textures.normal ? { ...material.textures.normal, texCoord: 1 } : null,
    },
  };
  assert.ok(assessAttributeAwareMultiUvLodBindings(primitive, uv1NormalMap).reasons.includes('normal-map-requires-tangent-uv0'));

  const missingUv0 = {
    ...primitive,
    attributes: { ...primitive.attributes, TEXCOORD_0: undefined },
  };
  assert.ok(assessAttributeAwareMultiUvLodBindings(missingUv0, material).reasons.includes('missing-texcoord0'));
});

test('unsupported texture transforms and non-f32 transform values fail closed', () => {
  const { parsed, primitive, material } = importFixture();
  const document = parsed.json as Record<string, any>;
  const textureInfo = document.materials[0].pbrMetallicRoughness.metallicRoughnessTexture;
  textureInfo.extensions.UNSUPPORTED_texture_transform = {};
  assert.throws(
    () => resolveGltfMaterialDescriptors(document, 1, { textureTransformHandling: 'external' }),
    /Unsupported textureInfo extension/,
  );

  const original = material.textures.metallicRoughness!;
  const oversizedTransform = {
    ...material,
    textures: {
      ...material.textures,
      metallicRoughness: {
        ...original,
        textureTransform: { ...original.textureTransform!, offset: [1e100, 0] as const },
      },
    },
  };
  const result = assessAttributeAwareMultiUvLodBindings(primitive, oversizedTransform);
  assert.equal(result.eligible, false);
  assert.ok(result.reasons.includes('texture-transform-not-f32-representable'));
});

test('normal-map tangent contract is consistent at low level and rejects nonunit NORMAL data', () => {
  const { primitive } = importFixture();
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const almostUnitTangent = input.attributes.TANGENT!.slice();
  almostUnitTangent[0] = 0.999;
  almostUnitTangent[2] = input.attributes.TANGENT![2]! * Math.sqrt(1 - 0.999 * 0.999);
  assert.throws(() => simplifyAttributeAwareMesh({
    ...input,
    attributes: { ...input.attributes, TANGENT: almostUnitTangent },
  }, { targetTriangleCount: input.indices.length / 3 - 1 }), /TANGENT must be unit length/);

  const almostSignedTangent = input.attributes.TANGENT!.slice();
  almostSignedTangent[3] = 0.9999;
  assert.throws(() => simplifyAttributeAwareMesh({
    ...input,
    attributes: { ...input.attributes, TANGENT: almostSignedTangent },
  }, { targetTriangleCount: input.indices.length / 3 - 1 }), /TANGENT must be unit length/);

  const nonUnitTangent = input.attributes.TANGENT!.slice();
  nonUnitTangent[0] *= 1.01;
  nonUnitTangent[1] *= 1.01;
  nonUnitTangent[2] *= 1.01;
  assert.throws(() => simplifyAttributeAwareMesh({
    ...input,
    attributes: { ...input.attributes, TANGENT: nonUnitTangent },
  }, { targetTriangleCount: input.indices.length / 3 - 1 }), /TANGENT must be unit length/);

  const badNormal = input.attributes.NORMAL!.slice();
  badNormal[0] *= 0.5;
  assert.throws(() => simplifyAttributeAwareMesh({
    ...input,
    attributes: { ...input.attributes, NORMAL: badNormal },
  }, { targetTriangleCount: input.indices.length / 3 - 1 }), /NORMAL vectors must be unit length/);
});
