import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  assertTerraViewerMaterialUniformAbi,
  assertTerraViewerMaterialUniformPayload,
  inspectTerraViewerMaterialUniformAbi,
} from '../src/terra/viewer/materials/viewer-material-uniform-abi.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import {
  packTerraViewerNormalOcclusionMaterialPayload,
} from '../src/terra/viewer/materials/viewer-material-uniform-owner.ts';
import {
  packViewerNormalOcclusionUvRows,
  prepareViewerNormalOcclusionTextureUv,
  prepareViewerNormalOcclusionUv1Streams,
  withTerraViewerNormalOcclusionTextureUv,
} from '../src/terra/viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { prepareViewerPbrTextureUv1, withTerraViewerPbrTextureUv1 } from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { buildViewerNormalOcclusionTextureUvFixtureGlb } from './support/terra/fixtures/viewer-normal-occlusion-texture-uv-fixture.ts';

function importedFixture(normalUv1: boolean, occlusionUv1: boolean, metallicRoughnessUv1 = false) {
  const bytes = buildViewerNormalOcclusionTextureUvFixtureGlb({ normalUv1, occlusionUv1, metallicRoughnessUv1 });
  const document = parseGLB(bytes).json as Record<string, any>;
  const scene = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
    unlitHandling: 'external',
  });
  return { document, scene };
}

test('actual GLB UV1 normal/occlusion preparation composes into the exact 224-byte owner contract', () => {
  const cases = [
    { normalUv1: true, occlusionUv1: false },
    { normalUv1: false, occlusionUv1: true },
    { normalUv1: true, occlusionUv1: true },
  ] as const;
  const shader224 = withTerraViewerNormalOcclusionTextureUv(
    withTerraViewerPbrTextureUv1(terraViewerShader),
    { allowTexCoord1: true },
  );
  const abi = assertTerraViewerMaterialUniformAbi(shader224, 224);
  assert.equal(abi.byteLength, 224);
  assert.equal(abi.vec4FieldCount, 14);
  assert.equal(inspectTerraViewerMaterialUniformAbi(terraViewerShader).byteLength, 160);

  for (const selection of cases) {
    const { document, scene } = importedFixture(selection.normalUv1, selection.occlusionUv1);
    const prepared = prepareViewerNormalOcclusionTextureUv(document, scene.primitives, {
      enabled: true,
      isStatic: true,
      renderPath: 'direct',
      allowTexCoord1: true,
    });
    const normalOcclusion = prepared.get(0);
    assert.ok(normalOcclusion);
    assert.equal(normalOcclusion.normal?.texCoord, selection.normalUv1 ? 1 : 0);
    assert.equal(normalOcclusion.occlusion?.texCoord, selection.occlusionUv1 ? 1 : 0);

    const sidecar = prepareViewerNormalOcclusionUv1Streams(scene.primitives, prepared);
    assert.equal(sidecar.streams.has(scene.primitives[0]!), selection.normalUv1 || selection.occlusionUv1);
    if (selection.normalUv1 || selection.occlusionUv1) {
      assert.notDeepEqual(
        sidecar.streams.get(scene.primitives[0]!)!.texcoord1,
        scene.primitives[0]!.attributes.TEXCOORD_0!.values,
        'standalone UV1 sidecar preserves a coordinate set distinct from UV0',
      );
    }

    const rows = packViewerNormalOcclusionUvRows(normalOcclusion);
    assert.equal(rows[3], selection.normalUv1 ? 1 : 0, 'normal selector is encoded in normal row0.w');
    assert.equal(rows[11], selection.occlusionUv1 ? 1 : 0, 'occlusion selector is encoded in occlusion row0.w');
    const base160 = Float32Array.from({ length: 40 }, (_, i) => i + 0.125);
    const payload = packTerraViewerNormalOcclusionMaterialPayload(base160, rows);
    assert.equal(payload.byteLength, 224);
    assert.equal(assertTerraViewerMaterialUniformPayload(shader224, payload).id, abi.id);
    assert.throws(
      () => assertTerraViewerMaterialUniformPayload(terraViewerShader, payload),
      /payload has 224 bytes; shader ABI requires 160/,
      'a 224-byte payload cannot be paired with the legacy 160-byte shader',
    );
    assert.deepEqual(payload.slice(0, 40), base160);
    assert.deepEqual(payload.slice(40), rows);
  }
});

test('combined PBR and normal/occlusion UV1 reuses the same per-primitive sidecar only under explicit opt-in', () => {
  const { document, scene } = importedFixture(true, true, true);
  const primitive = scene.primitives[0]!;
  assert.throws(
    () => prepareViewerPbrTextureUv1(document, scene.primitives, {
      enabled: true,
      isStatic: true,
      allowNormalOcclusionTransforms: true,
    }),
    /normalTexture selects TEXCOORD_1/,
  );
  const pbr = prepareViewerPbrTextureUv1(document, scene.primitives, {
    enabled: true,
    isStatic: true,
    allowNormalOcclusionTransforms: true,
    allowNormalOcclusionTexCoord1: true,
  });
  const normal = prepareViewerNormalOcclusionTextureUv(document, scene.primitives, {
    enabled: true,
    isStatic: true,
    allowTexCoord1: true,
  });
  assert.equal(pbr.materials.get(0)?.metallicRoughness?.texCoord, 1);
  assert.equal(normal.get(0)?.normal?.texCoord, 1);
  assert.equal(normal.get(0)?.occlusion?.texCoord, 1);
  const shared = pbr.streams.get(primitive)?.texcoord1;
  assert.ok(shared);
  assert.equal(shared.byteLength, primitive.indices.length * Float32Array.BYTES_PER_ELEMENT * 2);
  assert.deepEqual(
    shared,
    prepareViewerNormalOcclusionUv1Streams(scene.primitives, normal).streams.get(primitive)?.texcoord1,
  );
});

test('UV1 selectors remain gated when deforming or when the 224-byte composer lacks UV1 vertex input', () => {
  const { document, scene } = importedFixture(true, false);
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, scene.primitives, {
      enabled: true,
      isStatic: true,
      allowTexCoord1: true,
      hasMorphTargets: true,
    }),
    /do not support skinned or morphed geometry/,
  );
  assert.throws(
    () => withTerraViewerNormalOcclusionTextureUv(terraViewerShader, { allowTexCoord1: true }),
    /requires the UV1 vertex input composer/,
  );
});
