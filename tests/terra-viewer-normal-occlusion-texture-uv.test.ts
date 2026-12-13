import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import {
  packViewerNormalOcclusionUvRows,
  prepareViewerNormalOcclusionTextureUv,
  TERRA_VIEWER_NORMAL_OCCLUSION_UV_UNIFORM_BYTES,
  prepareViewerNormalOcclusionUv1Streams,
  ViewerNormalOcclusionUvError,
  withTerraViewerNormalOcclusionTextureUv,
} from '../src/terra/viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { prepareViewerPbrTextureUvTransforms } from '../src/terra/viewer/materials/viewer-pbr-texture-uv.ts';
import { prepareViewerPbrTextureUv1, withTerraViewerPbrTextureUv1 } from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS } from './terra-viewer-pbr-texture-uv-variants.ts';
import { buildViewerNormalOcclusionTextureUvFixtureGlb } from './support/terra/fixtures/viewer-normal-occlusion-texture-uv-fixture.ts';

function fixture(bytes = buildViewerNormalOcclusionTextureUvFixtureGlb()) {
  const parsed = parseGLB(bytes);
  assert.ok(parsed.bin, 'fixture GLB must embed its images');
  const document = parsed.json as Record<string, any>;
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
    unlitHandling: 'external',
  });
  assert.equal(imported.primitives.length, 1);
  const primitive = imported.primitives[0]!;
  assert.notDeepEqual(
    primitive.attributes.TEXCOORD_0?.values,
    primitive.attributes.TEXCOORD_1?.values,
    'fixture GLB must contain different UV0 and UV1 values',
  );
  return { document, primitive, bytes };
}

function transformedInfo(offset: [number, number], rotation: number, scale: [number, number], texCoord = 0) {
  return {
    index: 0,
    texCoord: 1 - texCoord,
    extensions: {
      [KHR_TEXTURE_TRANSFORM]: { offset, rotation, scale, texCoord },
    },
  };
}

test('actual embedded GLB resolves independent normal and occlusion UV0 transforms and packs distinct rows', () => {
  const { document, primitive } = fixture();
  const material = document.materials[0] as Record<string, any>;
  assert.equal(material.normalTexture.texCoord, 1, 'normal source set is UV1');
  assert.equal(material.normalTexture.extensions[KHR_TEXTURE_TRANSFORM].texCoord, 0,
    'normal KHR override selects UV0');
  assert.equal(material.occlusionTexture.texCoord, 1, 'occlusion core set is overridden independently to UV0');
  assert.equal(material.occlusionTexture.extensions[KHR_TEXTURE_TRANSFORM].texCoord, 0);
  const prepared = prepareViewerNormalOcclusionTextureUv(document, [primitive], {
    enabled: true,
    isStatic: true,
    renderPath: 'direct',
  });
  const binding = prepared.get(0)!;
  assert.equal(binding.normal?.texCoord, 0);
  assert.equal(binding.occlusion?.texCoord, 0);
  assert.deepEqual(binding.normal?.transform.offset, [0.25, -0.5]);
  assert.deepEqual(binding.occlusion?.transform.offset, [-0.125, 0.375]);
  assert.notDeepEqual(binding.normal?.transform, binding.occlusion?.transform);

  const rows = packViewerNormalOcclusionUvRows(binding);
  assert.equal(TERRA_VIEWER_NORMAL_OCCLUSION_UV_UNIFORM_BYTES, 64);
  assert.equal(rows.length, 16);
  const normalCos = Math.fround(Math.cos(Math.fround(Math.PI / 6)));
  const normalSin = Math.fround(Math.sin(Math.fround(Math.PI / 6)));
  assert.equal(rows[0], Math.fround(normalCos * 1.5));
  assert.equal(rows[1], Math.fround(-normalSin * 0.75));
  assert.equal(rows[2], 0.25);
  assert.equal(rows[3], 0, 'normal UV transform is explicitly UV0');
  assert.equal(rows[8], Math.fround(Math.cos(Math.fround(-Math.PI / 4)) * 0.5));
  assert.equal(rows[10], -0.125);
  assert.equal(rows[11], 0, 'occlusion UV transform is independently UV0');
  assert.notEqual(rows[2], rows[10], 'slot offsets remain independent');
});

test('224-byte normal/occlusion transforms compose with a real MR UV1 stream only under explicit joint opt-in', () => {
  const { document, primitive } = fixture(buildViewerNormalOcclusionTextureUvFixtureGlb({ metallicRoughnessUv1: true }));
  const normal = prepareViewerNormalOcclusionTextureUv(document, [primitive], {
    enabled: true,
    isStatic: true,
    renderPath: 'direct',
  });
  assert.equal(normal.get(0)?.normal?.texCoord, 0);
  assert.equal(normal.get(0)?.occlusion?.texCoord, 0);

  assert.throws(() => prepareViewerPbrTextureUv1(document, [primitive], {
    enabled: true,
    isStatic: true,
  }), /normalTexture KHR_texture_transform is unsupported/);
  const pbr = prepareViewerPbrTextureUv1(document, [primitive], {
    enabled: true,
    isStatic: true,
    allowNormalOcclusionTransforms: true,
  });
  assert.equal(pbr.materials.get(0)?.metallicRoughness?.texCoord, 1);
  assert.ok(pbr.streams.has(primitive));
  assert.equal(pbr.materials.get(0)?.emissive?.texCoord, 0);
  const uv0Fixture = fixture();
  assert.throws(() => prepareViewerPbrTextureUvTransforms(uv0Fixture.document, [uv0Fixture.primitive], {
    enabled: true,
  }), /normalTexture KHR_texture_transform is unsupported/);
  const pbrRows = prepareViewerPbrTextureUvTransforms(uv0Fixture.document, [uv0Fixture.primitive], {
    enabled: true,
    allowNormalOcclusionTransforms: true,
  });
  assert.ok(pbrRows.has(0));

  const composed = withTerraViewerNormalOcclusionTextureUv(
    withTerraViewerPbrTextureUv1(terraViewerShader),
  );
  assert.match(composed, /normalUvRow0/);
  assert.match(composed, /metallicRoughnessUvRow0/);
});

test('actual GLB supports independent normal/occlusion UV1 KHR overrides with a bounded UV1 sidecar', () => {
  for (const [normalUv1, occlusionUv1] of [[true, false], [false, true], [true, true]] as const) {
    const { document, primitive } = fixture(buildViewerNormalOcclusionTextureUvFixtureGlb({ normalUv1, occlusionUv1 }));
    assert.throws(
      () => prepareViewerNormalOcclusionTextureUv(document, [primitive], { enabled: true, isStatic: true }),
      /resolves to TEXCOORD_1; only TEXCOORD_0 is supported/,
      'UV1 remains fail-closed without explicit opt-in',
    );
    const prepared = prepareViewerNormalOcclusionTextureUv(document, [primitive], {
      enabled: true,
      isStatic: true,
      allowTexCoord1: true,
    });
    const material = prepared.get(0)!;
    assert.equal(material.normal?.texCoord, normalUv1 ? 1 : 0);
    assert.equal(material.occlusion?.texCoord, occlusionUv1 ? 1 : 0);
    const rows = packViewerNormalOcclusionUvRows(material);
    assert.equal(rows[3], normalUv1 ? 1 : 0, 'normal slot selector is independently packed');
    assert.equal(rows[11], occlusionUv1 ? 1 : 0, 'occlusion slot selector is independently packed');
    const sidecars = prepareViewerNormalOcclusionUv1Streams([primitive], prepared);
    assert.equal(sidecars.streams.has(primitive), normalUv1 || occlusionUv1);
    assert.equal(sidecars.byteLength, normalUv1 || occlusionUv1 ? primitive.indices.length * 8 : 0);
    if (normalUv1 || occlusionUv1) {
      const uv = primitive.attributes.TEXCOORD_1!.values;
      const expected = new Float32Array(primitive.indices.length * 2);
      primitive.indices.forEach((index, i) => {
        expected[i * 2] = uv[index * 2]!;
        expected[i * 2 + 1] = uv[index * 2 + 1]!;
      });
      assert.deepEqual(sidecars.streams.get(primitive)?.texcoord1, expected);
      assert.throws(
        () => prepareViewerNormalOcclusionUv1Streams([primitive], prepared, { maxStreamBytes: sidecars.byteLength - 1 }),
        /aggregate limit/,
      );
    }
  }

  const { document, primitive } = fixture(buildViewerNormalOcclusionTextureUvFixtureGlb({ normalUv1: true }));
  const prepared = prepareViewerNormalOcclusionTextureUv(document, [primitive], {
    enabled: true, isStatic: true, allowTexCoord1: true,
  });
  const uv1 = withTerraViewerPbrTextureUv1(terraViewerShader);
  const composed = withTerraViewerNormalOcclusionTextureUv(uv1, { allowTexCoord1: true });
  assert.match(composed, /select\(input\.uv, input\.uv1, material\.normalUvRow0\.w > 0\.5\)/);
  assert.match(composed, /select\(input\.uv, input\.uv1, material\.occlusionUvRow0\.w > 0\.5\)/);
  assert.throws(
    () => withTerraViewerNormalOcclusionTextureUv(terraViewerShader, { allowTexCoord1: true }),
    /requires the UV1 vertex input composer/,
  );
  const noUv1 = {
    ...primitive,
    attributes: Object.fromEntries(
      Object.entries(primitive.attributes).filter(([semantic]) => semantic !== 'TEXCOORD_1'),
    ),
  };
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, [noUv1], {
      enabled: true, isStatic: true, allowTexCoord1: true,
    }),
    /TEXCOORD_1/,
  );
  assert.equal(prepared.get(0)?.normal?.texCoord, 1);
});

test('normal and occlusion transforms fail closed on UV1, missing UV0, disabled opt-in, or non-static/alpha modes', () => {
  const { document, primitive } = fixture();
  const material = document.materials[0] as Record<string, any>;
  material.normalTexture = { index: 0, texCoord: 1 };
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, [primitive], { enabled: true, isStatic: true }),
    /normalTexture resolves to TEXCOORD_1/,
  );

  material.normalTexture = transformedInfo([0.1, 0.2], 0, [1, 1]);
  material.occlusionTexture = undefined;
  const noUv0 = {
    ...primitive,
    attributes: Object.fromEntries(
      Object.entries(primitive.attributes).filter(([semantic]) => semantic !== 'TEXCOORD_0'),
    ),
  };
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, [noUv0], { enabled: true, isStatic: true }),
    /TEXCOORD_0/,
  );

  material.normalTexture = undefined;
  material.occlusionTexture = transformedInfo([0, 0], 0, [1, 1], 1);
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, [primitive], { enabled: true, isStatic: true }),
    /occlusionTexture resolves to TEXCOORD_1/,
  );

  material.occlusionTexture = transformedInfo([0, 0], 0, [1, 1]);
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, [primitive], { enabled: false, isStatic: true }),
    ViewerNormalOcclusionUvError,
  );
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, [primitive], { enabled: true, isStatic: false }),
    /static scenes only/,
  );
  material.alphaMode = 'MASK';
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(document, [primitive], { enabled: true, isStatic: true }),
    /must be OPAQUE/,
  );
});

test('actual unlit, MASK, and BLEND GLBs fail closed before 224-byte material preparation', () => {
  const unlit = fixture(buildViewerNormalOcclusionTextureUvFixtureGlb({ unlit: true }));
  assert.throws(
    () => prepareViewerNormalOcclusionTextureUv(unlit.document, [unlit.primitive], {
      enabled: true,
      isStatic: true,
    }),
    /KHR_materials_unlit/,
  );

  for (const alphaMode of ['MASK', 'BLEND'] as const) {
    const entry = fixture(buildViewerNormalOcclusionTextureUvFixtureGlb({ alphaMode }));
    assert.throws(
      () => prepareViewerNormalOcclusionTextureUv(entry.document, [entry.primitive], {
        enabled: true,
        isStatic: true,
      }),
      /must be OPAQUE/,
      alphaMode + ' must not fall back to the transformed direct PBR path',
    );
  }
});

test('selected-scene deformation and Hi-Z paths reject the 224-byte transform candidate', () => {
  const { document, primitive } = fixture();
  const reject = (options: Parameters<typeof prepareViewerNormalOcclusionTextureUv>[2], pattern: RegExp) =>
    assert.throws(
      () => prepareViewerNormalOcclusionTextureUv(document, [primitive], { enabled: true, isStatic: true, ...options }),
      pattern,
    );
  reject({ hasSkin: true }, /do not support skinned or morphed/);
  reject({ hasMorphTargets: true }, /do not support skinned or morphed/);
  reject({ renderPath: 'hiz' }, /require direct rendering; hiz is unsupported/);
  reject({ renderPath: 'cluster' }, /require direct rendering; cluster is unsupported/);
  reject({ renderPath: 'shadow' }, /require direct rendering; shadow is unsupported/);
  reject({ renderPath: 'ssao' }, /require direct rendering; ssao is unsupported/);
  reject({ renderPath: 'specular' }, /require direct rendering; specular is unsupported/);
  reject({ renderPath: 'punctual' }, /require direct rendering; punctual is unsupported/);
});

test('production shader composition appends only four UV rows and transforms normal/occlusion independently', () => {
  for (const [name, source] of TERRA_VIEWER_PBR_TEXTURE_UV_SHADER_VARIANTS) {
    const direct = withTerraViewerNormalOcclusionTextureUv(source);
    const combined = withTerraViewerNormalOcclusionTextureUv(withTerraViewerPbrTextureUv1(source));
    for (const [label, shader] of [['direct', direct], ['UV1', combined]] as const) {
      const material = shader.match(/struct MaterialUniforms \{([\s\S]*?)\n\}/)?.[1];
      assert.ok(material, name + ' ' + label + ' MaterialUniforms exists');
      assert.equal((material!.match(/:\s*vec4<f32>/g) ?? []).length, 14,
        name + ' ' + label + ' ABI has 224 bytes');
      assert.match(shader, /normalSourceUv, material\.normalUvRow0, material\.normalUvRow1/,
        name + ' ' + label + ' normal applies its independent selected source UV');
      assert.match(shader, /occlusionSourceUv, material\.occlusionUvRow0, material\.occlusionUvRow1/,
        name + ' ' + label + ' occlusion applies its independent selected source UV');
      assert.match(shader, /textureSample\(normalTexture, normalSampler, normalUv\)/, name + ' ' + label);
      assert.match(shader, /textureSample\(occlusionTexture, occlusionSampler, occlusionUv\)/, name + ' ' + label);
      const groups = Array.from(shader.matchAll(/@group\((\d+)\)/g), (match) => Number(match[1]));
      assert.ok(groups.every((group) => group <= 3), name + ' ' + label + ' keeps the existing bind groups');
    }
  }
});
