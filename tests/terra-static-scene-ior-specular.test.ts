import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import type { GltfMaterialImageResolution } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import {
  estimateTexturedIorSpecularStrengthTextures,
  prepareTexturedIorSpecularMaterials,
  type TexturedIorSpecularMaterial,
} from '../src/terra/renderer/static/static-renderer-textured-specular.ts';
import { buildStaticRendererMixedIorSpecularGlb } from './terra-static-scene-ior-specular-fixture.ts';

function alterGlb(mutator: (document: Record<string, unknown>) => void): Uint8Array {
  const parsed = parseGLB(buildStaticRendererMixedIorSpecularGlb());
  if (!parsed.bin) throw new Error('mixed material fixture must contain BIN');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  mutator(document);
  const json = new TextEncoder().encode(JSON.stringify(document));
  const align4 = (size: number) => Math.ceil(size / 4) * 4;
  const jsonLength = align4(json.byteLength);
  const binLength = align4(parsed.bin.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(parsed.bin, binOffset + 8);
  return bytes;
}

function materials(document: Record<string, unknown>): Array<Record<string, unknown>> {
  return document.materials as Array<Record<string, unknown>>;
}

test('static scene rejects required IOR+specular by default and exposes mixed primitive descriptors with opt-in', () => {
  const glb = buildStaticRendererMixedIorSpecularGlb();
  assert.throws(() => parseStaticSceneGLB(glb), /Unsupported required glTF extension/);

  const imported = parseStaticSceneGLB(glb, undefined, { iorSpecularHandling: 'external' });
  assert.equal(imported.materials.length, 2);
  assert.equal(imported.primitives.length, 2);
  assert.equal(imported.primitives[0]!.materialIndex, 0);
  assert.equal(imported.primitives[1]!.materialIndex, 1);
  assert.deepEqual(imported.materials[0]!.iorSpecular!.dielectricF0, [Math.fround(0.04), Math.fround(0.04), Math.fround(0.04)]);
  assert.equal(imported.materials[0]!.iorSpecular!.dielectricF90, 1, 'baseline material gets core-compatible defaults in the same variant');
  const extension = imported.materials[1]!.iorSpecular!;
  assert.equal(extension.ior.ior, 1.33);
  assert.equal(extension.specular.specularFactor, Math.fround(0.55));
  assert.equal(extension.dielectricF90, Math.fround(0.55));
  assert.deepEqual(extension.dielectricF0, [
    Math.fround(Math.fround(Math.fround(((1.33 - 1) / (1.33 + 1)) ** 2) * Math.fround(1.8)) * Math.fround(0.55)),
    Math.fround(Math.fround(Math.fround(((1.33 - 1) / (1.33 + 1)) ** 2) * Math.fround(0.7)) * Math.fround(0.55)),
    Math.fround(Math.fround(Math.fround(((1.33 - 1) / (1.33 + 1)) ** 2) * Math.fround(4)) * Math.fround(0.55)),
  ]);
});

test('external parser accepts optional extension use and enforces extension declarations', () => {
  const optional = alterGlb((document) => { delete document.extensionsRequired; });
  const parsed = parseStaticSceneGLB(optional, undefined, { iorSpecularHandling: 'external' });
  assert.equal(parsed.materials[1]!.iorSpecular!.ior.ior, 1.33);

  const missingUsed = alterGlb((document) => {
    document.extensionsUsed = [KHR_MATERIALS_IOR];
    delete document.extensionsRequired;
  });
  assert.throws(
    () => parseStaticSceneGLB(missingUsed, undefined, { iorSpecularHandling: 'external' }),
    /must declare it in extensionsUsed/,
  );

  const unknownRequired = alterGlb((document) => {
    document.extensionsUsed = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, 'EXT_vendor_required'];
    document.extensionsRequired = ['EXT_vendor_required'];
  });
  assert.throws(
    () => parseStaticSceneGLB(unknownRequired, undefined, { iorSpecularHandling: 'external' }),
    /Unsupported required glTF extension/,
  );
});

test('external IOR+specular path fails closed for textures, alpha, incompatible or unimplemented material extensions', () => {
  const cases: Array<[string, (document: Record<string, unknown>) => void, RegExp]> = [
    ['MASK', (document) => { materials(document)[1]!.alphaMode = 'MASK'; }, /OPAQUE alphaMode/],
    ['BLEND', (document) => { materials(document)[1]!.alphaMode = 'BLEND'; }, /OPAQUE alphaMode/],
    ['normal map', (document) => { materials(document)[1]!.normalTexture = { index: 0 }; }, /rejects core material textures/],
    ['unlit', (document) => {
      const extensions = materials(document)[1]!.extensions as Record<string, unknown>;
      extensions.KHR_materials_unlit = {};
    }, /incompatible unlit/],
    ['clearcoat', (document) => {
      const extensions = materials(document)[1]!.extensions as Record<string, unknown>;
      extensions.KHR_materials_clearcoat = {};
      document.extensionsUsed = [...document.extensionsUsed as string[], 'KHR_materials_clearcoat'];
    }, /combines KHR_materials_specular with clearcoat/],
    ['transmission', (document) => {
      const extensions = materials(document)[1]!.extensions as Record<string, unknown>;
      extensions.KHR_materials_transmission = {};
    }, /uses unsupported material extension/],
  ];
  for (const [label, mutate, expected] of cases) {
    const glb = alterGlb(mutate);
    assert.throws(
      () => parseStaticSceneGLB(glb, undefined, { iorSpecularHandling: 'external' }),
      (error: unknown) => error instanceof StaticMeshError && expected.test(error.message),
      label,
    );
  }
});

test('textured IOR+specular packs independently transformed color and strength slots', () => {
  const glb = alterGlb((document) => {
    document.textures = [{ source: 0 }, { source: 0 }];
    document.extensionsUsed = [...document.extensionsUsed as string[], KHR_TEXTURE_TRANSFORM];
    document.extensionsRequired = [...document.extensionsRequired as string[], KHR_TEXTURE_TRANSFORM];
    const material = materials(document)[1]!;
    const extension = (material.extensions as Record<string, Record<string, unknown>>)[KHR_MATERIALS_SPECULAR]!;
    extension.specularColorTexture = {
      index: 0,
      texCoord: 1,
      extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [0.25, 0.125], scale: [2, 3], texCoord: 0 } },
    };
    extension.specularTexture = {
      index: 1,
      extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [-0.25, 0.5], scale: [4, 5] } },
    };
    const pbr = material.pbrMetallicRoughness as Record<string, unknown>;
    pbr.baseColorTexture = { index: 0, extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [0.125, 0.25] } } };
  });
  const options = { iorSpecularHandling: 'textured-external', textureTransformHandling: 'external' } as const;
  const document = parseGLB(glb).json;
  const scene = parseStaticSceneGLB(glb, undefined, { ...options, textureHandling: 'external' });
  assert.equal(resolveGltfMaterialDescriptors(document, 2, options).materials[1]!.textures.baseColor!.textureTransform?.offset[0], 0.125);

  const rows = prepareTexturedIorSpecularMaterials(scene, document);
  assert.deepEqual([...rows.keys()], [1]);
  const row = rows.get(1)!;
  assert.equal(row.colorTextureIndex, 0);
  assert.equal(row.strengthTextureIndex, 1);
  assert.deepEqual(row.values, new Float32Array([
    1.8, 0.7, 4, 0.55, ((1.33 - 1) / (1.33 + 1)) ** 2, 0, 0, 0,
    2, -0, 0.25, 0, 0, 3, 0.125, 0,
    4, -0, -0.25, 0, 0, 5, 0.5, 0,
  ]));
});

test('textured IOR+specular validates references and gates authored textures on selected geometry', () => {
  const fixture = (index: number, texCoord: number) => alterGlb((document) => {
    document.textures = [{ source: 0 }];
    const extension = (materials(document)[1]!.extensions as Record<string, Record<string, unknown>>)[KHR_MATERIALS_SPECULAR]!;
    extension.specularTexture = { index, texCoord };
  });
  const options = { iorSpecularHandling: 'textured-external' } as const;
  assert.throws(() => parseStaticSceneGLB(fixture(1, 0), undefined, options), /specularTexture.index.*missing texture/);
  assert.throws(() => parseStaticSceneGLB(fixture(0, 0), undefined, { iorSpecularHandling: 'external' }), /textures are unsupported by the factor-only path/);
  const unsupported = fixture(0, 1);
  assert.throws(() => prepareTexturedIorSpecularMaterials(
    parseStaticSceneGLB(unsupported, undefined, options), parseGLB(unsupported).json,
  ), /only TEXCOORD_0/);

  const valid = fixture(0, 0);
  const scene = parseStaticSceneGLB(valid, undefined, options);
  const primitives = scene.primitives.map((primitive) => ({
    ...primitive,
    attributes: { ...primitive.attributes, TEXCOORD_0: undefined },
  }));
  assert.throws(() => prepareTexturedIorSpecularMaterials(
    { ...scene, primitives }, parseGLB(valid).json,
  ), /require TEXCOORD_0 on every selected primitive/);
});

test('textured specular and factor-only triple materials use separate source rows', () => {
  const fixture = (combinedHasTexture: boolean) => alterGlb((document) => {
    document.textures = [{ source: 0 }];
    document.extensionsUsed = [...document.extensionsUsed as string[], KHR_MATERIALS_CLEARCOAT];
    materials(document)[0]!.extensions = {
      [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: 0.5 },
      [KHR_MATERIALS_SPECULAR]: combinedHasTexture ? { specularTexture: { index: 0 } } : {},
    };
    const extension = (materials(document)[1]!.extensions as Record<string, Record<string, unknown>>)[KHR_MATERIALS_SPECULAR]!;
    extension.specularTexture = { index: 0 };
  });
  const options = { iorSpecularHandling: 'textured-external', iorSpecularClearcoatHandling: 'external' } as const;
  const glb = fixture(false);
  const scene = parseStaticSceneGLB(glb, undefined, options);
  const document = parseGLB(glb).json;
  assert.equal(resolveGltfMaterialDescriptors(document, 1, options).materials.length, 2);
  assert.deepEqual([...prepareTexturedIorSpecularMaterials(scene, document, { tripleHandled: true }).keys()], [1]);
  assert.throws(() => parseStaticSceneGLB(fixture(true), undefined, options), /textures are unsupported by the factor-only path/);
});

test('specular strength texture estimates share sRGB alpha and account each linear texture once', () => {
  const row = (strengthTextureIndex: number): TexturedIorSpecularMaterial => ({
    values: new Float32Array(24), colorTextureIndex: null, strengthTextureIndex,
  });
  const rows = new Map([[0, row(0)], [1, row(1)], [2, row(1)]]);
  const resolution: GltfMaterialImageResolution = {
    images: new Map(),
    textures: [0, 1].map((index) => ({
      textureIndex: index,
      imageIndex: index,
      samplerIndex: null,
      image: { width: 4, height: 2 } as ImageBitmap,
      sampler: {
        source: {},
        effective: { magFilter: 'auto', minFilter: 'auto', wrapS: 10497, wrapT: 10497 },
      },
    })),
    dispose() {},
  };
  assert.equal(estimateTexturedIorSpecularStrengthTextures(rows, resolution, 64), 64);
  assert.equal(estimateTexturedIorSpecularStrengthTextures(rows, resolution, 32, undefined, new Set([0])), 32);
  assert.throws(() => estimateTexturedIorSpecularStrengthTextures(rows, resolution, 31, undefined, new Set([0])), /scene texture budget/);
});
