import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB, parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { parseTexturedSceneGLB, parseAnimatedTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';
import { gltfDielectricF0FromIor, KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { KHR_MATERIALS_TRANSMISSION } from '../src/terra/gltf/materials/gltf-transmission-materials.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import {
  createDefaultStaticRendererLayeredMaterialValues,
  prepareStaticRendererLayeredMaterials,
} from '../src/terra/renderer/static/static-renderer-layered-materials.ts';
import {
  KHR_MATERIALS_ANISOTROPY,
  prepareStaticRendererAnisotropyMaterials,
} from '../src/terra/renderer/static/static-renderer-anisotropy-materials.ts';
import {
  KHR_MATERIALS_IRIDESCENCE,
  prepareStaticRendererIridescenceMaterials,
} from '../src/terra/renderer/static/static-renderer-iridescence-materials.ts';
import { createViewerAttributeAwareTangentLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-tangent-lod-fixture.ts';
import { buildGltfPbrTextureGlb } from './terra-gltf-pbr-texture-fixture.ts';
import type { GltfMaterialImageResolution } from '../src/terra/gltf/gltf-images.ts';
import { KHR_MATERIALS_SHEEN } from '../src/terra/gltf/materials/gltf-sheen-materials.ts';
import {
  estimateStaticRendererSheenRoughnessTextures,
  prepareStaticRendererSheenMaterials,
  type StaticRendererSheenMaterial,
} from '../src/terra/renderer/static/static-renderer-sheen-materials.ts';

function rebuildGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const paddedJsonLength = Math.ceil(json.length / 4) * 4;
  const paddedBinLength = Math.ceil(bin.length / 4) * 4;
  const result = new Uint8Array(12 + 8 + paddedJsonLength + 8 + paddedBinLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, result.length, true);
  view.setUint32(12, paddedJsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + paddedJsonLength);
  result.set(json, 20);
  const offset = 20 + paddedJsonLength;
  view.setUint32(offset, paddedBinLength, true);
  view.setUint32(offset + 4, 0x004e4942, true);
  result.set(bin, offset + 8);
  return result;
}

test('each GLB scene import decodes one JSON chunk and owns independent geometry', async t => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const json = bytes.toString('utf8', 20, 20 + bytes.readUInt32LE(12));
  const parse = t.mock.method(JSON, 'parse');
  const first = parseStaticSceneGLB(bytes);
  const second = parseAnimatedSceneGLB(bytes);
  const textured = await parseTexturedSceneGLB(bytes);
  t.after(() => textured.dispose());
  const animated = await parseAnimatedTexturedSceneGLB(bytes);
  t.after(() => animated.dispose());

  assert.equal(parse.mock.calls.filter(call => call.arguments[0] === json).length, 4);
  first.primitives[0]!.positions[1] = -100;
  for (const other of [second, textured, animated]) {
    assert.equal(other.primitives[0]!.positions[1], 1);
  }
  bytes[0] = 0;
  assert.throws(() => parseStaticSceneGLB(bytes), /magic/);
});

test('a static GLB scene keeps mesh-local geometry while exposing transformed instances', async () => {
  const fixture = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const glb = parseGLB(fixture);
  assert.ok(glb.bin);
  const document = structuredClone(glb.json);
  document.nodes = [
    { translation: [3, 0, 0], children: [1] },
    { mesh: 0, translation: [0, 2, 0] },
    { mesh: 0, translation: [-4, 0, 0] },
  ];
  document.scenes = [{ nodes: [0, 2] }];
  document.scene = 0;
  const loaded = parseStaticSceneGLB(rebuildGlb(document, glb.bin));
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 2);
  const [first, second] = loaded.scene.meshInstances;
  assert.equal(first.meshIndex, 0);
  assert.equal(second.meshIndex, 0);
  assert.deepEqual(Array.from(first.node.worldMatrix.slice(12, 15)), [3, 2, 0]);
  assert.deepEqual(Array.from(second.node.worldMatrix.slice(12, 15)), [-4, 0, 0]);
  assert.equal(loaded.primitives[0].positions[1], 1);
});

test('static scene opt-in preserves validated KHR emissive strength for external GI consumers', async () => {
  const fixture = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const source = parseGLB(fixture);
  assert.ok(source.bin);
  const document = structuredClone(source.json);
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  material.emissiveFactor = [0.25, 0.5, 0.75];
  material.extensions = {
    ...(material.extensions as Record<string, unknown> | undefined),
    [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: 4 },
  };
  document.extensionsUsed = [KHR_MATERIALS_EMISSIVE_STRENGTH];
  const bytes = rebuildGlb(document, source.bin);
  assert.throws(() => parseStaticSceneGLB(bytes), /emissive_strength/);
  const loaded = parseStaticSceneGLB(bytes, undefined, { emissiveStrengthHandling: 'external' });
  assert.equal(loaded.materials[0]!.emissiveStrength, 4);
  assert.deepEqual([...loaded.materials[0]!.emissiveFactor], [0.25, 0.5, 0.75]);
});

test('static sheen opt-in accepts separate required IOR and preserves same-material emissive strength', async () => {
  const fixture = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const source = parseGLB(fixture);
  assert.ok(source.bin);
  const document = structuredClone(source.json);
  document.extensionsUsed = [KHR_MATERIALS_SHEEN, KHR_MATERIALS_EMISSIVE_STRENGTH, KHR_MATERIALS_IOR];
  document.extensionsRequired = document.extensionsUsed;
  const materials = document.materials as Array<Record<string, unknown>>;
  const sheen = { sheenColorFactor: [0.25, 0.5, 0.75], sheenRoughnessFactor: 0.5 };
  const extensions = {
    [KHR_MATERIALS_SHEEN]: sheen,
    [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: 4 },
  };
  materials[0]!.extensions = extensions;
  materials.push({ extensions: { [KHR_MATERIALS_IOR]: { ior: 1.4 } } });
  const materialOptions = { emissiveStrengthHandling: 'external', iorSpecularHandling: 'external' } as const;
  const sceneOptions = { ...materialOptions, sheenHandling: 'external' } as const;
  const bytes = rebuildGlb(document, source.bin);
  assert.throws(() => parseStaticSceneGLB(bytes, undefined, materialOptions), /required.*KHR_materials_sheen/);
  const scene = parseStaticSceneGLB(bytes, undefined, sceneOptions);
  assert.equal(scene.materials[0]!.emissiveStrength, 4);
  assert.equal(resolveGltfMaterialDescriptors(document, 0, sceneOptions).materials.length, 2);
  assert.deepEqual([...prepareStaticRendererSheenMaterials(scene, document)], [[0, {
    values: new Float32Array([0.25, 0.5, 0.75, 0.5]),
    colorTextureIndex: null,
    roughnessTextureIndex: null,
  }]]);

  materials[0]!.extensions = { ...extensions, [KHR_MATERIALS_IOR]: { ior: 1.4 } };
  assert.throws(() => parseStaticSceneGLB(rebuildGlb(document, source.bin!), undefined, sceneOptions),
    /sheen with unsupported material extension.*KHR_materials_ior/);
  assert.throws(() => resolveGltfMaterialDescriptors(document, 0, sceneOptions),
    /sheen with unsupported material extension.*KHR_materials_ior/);
});

test('selected sheen materials require single-sided OPAQUE and UV0 for textures', async () => {
  const fixture = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const source = parseGLB(fixture);
  assert.ok(source.bin);
  const document = structuredClone(source.json);
  document.extensionsUsed = [KHR_MATERIALS_SHEEN];
  document.textures = [{}];
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  material.extensions = { [KHR_MATERIALS_SHEEN]: { sheenRoughnessTexture: { index: 0 } } };
  const options = { sheenHandling: 'external' } as const;
  const parse = () => parseStaticSceneGLB(rebuildGlb(document, source.bin!), undefined, options);
  assert.throws(() => prepareStaticRendererSheenMaterials(parse(), document), /require TEXCOORD_0/);
  material.doubleSided = true;
  assert.throws(() => prepareStaticRendererSheenMaterials(parse(), document), /single-sided OPAQUE/);
});

const texturedLayerOptions = {
  textureHandling: 'external',
  iorClearcoatHandling: 'textured-external',
  iorSpecularHandling: 'textured-external',
  sheenHandling: 'external',
} as const;
const layeredOptions = { ...texturedLayerOptions, layeredMaterialsHandling: 'external' } as const;

test('layered material opt-in packs seven independent texture slots on the selected material', () => {
  const source = parseGLB(buildGltfPbrTextureGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json);
  document.extensionsUsed = [
    KHR_MATERIALS_SHEEN, KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT, KHR_MATERIALS_SPECULAR, KHR_TEXTURE_TRANSFORM,
  ];
  document.extensionsRequired = document.extensionsUsed;
  document.textures = Array.from({ length: 7 }, () => ({ source: 0 }));
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  const texture = (index: number) => ({
    index,
    extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [(index + 1) / 8, 0], scale: [index + 1, 1] } },
  });
  material.extensions = {
    [KHR_MATERIALS_IOR]: { ior: 2 },
    [KHR_MATERIALS_SPECULAR]: {
      specularFactor: 0.625,
      specularColorFactor: [0.25, 0.5, 1],
      specularColorTexture: texture(0),
      specularTexture: texture(1),
    },
    [KHR_MATERIALS_CLEARCOAT]: {
      clearcoatFactor: 0.75,
      clearcoatRoughnessFactor: 0.125,
      clearcoatTexture: texture(2),
      clearcoatRoughnessTexture: texture(3),
      clearcoatNormalTexture: { ...texture(4), scale: 0.5 },
    },
    [KHR_MATERIALS_SHEEN]: {
      sheenColorFactor: [0.125, 0.25, 0.5],
      sheenRoughnessFactor: 0.375,
      sheenColorTexture: { index: 5 },
      sheenRoughnessTexture: { index: 6 },
    },
  };
  const bytes = rebuildGlb(document, source.bin);
  assert.throws(() => parseStaticSceneGLB(bytes, undefined, texturedLayerOptions), /sheen with unsupported material extension/);
  assert.throws(() => resolveGltfMaterialDescriptors(document, 7, texturedLayerOptions), /sheen with unsupported material extension/);
  const scene = parseStaticSceneGLB(bytes, undefined, layeredOptions);
  assert.equal(resolveGltfMaterialDescriptors(document, 7, layeredOptions).materials.length, 1);

  const original = structuredClone(document);
  const { materials, specularMaterials, clearcoatMaterials, sheenMaterials } = prepareStaticRendererLayeredMaterials(scene, document);
  assert.deepEqual(document, original);
  assert.deepEqual([...materials.keys()], [0]);
  const row = materials.get(0)!;
  const spec = specularMaterials.get(0)!;
  const coat = clearcoatMaterials.get(0)!;
  const sheen = sheenMaterials.get(0)!;
  assert.equal(row.byteLength, 224);
  assert.deepEqual([spec.colorTextureIndex, spec.strengthTextureIndex], [0, 1]);
  assert.deepEqual([coat.clearcoatTextureIndex, coat.clearcoatRoughnessTextureIndex, coat.clearcoatNormalTextureIndex], [2, 3, 4]);
  assert.deepEqual([sheen.colorTextureIndex, sheen.roughnessTextureIndex], [5, 6]);
  assert.deepEqual([...row.slice(0, 5)], [0.25, 0.5, 1, 0.625, gltfDielectricF0FromIor(2)]);
  assert.deepEqual([...row.slice(24, 28)], [0.75, 0.125, 0.5, 7]);
  assert.deepEqual([...row.slice(52)], [0.125, 0.25, 0.5, 0.375]);
  for (const [slot, offset] of [8, 16, 28, 36, 44].entries()) {
    assert.equal(row[offset], slot + 1);
    assert.equal(row[offset + 2], (slot + 1) / 8);
  }

  const hiddenScene = { ...scene, scene: { ...scene.scene, meshInstances: [] } };
  assert.equal(prepareStaticRendererLayeredMaterials(hiddenScene, document).materials.size, 0);
  const noUvScene = { ...scene, primitives: scene.primitives.map((primitive) => ({
    ...primitive, attributes: { ...primitive.attributes, TEXCOORD_0: undefined },
  })) };
  assert.throws(() => prepareStaticRendererLayeredMaterials(noUvScene, document), /require TEXCOORD_0/);

  document.extensionsUsed = [...document.extensionsUsed as string[], KHR_MATERIALS_TRANSMISSION];
  (material.extensions as Record<string, unknown>)[KHR_MATERIALS_TRANSMISSION] = { transmissionFactor: 0.5 };
  assert.throws(() => parseStaticSceneGLB(rebuildGlb(document, source.bin!), undefined, {
    ...layeredOptions, transmissionHandling: 'external',
  }), /layered materials with unsupported material extension.*KHR_materials_transmission/);
});

test('layered sheen-only material keeps omitted dielectric and clearcoat defaults', () => {
  const source = parseGLB(buildGltfPbrTextureGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json);
  document.extensionsUsed = [KHR_MATERIALS_SHEEN];
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  material.extensions = { [KHR_MATERIALS_SHEEN]: { sheenColorFactor: [1, 0, 0], sheenRoughnessFactor: 0.5 } };
  const scene = parseStaticSceneGLB(rebuildGlb(document, source.bin), undefined, layeredOptions);
  const prepared = prepareStaticRendererLayeredMaterials(scene, document);
  const expected = createDefaultStaticRendererLayeredMaterialValues();
  expected.set([1, 0, 0, 0.5], 52);
  assert.deepEqual(prepared.materials.get(0), expected);
  assert.equal(prepared.specularMaterials.size, 0);
  assert.equal(prepared.clearcoatMaterials.size, 0);
  assert.equal(expected[4], Math.fround(0.04));
  assert.deepEqual([...expected.slice(8, 16)], [1, 0, 0, 0, 0, 1, 0, 0]);
  assert.deepEqual([...expected.slice(24, 28)], [0, 0, 1, 0]);
});

test('external anisotropy validates a static tangent frame and packs a linear UV0 texture', () => {
  const source = parseGLB(createViewerAttributeAwareTangentLodFixtureGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json);
  document.extensionsUsed = [KHR_MATERIALS_ANISOTROPY, KHR_TEXTURE_TRANSFORM];
  document.extensionsRequired = document.extensionsUsed;
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  const payload: Record<string, unknown> = {
    anisotropyStrength: 0.625,
    anisotropyRotation: Math.PI / 2,
    anisotropyTexture: {
      index: 0,
      texCoord: 1,
      extensions: { [KHR_TEXTURE_TRANSFORM]: { texCoord: 0, offset: [0.125, 0.25], scale: [2, 0.5] } },
    },
  };
  material.extensions = { [KHR_MATERIALS_ANISOTROPY]: payload };
  const options = { textureHandling: 'external', anisotropyHandling: 'external' } as const;
  const parse = () => parseStaticSceneGLB(rebuildGlb(document, source.bin!), undefined, options);
  assert.throws(() => parseStaticSceneGLB(rebuildGlb(document, source.bin!), undefined, { textureHandling: 'external' }),
    /Unsupported required glTF extension.*KHR_materials_anisotropy/);
  const scene = parse();
  assert.equal(resolveGltfMaterialDescriptors(document, 1, options).materials.length, 1);
  const materialRow = prepareStaticRendererAnisotropyMaterials(scene, document).get(0)!;
  assert.equal(materialRow.textureIndex, 0);
  assert.deepEqual(materialRow.values, new Float32Array([
    0.625, Math.cos(Math.PI / 2), 1, 1,
    2, -0, 0.125, 0,
    0, 0.5, 0.25, 0,
  ]));

  const hideMeshes = { ...scene, scene: { ...scene.scene, meshInstances: [] } };
  assert.equal(prepareStaticRendererAnisotropyMaterials(hideMeshes, document).size, 0);
  const omitAttribute = (attribute: string) => ({ ...scene, primitives: scene.primitives.map((primitive) => ({
    ...primitive, attributes: { ...primitive.attributes, [attribute]: undefined },
  })) });
  assert.throws(() => prepareStaticRendererAnisotropyMaterials(omitAttribute('TANGENT'), document), /authored FLOAT.*TANGENT/);
  assert.throws(() => prepareStaticRendererAnisotropyMaterials(omitAttribute('TEXCOORD_0'), document), /needs TEXCOORD_0/);

  material.doubleSided = true;
  assert.throws(() => prepareStaticRendererAnisotropyMaterials(parse(), document), /single-sided OPAQUE/);
  material.doubleSided = false;
  payload.anisotropyStrength = 1.5;
  assert.throws(parse, /anisotropyStrength.*between 0 and 1/);
  payload.anisotropyStrength = 0.625;
  payload.anisotropyTexture = { index: 0, texCoord: 1 };
  assert.throws(parse, /anisotropyTexture supports only TEXCOORD_0/);

  delete payload.anisotropyTexture;
  (material.extensions as Record<string, unknown>)[KHR_MATERIALS_IOR] = { ior: 2 };
  assert.throws(parse, /anisotropy with unsupported material extension.*KHR_materials_ior/);
  delete (material.extensions as Record<string, unknown>)[KHR_MATERIALS_IOR];
  const factorOnly = prepareStaticRendererAnisotropyMaterials(parse(), document).get(0)!;
  assert.equal(factorOnly.textureIndex, null);
  assert.deepEqual(factorOnly.values.slice(3), new Float32Array([0, 1, 0, 0, 0, 0, 1, 0, 0]));
});

test('external iridescence packs independent UV0 rows and preserves reversed thickness endpoints', () => {
  const source = parseGLB(buildGltfPbrTextureGlb({ includeOcclusion: false }));
  assert.ok(source.bin);
  const document = structuredClone(source.json);
  document.extensionsUsed = [KHR_MATERIALS_IRIDESCENCE, KHR_MATERIALS_ANISOTROPY, KHR_TEXTURE_TRANSFORM];
  document.extensionsRequired = document.extensionsUsed;
  document.textures = [{ source: 0 }, { source: 1 }];
  const materials = document.materials as Array<Record<string, unknown>>;
  const payload: Record<string, unknown> = {
    iridescenceFactor: 0.75,
    iridescenceIor: 1.5,
    iridescenceThicknessMinimum: 500,
    iridescenceThicknessMaximum: 80,
    iridescenceTexture: { index: 0, extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [0.125, 0], scale: [2, 1] } } },
    iridescenceThicknessTexture: { index: 1, extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [0.25, 0.5], scale: [3, 1] } } },
  };
  materials[0]!.extensions = { [KHR_MATERIALS_IRIDESCENCE]: payload };
  materials.push({ extensions: { [KHR_MATERIALS_ANISOTROPY]: {} } });
  const options = { textureHandling: 'external', anisotropyHandling: 'external' } as const;
  const iridescenceOptions = { ...options, iridescenceHandling: 'external' } as const;
  const bytes = () => rebuildGlb(document, source.bin!);
  const parse = () => parseStaticSceneGLB(bytes(), undefined, iridescenceOptions);
  assert.throws(() => parseStaticSceneGLB(bytes(), undefined, options), /Unsupported required glTF extension.*KHR_materials_iridescence/);
  assert.equal(resolveGltfMaterialDescriptors(document, 2, iridescenceOptions).materials.length, 2);
  const scene = parse();
  const rows = prepareStaticRendererIridescenceMaterials(scene, document);
  assert.deepEqual([...rows.keys()], [0]);
  const row = rows.get(0)!;
  assert.deepEqual([row.factorTextureIndex, row.thicknessTextureIndex], [0, 1]);
  assert.deepEqual(row.values, new Float32Array([
    0.75, 1.5, 500, 80,
    2, -0, 0.125, 0, 0, 1, 0, 0,
    3, -0, 0.25, 0, 0, 1, 0.5, 0,
  ]));
  const noUv = { ...scene, primitives: scene.primitives.map((primitive) => ({
    ...primitive, attributes: { ...primitive.attributes, TEXCOORD_0: undefined },
  })) };
  assert.throws(() => prepareStaticRendererIridescenceMaterials(noUv, document), /needs TEXCOORD_0/);

  payload.iridescenceIor = 0.9;
  assert.throws(parse, /iridescenceIor.*at least 1/);
  payload.iridescenceIor = 1.5;
  payload.iridescenceThicknessTexture = { index: 2 };
  assert.throws(parse, /iridescenceThicknessTexture.*references missing texture/);

  materials[0]!.extensions = { [KHR_MATERIALS_IRIDESCENCE]: {}, [KHR_MATERIALS_ANISOTROPY]: {} };
  assert.throws(parse, /combines.*unsupported material extension/);
  materials[0]!.extensions = { [KHR_MATERIALS_IRIDESCENCE]: {} };
  const defaults = prepareStaticRendererIridescenceMaterials(parse(), document).get(0)!;
  assert.deepEqual([defaults.factorTextureIndex, defaults.thicknessTextureIndex], [null, null]);
  assert.deepEqual(defaults.values, new Float32Array([
    0, 1.3, 100, 400,
    1, 0, 0, 0, 0, 1, 0, 0,
    1, 0, 0, 0, 0, 1, 0, 0,
  ]));
});

test('roughness budget counts unique linear uploads and shares alpha from sheen color uploads', () => {
  const row = (colorTextureIndex: number | null, roughnessTextureIndex: number | null): StaticRendererSheenMaterial => ({
    values: new Float32Array(4), colorTextureIndex, roughnessTextureIndex,
  });
  const rows = new Map([[0, row(0, 1)], [1, row(1, 2)], [2, row(null, 2)]]);
  const resolution: GltfMaterialImageResolution = {
    images: new Map(),
    textures: Array.from({ length: 3 }, (_, index) => ({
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
  assert.equal(estimateStaticRendererSheenRoughnessTextures(rows, resolution, 32), 32);
  assert.throws(() => estimateStaticRendererSheenRoughnessTextures(rows, resolution, 31), /scene texture budget/);
});

test('unsupported animated scenes are not silently accepted', async () => {
  const fixture = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const glb = parseGLB(fixture);
  assert.ok(glb.bin);
  const document = structuredClone(glb.json);
  document.animations = [{}];
  assert.throws(() => parseStaticSceneGLB(rebuildGlb(document, glb.bin)), /animations are unsupported/);
});

test('validates asset.version and asset.minVersion using the static importer error type', async () => {
  const fixture = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const source = parseGLB(fixture);
  assert.ok(source.bin);
  const parseWithAsset = (asset: Record<string, unknown> | undefined) => {
    const document = structuredClone(source.json);
    if (asset === undefined) delete document.asset;
    else document.asset = asset;
    return parseStaticSceneGLB(rebuildGlb(document, source.bin!));
  };

  for (const asset of [{ version: '2.0' }, { version: '2.0', minVersion: '2.0' }, { version: '2.0', minVersion: '1.0' }]) {
    assert.equal(parseWithAsset(asset).primitives.length, 1);
  }

  for (const asset of [
    undefined,
    {},
    { version: 2 },
    { version: '2.0.0' },
    { version: '2.0', minVersion: 2 },
    { version: '2.0', minVersion: '2.0.0' },
    { version: '2.0', minVersion: '2.1' },
    { version: '2.1', minVersion: '2.0' },
  ]) {
    assert.throws(() => parseWithAsset(asset), StaticMeshError);
  }
});
