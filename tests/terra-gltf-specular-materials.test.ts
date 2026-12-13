import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  GltfSpecularMaterialError,
  KHR_MATERIALS_SPECULAR,
  resolveGltfSpecularMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import {
  TERRA_GLTF_SPECULAR_WGSL,
  evaluateTerraGltfSpecularDescriptor,
  evaluateTerraGltfSpecularWeights,
} from '../src/terra/gltf/materials/gltf-specular.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(bin.length);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

const materialCases = [
  { name: 'defaults', payload: {} },
  { name: 'zero-strength', payload: { specularFactor: 0, specularColorFactor: [9, 3, 1] } },
  { name: 'colored-and-above-one', payload: { specularFactor: 0.5, specularColorFactor: [2, 0.5, 50] } },
  { name: 'clamped-f0', payload: { specularFactor: 1, specularColorFactor: [3.4028234663852886e38, 1, 0] } },
] as const;

export function createGltfSpecularGpuFixtureGlb(): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('Specular fixture base GLB must have a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  document.extensionsUsed = [KHR_MATERIALS_SPECULAR];
  document.extensionsRequired = [KHR_MATERIALS_SPECULAR];
  document.materials = materialCases.map(({ name, payload }) => ({
    name: 'Specular GPU ' + name,
    extensions: { [KHR_MATERIALS_SPECULAR]: payload },
  }));
  return packGlb(document, parsed.bin);
}

function readFixtureDocument(): Record<string, unknown> {
  return parseGLB(createGltfSpecularGpuFixtureGlb()).json as Record<string, unknown>;
}

test('parses real GLB factor-only KHR_materials_specular values and glTF defaults', () => {
  const document = readFixtureDocument();
  const resolved = resolveGltfSpecularMaterialDescriptors(document);
  assert.equal(resolved.materials.length, 4);
  assert.deepEqual(resolved.materials.map((entry) => [entry.specularFactor, ...entry.specularColorFactor]), [
    [1, 1, 1, 1],
    [0, 9, 3, 1],
    [0.5, 2, 0.5, 50],
    [1, Math.fround(3.4028234663852886e38), 1, 0],
  ]);
  assert.deepEqual(resolved.defaultMaterial, {
    sourceIndex: null,
    specularFactor: 1,
    specularColorFactor: [1, 1, 1],
  });
});

test('implements Khronos F0/F90 and dielectric diffuse-energy semantics; metals stay unaffected', () => {
  const doc = readFixtureDocument();
  const descriptors = resolveGltfSpecularMaterialDescriptors(doc);
  const defaults = evaluateTerraGltfSpecularDescriptor(descriptors.materials[0]!, 0, 0, [0.7, 0.4, 0.2]);
  assert.deepEqual(defaults.dielectricF0, [Math.fround(0.04), Math.fround(0.04), Math.fround(0.04)]);
  assert.deepEqual(defaults.dielectricFresnel, defaults.dielectricF0);
  assert.equal(defaults.dielectricDiffuseWeight, Math.fround(0.96));

  const colored = evaluateTerraGltfSpecularDescriptor(descriptors.materials[2]!, 0.5, 0, [0.8, 0.4, 0.1]);
  assert.deepEqual(colored.dielectricF0, [Math.fround(0.04), Math.fround(0.01), Math.fround(0.5)]);
  assert.deepEqual(colored.dielectricF90, [0.5, 0.5, 0.5]);
  assert.deepEqual(colored.dielectricFresnel, [Math.fround(0.27), Math.fround(0.255), Math.fround(0.5)]);
  assert.equal(colored.dielectricDiffuseWeight, 0.5);

  const zero = evaluateTerraGltfSpecularDescriptor(descriptors.materials[1]!, 0.7, 0, [0.8, 0.4, 0.1]);
  assert.deepEqual(zero.dielectricFresnel, [0, 0, 0]);
  assert.equal(zero.dielectricDiffuseWeight, 1);

  const metalChanged = evaluateTerraGltfSpecularWeights({
    specularFactor: 0,
    specularColorFactor: [0, 20, 1],
    fresnelWeight: 0.3,
    metallic: 1,
    baseColor: [0.8, 0.4, 0.1],
  });
  assert.deepEqual(metalChanged.metallicFresnel, [Math.fround(0.8), Math.fround(0.4), Math.fround(0.1)]);
  assert.deepEqual(metalChanged.combinedFresnel, metalChanged.metallicFresnel);
  assert.equal(metalChanged.dielectricDiffuseWeight, 0);

  assert.match(TERRA_GLTF_SPECULAR_WGSL, /min\(vec3<f32>\(0\.04\) \* specularColorFactor, vec3<f32>\(1\.0\)\)/);
  assert.match(TERRA_GLTF_SPECULAR_WGSL, /1\.0 - maxFresnel/);
});

test('rejects textures, unsupported material combinations, malformed factors and unknown required extensions', () => {
  const cases = [
    { document: { ...readFixtureDocument(), materials: [{ extensions: { [KHR_MATERIALS_SPECULAR]: { specularTexture: { index: 0 } } } }], textures: [{}], extensionsUsed: [KHR_MATERIALS_SPECULAR] }, pattern: /textures are unsupported/ },
    { document: { ...readFixtureDocument(), materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } }, extensions: { [KHR_MATERIALS_SPECULAR]: {} } }] }, pattern: /core material textures/ },
    { document: { ...readFixtureDocument(), materials: [{ extensions: { [KHR_MATERIALS_SPECULAR]: {}, KHR_materials_ior: {} } }] }, pattern: /cannot be combined/ },
    { document: { ...readFixtureDocument(), materials: [{ alphaMode: 'BLEND', extensions: { [KHR_MATERIALS_SPECULAR]: {} } }] }, pattern: /OPAQUE/ },
    { document: { ...readFixtureDocument(), materials: [{ doubleSided: true, extensions: { [KHR_MATERIALS_SPECULAR]: {} } }] }, pattern: /double-sided/ },
    { document: { ...readFixtureDocument(), materials: [{ extensions: { [KHR_MATERIALS_SPECULAR]: { specularFactor: 1.01 } } }] }, pattern: /specularFactor must be in/ },
    { document: { ...readFixtureDocument(), materials: [{ extensions: { [KHR_MATERIALS_SPECULAR]: { specularColorFactor: [-0.1, 1, 1] } } }] }, pattern: /non-negative/ },
    { document: { ...readFixtureDocument(), extensionsUsed: [KHR_MATERIALS_SPECULAR, 'EXT_vendor_required'], extensionsRequired: ['EXT_vendor_required'] }, pattern: /unsupported required/ },
  ];
  for (const item of cases) {
    assert.throws(() => resolveGltfSpecularMaterialDescriptors(item.document), item.pattern);
  }
  assert.throws(() => resolveGltfSpecularMaterialDescriptors({ ...readFixtureDocument(), materials: [{ extensions: { [KHR_MATERIALS_SPECULAR]: {} } }], extensionsUsed: [] }), /must also be listed in extensionsUsed/);
});

test('validates standalone numeric inputs and accepts large finite specular color factors', () => {
  assert.throws(() => evaluateTerraGltfSpecularWeights({
    specularFactor: NaN,
    specularColorFactor: [1, 1, 1],
    fresnelWeight: 0,
    metallic: 0,
    baseColor: [1, 1, 1],
  }), /specularFactor/);
  assert.throws(() => evaluateTerraGltfSpecularWeights({
    specularFactor: 1,
    specularColorFactor: [1, 1, 1],
    fresnelWeight: 0,
    metallic: 0,
    baseColor: [1, 1.2, 1],
  }), /baseColor/);
});
