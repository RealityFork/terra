import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import {
  GltfIorSpecularError,
  TERRA_GLTF_IOR_SPECULAR_ABI_BYTES,
  TERRA_GLTF_IOR_SPECULAR_ABI_ID,
  assertTerraGltfIorSpecularContext,
  evaluateTerraGltfIorSpecularWeights,
  resolveGltfIorSpecularMaterialDescriptors,
  prepareTerraGltfIorSpecularMaterial,
} from '../src/terra/gltf/materials/gltf-ior-specular-pbr.ts';
import {
  TERRA_IOR_SPECULAR_FIXTURE_CASES,
  createGltfIorSpecularFixtureGlb,
} from './terra-gltf-ior-specular-fixture.ts';

function sourceDocument(): Record<string, unknown> {
  return parseGLB(createGltfIorSpecularFixtureGlb()).json as Record<string, unknown>;
}

test('real GLB resolves combined IOR/specular defaults and Khronos F0/F90', () => {
  const parsed = parseGLB(createGltfIorSpecularFixtureGlb());
  assert.ok(parsed.bin, 'fixture is a real GLB with geometry');
  const document = parsed.json as Record<string, unknown>;
  const descriptors = resolveGltfIorSpecularMaterialDescriptors(document);
  assert.equal(descriptors.materials.length, TERRA_IOR_SPECULAR_FIXTURE_CASES.length);
  assert.equal(descriptors.defaultMaterial.sourceIndex, null);

  for (let index = 0; index < descriptors.materials.length; index += 1) {
    const descriptor = descriptors.materials[index]!;
    const row = TERRA_IOR_SPECULAR_FIXTURE_CASES[index]!;
    const iorF0 = row.ior === 0 ? 1 : Math.fround(((row.ior - 1) / (row.ior + 1)) ** 2);
    const expectedF0 = row.specularColorFactor.map((channel) =>
      Math.fround(Math.min(Math.fround(iorF0 * Math.fround(channel)), 1) * Math.fround(row.specularFactor)));
    assert.deepEqual(descriptor.dielectricF0, expectedF0);
    assert.equal(descriptor.dielectricF90, Math.fround(row.specularFactor));
    assert.equal(descriptor.ior.specularGlossinessCompatibility, row.ior === 0);
  }

  assert.deepEqual(descriptors.materials[0]!.dielectricF0, [Math.fround(0.04), Math.fround(0.04), Math.fround(0.04)]);
  assert.deepEqual(descriptors.materials[2]!.dielectricF0, [Math.fround(0.3), Math.fround(0.3), Math.fround(0.3)]);
  assert.equal(descriptors.materials[2]!.dielectricF90, Math.fround(0.3));
});

test('combined Fresnel applies specular once and leaves the metallic branch unchanged', () => {
  const document = sourceDocument();
  const descriptors = resolveGltfIorSpecularMaterialDescriptors(document);
  const zeroStrength = descriptors.materials[3]!;
  const fullMetal = evaluateTerraGltfIorSpecularWeights(
    zeroStrength,
    0.37,
    1,
    [0.2, 0.6, 0.9],
  );
  assert.deepEqual(fullMetal.dielectricFresnel, [0, 0, 0]);
  assert.deepEqual(fullMetal.metallicFresnel, [Math.fround(0.2 + 0.8 * 0.37), Math.fround(0.6 + 0.4 * 0.37), Math.fround(0.9 + 0.1 * 0.37)]);
  assert.deepEqual(fullMetal.combinedFresnel, fullMetal.metallicFresnel);
  assert.equal(fullMetal.dielectricDiffuseWeight, 0);

  const compatibility = evaluateTerraGltfIorSpecularWeights(descriptors.materials[2]!, 0.99, 0, [0.8, 0.5, 0.2]);
  assert.deepEqual(compatibility.dielectricFresnel, [Math.fround(0.3), Math.fround(0.3), Math.fround(0.3)], 'IOR=0 F0=F90=specular factor, not factor squared');
  assert.ok(Math.abs(compatibility.dielectricDiffuseWeight - 0.7) < 1e-6);

  const metalFactors = [0, 0.4, 1].map((specularFactor) => {
    const synthetic = {
      dielectricF0: [0.02, 0.03, 0.04] as const,
      dielectricF90: specularFactor,
    };
    return evaluateTerraGltfIorSpecularWeights(synthetic, 0.6, 1, [0.17, 0.42, 0.83]).metallicFresnel;
  });
  assert.deepEqual(metalFactors[0], metalFactors[1]);
  assert.deepEqual(metalFactors[1], metalFactors[2]);
});

test('standalone 176-byte material ABI packs precombined F0 and F90 after the 160-byte prefix', () => {
  const document = sourceDocument();
  const base = Float32Array.from({ length: 40 }, (_unused, index) => index / 40);
  const prepared = prepareTerraGltfIorSpecularMaterial(document, 1, base);
  assert.equal(prepared.abi, TERRA_GLTF_IOR_SPECULAR_ABI_ID);
  assert.equal(prepared.byteLength, TERRA_GLTF_IOR_SPECULAR_ABI_BYTES);
  assert.equal(prepared.values.byteLength, TERRA_GLTF_IOR_SPECULAR_ABI_BYTES);
  assert.deepEqual(Array.from(prepared.values.subarray(0, 40)), Array.from(base));
  assert.deepEqual(Array.from(prepared.values.subarray(40, 44)), [
    ...prepared.descriptor.dielectricF0,
    prepared.descriptor.dielectricF90,
  ]);
  assert.notEqual(prepared.values.buffer, base.buffer, 'prepared ABI owns a copied prefix');
});

test('fail-closed context rejects paths outside direct factor-only OPAQUE subset', () => {
  const supported = {
    alphaMode: 'OPAQUE' as const,
    renderPath: 'direct' as const,
    hasMaterialTextures: false,
    hasOtherMaterialExtensions: false,
    doubleSided: false,
    deformed: false,
  };
  assert.doesNotThrow(() => assertTerraGltfIorSpecularContext(supported));
  for (const invalid of [
    { ...supported, alphaMode: 'MASK' },
    { ...supported, alphaMode: 'BLEND' },
    { ...supported, renderPath: 'ibl' },
    { ...supported, renderPath: 'shadow' },
    { ...supported, renderPath: 'cluster' },
    { ...supported, hasMaterialTextures: true },
    { ...supported, hasOtherMaterialExtensions: true },
    { ...supported, doubleSided: true },
    { ...supported, deformed: true },
  ]) {
    assert.throws(() => assertTerraGltfIorSpecularContext(invalid as typeof supported), GltfIorSpecularError);
  }
});

test('rejects malformed declarations, unsupported combinations, and textures', () => {
  const cases: Array<(document: Record<string, unknown>) => void> = [
    (document) => {
      document.extensionsRequired = ['KHR_materials_transmission'];
      document.extensionsUsed = ['KHR_materials_transmission'];
    },
    (document) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      const extensions = materials[0]!.extensions as Record<string, unknown>;
      extensions.KHR_materials_unlit = {};
    },
    (document) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      materials[0]!.alphaMode = 'BLEND';
    },
    (document) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      materials[0]!.doubleSided = true;
    },
    (document) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      materials[0]!.pbrMetallicRoughness = { baseColorTexture: { index: 0 } };
    },
    (document) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      const extensions = materials[0]!.extensions as Record<string, Record<string, unknown>>;
      extensions[KHR_MATERIALS_IOR]!.ior = 0.9;
    },
  ];
  for (const mutate of cases) {
    const document = sourceDocument();
    mutate(document);
    assert.throws(() => resolveGltfIorSpecularMaterialDescriptors(document), /must be|unsupported|requires|rejects|combines/);
  }
  assert.ok(KHR_MATERIALS_SPECULAR);
});

test('implicit and omitted extension values use glTF IOR/specular defaults at Fresnel endpoints', () => {
  const descriptors = resolveGltfIorSpecularMaterialDescriptors({ materials: [{}] });
  const material = descriptors.materials[0]!;
  assert.equal(material.ior.ior, 1.5);
  assert.deepEqual(material.dielectricF0, [Math.fround(0.04), Math.fround(0.04), Math.fround(0.04)]);
  assert.equal(material.dielectricF90, 1);
  assert.equal(descriptors.defaultMaterial.ior.ior, 1.5);
  assert.deepEqual(descriptors.defaultMaterial.dielectricF0, [Math.fround(0.04), Math.fround(0.04), Math.fround(0.04)]);
  assert.equal(descriptors.defaultMaterial.dielectricF90, 1);

  const normal = evaluateTerraGltfIorSpecularWeights(material, 0, 0, [0.4, 0.5, 0.6]);
  assert.deepEqual(normal.dielectricFresnel, material.dielectricF0);
  assert.equal(normal.dielectricDiffuseWeight, Math.fround(0.96));
  const grazing = evaluateTerraGltfIorSpecularWeights(material, 1, 0, [0.4, 0.5, 0.6]);
  assert.deepEqual(grazing.dielectricFresnel, [1, 1, 1]);
  assert.equal(grazing.dielectricDiffuseWeight, 0);
  const metal = evaluateTerraGltfIorSpecularWeights(material, 0.6, 1, [0.4, 0.5, 0.6]);
  assert.equal(metal.dielectricDiffuseWeight, 0);
  assert.deepEqual(metal.combinedFresnel, metal.metallicFresnel);
});
