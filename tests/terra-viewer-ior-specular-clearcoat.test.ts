import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  KHR_MATERIALS_CLEARCOAT,
} from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import {
  TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES,
  TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID,
  assertTerraViewerIorSpecularClearcoatAbi,
  composeTerraViewerIorSpecularClearcoatShader,
  evaluateTerraViewerIorSpecularClearcoatLayers,
  evaluateTerraGltfIorSpecularWeights,
  prepareTerraViewerIorSpecularClearcoatMaterial,
  resolveTerraViewerIorSpecularClearcoatDescriptors,
} from '../src/terra/viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';
import {
  prepareTerraGltfIorSpecularMaterial,
} from '../src/terra/gltf/materials/gltf-ior-specular-pbr.ts';
import {
  prepareTerraViewerIorClearcoatMaterial,
} from '../src/terra/viewer/materials/viewer-ior-clearcoat-pbr.ts';
import {
  createGltfIorSpecularClearcoatFixtureGlb,
} from './terra-viewer-ior-specular-clearcoat-fixture.ts';

function document(options = {}) {
  return parseGLB(createGltfIorSpecularClearcoatFixtureGlb(options)).json as Record<string, unknown>;
}

function base160(): Float32Array {
  return Float32Array.from({ length: 40 }, (_unused, index) => index / 40);
}

function expectedF0(ior: number, factor: number, color: readonly number[]): number[] {
  const ratio = (ior - 1) / (ior + 1);
  const iorF0 = Math.fround(ratio * ratio);
  return color.map((channel) =>
    Math.fround(Math.min(Math.fround(iorF0 * Math.fround(channel)), 1) * Math.fround(factor)));
}

test('actual GLB parses all required extensions and packs the experimental 208-byte material ABI', () => {
  const glb = createGltfIorSpecularClearcoatFixtureGlb({
    ior: 1.8,
    specularFactor: 0.6,
    specularColorFactor: [1.5, 0.35, 2.25],
    clearcoatFactor: 0.72,
    clearcoatRoughnessFactor: 0.28,
  });
  const parsed = parseGLB(glb);
  assert.ok(parsed.bin);
  const raw = parsed.json as Record<string, unknown>;
  assert.deepEqual(raw.extensionsUsed, [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT]);
  assert.deepEqual(raw.extensionsRequired, [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT]);

  const sets = resolveTerraViewerIorSpecularClearcoatDescriptors(raw);
  const prepared = prepareTerraViewerIorSpecularClearcoatMaterial(raw, 0, base160());
  assert.equal(prepared.abi, TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID);
  assert.equal(prepared.byteLength, TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES);
  assert.equal(prepared.values.byteLength, 208);
  assert.deepEqual(Array.from(prepared.values.subarray(0, 40)), Array.from(base160()));
  assert.deepEqual(Array.from(prepared.values.subarray(40, 44)), [
    ...expectedF0(1.8, 0.6, [1.5, 0.35, 2.25]),
    Math.fround(0.6),
  ]);
  assert.equal(prepared.values[44], Math.fround((1.8 - 1) ** 2 / (1.8 + 1) ** 2));
  assert.equal(prepared.values[45], 0);
  assert.equal(prepared.values[48], Math.fround(0.72));
  assert.equal(prepared.values[49], Math.fround(0.28));
  assert.equal(sets.specular.materials[0]!.dielectricF90, Math.fround(0.6));
  assert.equal(sets.clearcoat.materials[0]!.clearcoatFactor, 0.72);
  assert.doesNotThrow(() => assertTerraViewerIorSpecularClearcoatAbi(prepared.abi, prepared.byteLength));
  assert.throws(() => assertTerraViewerIorSpecularClearcoatAbi('terra.viewer.pbr.ior-clearcoat.direct.v1', 192), /208 bytes/);
});

test('actual GLB with separate IOR/specular and IOR/clearcoat materials keeps factors on their source indices', () => {
  const parsed = parseGLB(createGltfIorSpecularClearcoatFixtureGlb({ separateMaterials: true }));
  const raw = parsed.json as Record<string, unknown>;
  const meshes = raw.meshes as Array<{ primitives: Array<{ material?: number }> }>;
  assert.deepEqual(meshes[0]!.primitives.map((primitive) => primitive.material), [0, 1]);
  assert.deepEqual(raw.extensionsRequired, [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT]);

  const sets = resolveTerraViewerIorSpecularClearcoatDescriptors(raw);
  const specMaterial = sets.specular.materials[0]!;
  const coatMaterial = sets.clearcoat.materials[1]!;
  assert.equal(specMaterial.sourceIndex, 0);
  assert.deepEqual(specMaterial.dielectricF0, expectedF0(1.8, 0.6, [1.5, 0.35, 2.25]));
  assert.equal(specMaterial.dielectricF90, Math.fround(0.6));
  assert.equal(coatMaterial.sourceIndex, 1);
  assert.equal(coatMaterial.clearcoatFactor, 0.72);
  assert.equal(sets.clearcoat.materials[0]!.clearcoatFactor, 0);
});

test('IOR/specular factor math composes with independent clearcoat energy attenuation', () => {
  const sets = resolveTerraViewerIorSpecularClearcoatDescriptors(document());
  const specular = sets.specular.materials[0]!;
  const weights = evaluateTerraGltfIorSpecularWeights(specular, 0.55, 0.2, [0.7, 0.45, 0.25]);
  assert.deepEqual(specular.dielectricF0, expectedF0(1.8, 0.6, [1.5, 0.35, 2.25]));
  assert.equal(specular.dielectricF90, Math.fround(0.6));
  assert.equal(weights.dielectricFresnel.length, 3);
  assert.ok(weights.dielectricDiffuseWeight >= 0 && weights.dielectricDiffuseWeight <= 1);

  const baseLayerRadiance = [0.42, 0.3, 0.18] as const;
  const emissiveRadiance = [0.08, 0.04, 0.02] as const;
  const input = {
    emissiveRadiance,
    incidentRadiance: [4, 3, 2] as const,
    clearcoatFactor: 0.72,
    clearcoatRoughnessFactor: 0.28,
    clearcoatNormal: [0, 0, 1] as const,
    viewDirection: [0, 0, 1] as const,
    lightDirection: [0, 0, 1] as const,
  };
  const layered = evaluateTerraViewerIorSpecularClearcoatLayers(baseLayerRadiance, input);
  const layerWeight = 0.72 * layered.fresnel;
  assert.equal(layered.layerWeight, layerWeight);
  assert.ok(layerWeight > 0 && layerWeight < 0.72);
  for (let channel = 0; channel < 3; channel += 1) {
    const expected = (baseLayerRadiance[channel]! + emissiveRadiance[channel]!) * (1 - layerWeight) +
      input.incidentRadiance[channel]! * layered.clearcoatBrdf * layerWeight;
    assert.ok(Math.abs(layered.radiance[channel]! - expected) < 1e-6);
  }

  const noCoat = evaluateTerraViewerIorSpecularClearcoatLayers(baseLayerRadiance, { ...input, clearcoatFactor: 0 });
  assert.deepEqual(noCoat.radiance, [
    baseLayerRadiance[0] + emissiveRadiance[0],
    baseLayerRadiance[1] + emissiveRadiance[1],
    baseLayerRadiance[2] + emissiveRadiance[2],
  ]);
});

test('composed WGSL preserves distinct dielectric and metallic Fresnel while adding clearcoat', () => {
  const shader = composeTerraViewerIorSpecularClearcoatShader();
  assert.match(shader, /iorSpecular: vec4<f32>/);
  assert.match(shader, /iorF0: vec4<f32>/);
  assert.match(shader, /clearcoatFactors: vec4<f32>/);
  assert.match(shader, /let dielectricFresnel = terraGltfIorSpecularFresnel/);
  assert.match(shader, /let metallicFresnel = terraGltfIorSpecularMetalFresnel/);
  assert.match(shader, /let fresnel = mix\(dielectricFresnel, metallicFresnel, metalness\)/);
  assert.match(shader, /dielectricFresnelMax/);
  assert.match(shader, /terraGltfClearcoatDirect\(/);
  assert.ok(!shader.includes('vec3<f32>(dielectricF90) - f0'),
    'dielectric F90 must not be applied to the metallic Fresnel branch');
  assert.ok(shader.includes('// Experimental Terra 208-byte IOR + specular + clearcoat material ABI.'));
});

test('unsupported triple-material modes and declarations fail closed', () => {
  for (const options of [
    { alphaMode: 'MASK' as const },
    { alphaMode: 'BLEND' as const },
    { doubleSided: true },
    { texture: true },
    { otherMaterialExtension: true },
    { unknownRequiredExtension: true },
    { omitClearcoatUsed: true },
  ]) {
    const raw = document(options);
    assert.throws(
      () => prepareTerraViewerIorSpecularClearcoatMaterial(raw, 0, base160()),
      /OPAQUE|double-sided|textures|unsupported|extensionsUsed|Unsupported|required/i,
    );
  }
});

test('the existing 176-byte and 192-byte single-feature helpers still reject a sibling extension', () => {
  const raw = document();
  const base = base160();
  assert.throws(
    () => prepareTerraGltfIorSpecularMaterial(raw as never, 0, base),
    /other material extensions|Unsupported required/i,
  );
  assert.throws(
    () => prepareTerraViewerIorClearcoatMaterial(raw as never, 0, base),
    /unsupported material extensions|Unsupported required/i,
  );
});
