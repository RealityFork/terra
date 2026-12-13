import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT, resolveGltfClearcoatMaterialDescriptors } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR, gltfDielectricF0FromIor, resolveGltfIorMaterialDescriptors } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { evaluateTerraGltfClearcoatDirect } from '../src/terra/gltf/materials/gltf-clearcoat.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';
import {
  assertTerraViewerIorClearcoatAbi,
  assertTerraViewerIorClearcoatContext,
  composeTerraViewerIorClearcoatShader,
  prepareTerraViewerIorClearcoatMaterial,
  TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES,
  TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID,
  TerraViewerIorClearcoatError,
} from '../src/terra/viewer/materials/viewer-ior-clearcoat-pbr.ts';

function actualCombinedGlb(ior: number, clearcoatFactor: number, clearcoatRoughnessFactor: number): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('fixture GLB must contain BIN');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const used = new Set(document.extensionsUsed as string[] ?? []);
  used.add(KHR_MATERIALS_IOR);
  used.add(KHR_MATERIALS_CLEARCOAT);
  document.extensionsUsed = [...used];
  document.extensionsRequired = [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT];
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  material.extensions = {
    [KHR_MATERIALS_IOR]: { ior },
    [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor, clearcoatRoughnessFactor },
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const align4 = (n: number) => Math.ceil(n / 4) * 4;
  const jsonLength = align4(json.byteLength), binLength = align4(parsed.bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total), view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength); bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true); view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(parsed.bin, binOffset + 8);
  return bytes;
}
const base160 = () => new Float32Array(40);

test('actual GLB parses both required extensions and packs independent IOR and coat factors', () => {
  for (const [ior, coat, roughness] of [[1.33, 0.7, 0.2], [2.42, 0.25, 0.8]] as const) {
    const document = parseGLB(actualCombinedGlb(ior, coat, roughness)).json;
    const packed = prepareTerraViewerIorClearcoatMaterial(document, 0, base160());
    assert.equal(packed.abi, TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID);
    assert.equal(packed.byteLength, TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES);
    assert.equal(packed.values.byteLength, 192);
    assert.equal(packed.values[40], gltfDielectricF0FromIor(ior));
    assert.equal(packed.values[44], Math.fround(coat));
    assert.equal(packed.values[45], Math.fround(roughness));
    assert.deepEqual(resolveGltfIorMaterialDescriptors(document).materials[0]?.dielectricF0, packed.values[40]);
    assert.equal(resolveGltfClearcoatMaterialDescriptors(document).materials[0]?.clearcoatFactor, coat);
  }
});

test('defaults preserve IOR 1.5 and clearcoat factor zero', () => {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const used = new Set(document.extensionsUsed as string[] ?? []);
  used.add(KHR_MATERIALS_IOR); used.add(KHR_MATERIALS_CLEARCOAT);
  document.extensionsUsed = [...used];
  const materials = document.materials as Array<Record<string, unknown>>;
  materials[0]!.extensions = { [KHR_MATERIALS_IOR]: {}, [KHR_MATERIALS_CLEARCOAT]: {} };
  const packed = prepareTerraViewerIorClearcoatMaterial(document, 0, base160());
  assert.equal(packed.ior.ior, 1.5);
  assert.equal(packed.values[40], Math.fround(0.04));
  assert.equal(packed.values[44], 0);
  assert.equal(packed.values[45], 0);
});

test('material preparation rejects clearcoat maps, extra extensions, alpha and wrong ABI', () => {
  const doc = parseGLB(actualCombinedGlb(1.5, 0.5, 0.3)).json;
  const makeDoc = () => structuredClone(doc) as { materials: Array<Record<string, any>>; textures?: unknown[] };
  const withTexture = makeDoc();
  withTexture.textures = [{}];
  withTexture.materials[0]!.extensions[KHR_MATERIALS_CLEARCOAT]!.clearcoatTexture = { index: 0 };
  assert.throws(() => prepareTerraViewerIorClearcoatMaterial(withTexture, 0, base160()), /clearcoat textures are unsupported/);
  const extra = makeDoc();
  extra.materials[0]!.extensions.KHR_materials_specular = {};
  assert.throws(() => prepareTerraViewerIorClearcoatMaterial(extra, 0, base160()), /unsupported material extensions/);
  const alpha = makeDoc(); alpha.materials[0]!.alphaMode = 'MASK';
  assert.throws(() => prepareTerraViewerIorClearcoatMaterial(alpha, 0, base160()), /OPAQUE materials only/);
  assert.throws(() => prepareTerraViewerIorClearcoatMaterial(doc, 0, new Float32Array(56)), /160-byte viewer material ABI/);
});

test('render gate and ABI reject unsupported path combinations', () => {
  const supported = {
    alphaMode: 'OPAQUE', renderPath: 'direct', lightingPath: 'single-punctual',
    punctualLightCount: 1, shadowPath: 'none', deformed: false,
    baseMaterialAbi: 'viewer-pbr-160', hasOtherMaterialExtension: false, texturePath: 'none',
  } as const;
  assert.doesNotThrow(() => assertTerraViewerIorClearcoatContext(supported));
  for (const bad of [
    { ...supported, alphaMode: 'BLEND' }, { ...supported, renderPath: 'cluster' },
    { ...supported, lightingPath: 'ibl' }, { ...supported, punctualLightCount: 2 },
    { ...supported, shadowPath: 'csm' }, { ...supported, deformed: true },
    { ...supported, baseMaterialAbi: 'viewer-normal-occlusion-224' },
    { ...supported, hasOtherMaterialExtension: true }, { ...supported, texturePath: 'maps' },
  ]) assert.throws(() => assertTerraViewerIorClearcoatContext(bad), TerraViewerIorClearcoatError);
  assert.throws(() => assertTerraViewerIorClearcoatAbi('terra.viewer.pbr.ior.direct.v1', 176), /combined material requires/);
  assert.doesNotThrow(() => assertTerraViewerIorClearcoatAbi(TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID, 192));
});

test('production WGSL keeps base IOR Fresnel separate from clearcoat F0 and applies coat attenuation', () => {
  const shader = composeTerraViewerIorClearcoatShader();
  assert.match(shader, /iorF0: vec4<f32>/);
  assert.match(shader, /clearcoatFactors: vec4<f32>/);
  assert.match(shader, /mix\(vec3<f32>\(dielectricF0\), albedo, metalness\)/);
  assert.match(shader, /terraGltfClearcoatFresnel/);
  assert.match(shader, /terraGltfClearcoatDirect\(/);
  assert.match(shader, /\(baseLayerRadiance \+ emissiveRadiance\) \* baseWeight/);
  assert.doesNotMatch(shader, /if \(diffuseSh\.controls\.x > 0\.5\)/);
});

test('CPU clearcoat oracle attenuates base and emission while retaining independent coat F0', () => {
  const base = [0.4, 0.3, 0.2] as const;
  const emission = [0.05, 0.04, 0.03] as const;
  const common = {
    baseLayerRadiance: base, emissiveRadiance: emission,
    incidentRadiance: [5, 4, 3] as const, clearcoatFactor: 1,
    clearcoatRoughnessFactor: 0.25, clearcoatNormal: [0, 0, 1] as const,
    viewDirection: [0, 0, 1] as const, lightDirection: [0.2, 0, 1] as const,
  };
  const result = evaluateTerraGltfClearcoatDirect(common);
  const expectedLayerWeight = 0.04;
  assert.ok(Math.abs(result.layerWeight - expectedLayerWeight) < 1e-12);
  assert.ok(result.radiance[0] > (base[0] + emission[0]) * (1 - result.layerWeight));
  for (const ior of [1.33, 2.42]) {
    const f0 = gltfDielectricF0FromIor(ior);
    const baseDirect = f0 * 0.7 + (1 - 0.7) * 0.1;
    assert.notEqual(baseDirect, gltfDielectricF0FromIor(1.5) * 0.7 + (1 - 0.7) * 0.1);
    assert.equal(result.layerWeight, expectedLayerWeight);
  }
});
