import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  KHR_MATERIALS_IOR,
  gltfDielectricF0FromIor,
} from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';
import {
  assertTerraViewerIorPbrAbi,
  assertTerraViewerIorPbrContext,
  composeTerraViewerIorPbrShader,
  prepareTerraViewerIorPbrMaterial,
  TerraViewerIorPbrError,
  TERRA_VIEWER_IOR_ABI_BYTES,
  TERRA_VIEWER_IOR_PBR_ABI_ID,
} from '../src/terra/viewer/materials/viewer-ior-pbr.ts';

function align4(value: number): number { return Math.ceil(value / 4) * 4; }
function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength), binLength = align4(bin.byteLength);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength); bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true); view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}
function actualIorGlb(ior: number, otherExtension?: string): Uint8Array {
  const source = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!source.bin) throw new Error('fixture must have embedded geometry BIN');
  const document = structuredClone(source.json) as Record<string, unknown>;
  const used = new Set(document.extensionsUsed as string[] ?? []);
  used.add(KHR_MATERIALS_IOR);
  document.extensionsUsed = Array.from(used);
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  const extensions = { ...material.extensions as Record<string, unknown> | undefined, [KHR_MATERIALS_IOR]: { ior } };
  if (otherExtension) extensions[otherExtension] = {};
  material.extensions = extensions;
  return packGlb(document, source.bin);
}
const base160 = () => new Float32Array(40);

test('actual GLB IOR values pack into the distinct 176-byte ABI with default and dielectric F0', () => {
  for (const ior of [1, 1.33, 1.5, 2.42, 0, 1e200]) {
    const parsed = parseGLB(actualIorGlb(ior));
    const material = prepareTerraViewerIorPbrMaterial(parsed.json, 0, base160());
    assert.equal(material.abi, TERRA_VIEWER_IOR_PBR_ABI_ID);
    assert.equal(material.byteLength, TERRA_VIEWER_IOR_ABI_BYTES);
    assert.equal(material.values.byteLength, 176);
    assert.equal(material.ior.ior, ior);
    assert.equal(material.values[40], gltfDielectricF0FromIor(ior));
    assert.equal(material.values[41], ior === 0 ? 1 : 0);
  }
  const defaultDoc = parseGLB(actualIorGlb(1.5)).json;
  assert.equal(prepareTerraViewerIorPbrMaterial(defaultDoc, 0, base160()).values[40], Math.fround(0.04));
});

test('materials without the IOR extension retain the metallic-roughness default F0', () => {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  const packed = prepareTerraViewerIorPbrMaterial(parsed.json, 0, base160());
  assert.equal(packed.ior.ior, 1.5);
  assert.equal(packed.ior.dielectricF0, Math.fround(0.04));
  assert.equal(packed.values[40], Math.fround(0.04));
});

test('factor-only path rejects wrong ABI, alpha modes and incompatible material extensions', () => {
  const doc = parseGLB(actualIorGlb(1.33)).json;
  assert.throws(() => prepareTerraViewerIorPbrMaterial(doc, 0, new Float32Array(56)), /160-byte viewer material ABI/);
  for (const name of ['KHR_materials_unlit', 'KHR_materials_clearcoat', 'KHR_materials_specular', 'KHR_materials_transmission']) {
    const parsed = parseGLB(actualIorGlb(1.33, name));
    assert.throws(() => prepareTerraViewerIorPbrMaterial(parsed.json, 0, base160()), /rejects other material extensions/);
  }
  const mask = structuredClone(doc) as { materials: Array<Record<string, unknown>> };
  mask.materials[0]!.alphaMode = 'MASK';
  assert.throws(() => prepareTerraViewerIorPbrMaterial(mask, 0, base160()), /OPAQUE materials only/);
  const badIndex = structuredClone(doc) as { materials: Array<Record<string, unknown>> };
  assert.throws(() => prepareTerraViewerIorPbrMaterial(badIndex, 8, base160()), /existing material/);
});

test('mode gate and ABI identity prevent accidental baseline or UV1 pairing', () => {
  const supported = {
    alphaMode: 'OPAQUE', renderPath: 'direct', lightingPath: 'single-punctual',
    punctualLightCount: 1, shadowPath: 'none', deformed: false,
    baseMaterialAbi: 'viewer-pbr-160', hasOtherMaterialExtension: false,
  } as const;
  assert.doesNotThrow(() => assertTerraViewerIorPbrContext(supported));
  const unsupported = [
    { ...supported, alphaMode: 'BLEND' },
    { ...supported, renderPath: 'hiz' },
    { ...supported, lightingPath: 'ibl' },
    { ...supported, punctualLightCount: 2 },
    { ...supported, shadowPath: 'directional' },
    { ...supported, deformed: true },
    { ...supported, baseMaterialAbi: 'viewer-normal-occlusion-224' },
    { ...supported, hasOtherMaterialExtension: true },
  ] as const;
  for (const context of unsupported) {
    assert.throws(() => assertTerraViewerIorPbrContext(context), TerraViewerIorPbrError);
  }
  assert.throws(() => assertTerraViewerIorPbrAbi('terra.viewer.pbr.baseline.v1', 160), /requires terra.viewer.pbr.ior.direct.v1/);
  assert.doesNotThrow(() => assertTerraViewerIorPbrAbi(TERRA_VIEWER_IOR_PBR_ABI_ID, 176));
});

test('production shader takes dielectric F0 per material and preserves metallic Fresnel mix', () => {
  const shader = composeTerraViewerIorPbrShader();
  assert.match(shader, /iorF0: vec4<f32>/);
  assert.match(shader, /dielectricF0: f32/);
  assert.match(shader, /mix\(vec3<f32>\(dielectricF0\), albedo, metalness\)/);
  assert.match(shader, /material\.iorF0\.x/);
  assert.doesNotMatch(shader, /if \(diffuseSh\.controls\.x > 0\.5\)/);
  assert.doesNotMatch(shader, /mix\(vec3<f32>\(0\.04\), albedo, metalness\)/);
  for (const ior of [1, 1.33, 1.5, 2.42]) {
    const f0 = gltfDielectricF0FromIor(ior);
    const metallic = 0.37, base = 0.62;
    const mixedF0 = f0 * (1 - metallic) + base * metallic;
    assert.ok(mixedF0 >= f0 && mixedF0 <= base);
  }
});
