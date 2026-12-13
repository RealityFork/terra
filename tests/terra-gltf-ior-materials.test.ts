import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  GltfIorMaterialError,
  KHR_MATERIALS_IOR,
  TERRA_GLTF_IOR_WGSL,
  gltfDielectricF0FromIor,
  resolveGltfIorMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-ior-materials.ts';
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

function iorGlb(ior: unknown, includeIor = true): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('shared GLB fixture must have a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const used = new Set(document.extensionsUsed as string[]);
  used.add(KHR_MATERIALS_IOR);
  document.extensionsUsed = Array.from(used);
  const materials = document.materials as Array<Record<string, unknown>>;
  const material = materials[0]!;
  material.extensions = {
    ...(material.extensions as Record<string, unknown> | undefined),
    [KHR_MATERIALS_IOR]: includeIor ? { ior } : {},
  };
  return packGlb(document, parsed.bin);
}

function parsedDocument(bytes: Uint8Array): Record<string, unknown> {
  return parseGLB(bytes).json as Record<string, unknown>;
}

test('parses IOR from a real GLB and returns the corresponding Float32 dielectric F0', () => {
  const document = parsedDocument(iorGlb(1.33));
  const descriptors = resolveGltfIorMaterialDescriptors(document);
  const material = descriptors.materials[0]!;
  assert.equal(material.sourceIndex, 0);
  assert.equal(material.ior, 1.33);
  assert.equal(material.dielectricF0, Math.fround(((1.33 - 1) / (1.33 + 1)) ** 2));
  assert.equal(material.specularGlossinessCompatibility, false);
  assert.deepEqual(descriptors.defaultMaterial, {
    sourceIndex: null,
    ior: 1.5,
    dielectricF0: Math.fround(0.04),
    specularGlossinessCompatibility: false,
  });
});

test('uses default IOR for omitted extension and omitted ior property', () => {
  const noExtension = resolveGltfIorMaterialDescriptors({
    materials: [{}],
  });
  assert.equal(noExtension.materials[0]!.ior, 1.5);
  assert.equal(noExtension.materials[0]!.dielectricF0, Math.fround(0.04));

  const omittedProperty = resolveGltfIorMaterialDescriptors(parsedDocument(iorGlb(undefined, false)));
  assert.equal(omittedProperty.materials[0]!.ior, 1.5);
  assert.equal(omittedProperty.materials[0]!.dielectricF0, Math.fround(0.04));
});

test('converts edge IOR values including zero compatibility mode and large finite IOR', () => {
  assert.equal(gltfDielectricF0FromIor(0), 1);
  assert.equal(gltfDielectricF0FromIor(1), 0);
  assert.equal(gltfDielectricF0FromIor(1.5), Math.fround(0.04));
  assert.equal(gltfDielectricF0FromIor(2.42), Math.fround(((2.42 - 1) / (2.42 + 1)) ** 2));
  assert.equal(gltfDielectricF0FromIor(1e200), 1);
  assert.equal(gltfDielectricF0FromIor(3.4028234663852886e38), 1, 'maximum finite f32 IOR remains finite and tends to full reflectance');
  const nextF32AboveOne = 1 + 2 ** -23;
  assert.ok(gltfDielectricF0FromIor(nextF32AboveOne) > 0, 'the first representable f32 above one retains nonzero F0');

  const zero = resolveGltfIorMaterialDescriptors(parsedDocument(iorGlb(0))).materials[0]!;
  assert.equal(zero.ior, 0);
  assert.equal(zero.dielectricF0, 1);
  assert.equal(zero.specularGlossinessCompatibility, true);
  assert.match(TERRA_GLTF_IOR_WGSL, /1\.0 - 2\.0 \/ \(ior \+ 1\.0\)/);
  assert.equal(TERRA_GLTF_IOR_WGSL.split('\n').length, 4, 'WGSL lines must be separated by actual newlines');
  assert.equal(TERRA_GLTF_IOR_WGSL.includes(String.fromCharCode(92) + 'n'), false, 'WGSL source must not contain literal backslash-n sequences');
});

test('rejects invalid IOR values and malformed extension payload fields', () => {
  const badValues: unknown[] = [-1, -0.001, 0.5, Infinity, NaN, null, '1.5'];
  for (const value of badValues) {
    assert.throws(
      () => resolveGltfIorMaterialDescriptors(parsedDocument(iorGlb(value))),
      GltfIorMaterialError,
    );
  }

  const unknownProperty = parsedDocument(iorGlb(1.5));
  const materials = unknownProperty.materials as Array<Record<string, unknown>>;
  const extensions = materials[0]!.extensions as Record<string, Record<string, unknown>>;
  extensions[KHR_MATERIALS_IOR]!.unexpected = true;
  assert.throws(
    () => resolveGltfIorMaterialDescriptors(unknownProperty),
    /unsupported property/,
  );

  const nestedExtension = parsedDocument(iorGlb(1.5));
  const nestedMaterials = nestedExtension.materials as Array<Record<string, unknown>>;
  const nestedMaterialExtensions = nestedMaterials[0]!.extensions as Record<string, Record<string, unknown>>;
  nestedMaterialExtensions[KHR_MATERIALS_IOR]!.extensions = { EXT_nested: {} };
  assert.throws(
    () => resolveGltfIorMaterialDescriptors(nestedExtension),
    /extensions are unsupported/,
  );
});

test('rejects the Khronos incompatible unlit and specular-glossiness combinations', () => {
  for (const incompatible of ['KHR_materials_unlit', 'KHR_materials_pbrSpecularGlossiness']) {
    const document = parsedDocument(iorGlb(1.5));
    const materials = document.materials as Array<Record<string, unknown>>;
    const extensions = materials[0]!.extensions as Record<string, unknown>;
    extensions[incompatible] = {};
    assert.throws(
      () => resolveGltfIorMaterialDescriptors(document),
      /combines KHR_materials_ior with an explicitly incompatible/,
    );
  }
});

test('validates extension declarations and rejects unknown required extensions', () => {
  const undeclared = parsedDocument(iorGlb(1.5));
  undeclared.extensionsUsed = ['KHR_texture_transform'];
  assert.throws(
    () => resolveGltfIorMaterialDescriptors(undeclared),
    /must declare it in extensionsUsed/,
  );

  const missingUsed = parsedDocument(iorGlb(1.5));
  missingUsed.extensionsUsed = [];
  assert.throws(
    () => resolveGltfIorMaterialDescriptors(missingUsed),
    /must not be empty/,
  );

  const unknownRequired = parsedDocument(iorGlb(1.5));
  unknownRequired.extensionsUsed = [KHR_MATERIALS_IOR, 'EXT_vendor_required'];
  unknownRequired.extensionsRequired = ['EXT_vendor_required'];
  assert.throws(
    () => resolveGltfIorMaterialDescriptors(unknownRequired),
    /Unsupported required glTF extension "EXT_vendor_required"/,
  );

  const requiredIor = parsedDocument(iorGlb(1.5));
  requiredIor.extensionsRequired = [KHR_MATERIALS_IOR];
  assert.doesNotThrow(() => resolveGltfIorMaterialDescriptors(requiredIor));
});

test('allows compatible material extensions while keeping their implementation out of this parser', () => {
  const document = parsedDocument(iorGlb(1.5));
  const materials = document.materials as Array<Record<string, unknown>>;
  const extensions = materials[0]!.extensions as Record<string, unknown>;
  extensions.KHR_materials_specular = {};
  extensions.KHR_materials_transmission = {};
  extensions.KHR_materials_volume = {};
  assert.doesNotThrow(() => resolveGltfIorMaterialDescriptors(document));
});
