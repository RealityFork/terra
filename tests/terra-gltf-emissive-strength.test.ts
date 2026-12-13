import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  GltfEmissiveStrengthError,
  KHR_MATERIALS_EMISSIVE_STRENGTH,
  TERRA_GLTF_EMISSIVE_STRENGTH_WGSL,
  evaluateGltfEmissiveRadiance,
  gltfEmissiveSrgbToLinearRgb,
  gltfEmissiveStrengthToF32,
  resolveGltfEmissiveStrengthDescriptors,
} from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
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

function emissiveGlb(strength?: number, includeStrength = true): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('shared fixture GLB must have a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const used = new Set((document.extensionsUsed ?? []) as string[]);
  used.add(KHR_MATERIALS_EMISSIVE_STRENGTH);
  document.extensionsUsed = Array.from(used);
  const materials = document.materials as Array<Record<string, unknown>>;
  const material = materials[0]!;
  material.emissiveFactor = [0.5, 0.25, 1];
  material.extensions = {
    ...(material.extensions as Record<string, unknown> | undefined),
    [KHR_MATERIALS_EMISSIVE_STRENGTH]: includeStrength ? { emissiveStrength: strength } : {},
  };
  return packGlb(document, parsed.bin);
}

function documentFromGlb(bytes: Uint8Array): Record<string, unknown> {
  return parseGLB(bytes).json as Record<string, unknown>;
}

test('parses KHR_materials_emissive_strength from a real GLB with default strength and HDR values', () => {
  const glbDocument = documentFromGlb(emissiveGlb(4.5));
  const parsed = resolveGltfEmissiveStrengthDescriptors(glbDocument);
  assert.deepEqual(parsed.materials[0], { sourceIndex: 0, emissiveStrength: 4.5 });
  assert.deepEqual(parsed.defaultMaterial, { sourceIndex: null, emissiveStrength: 1 });

  const omitted = resolveGltfEmissiveStrengthDescriptors(documentFromGlb(emissiveGlb(undefined, false)));
  assert.equal(omitted.materials[0]!.emissiveStrength, 1);

  const hugeValid = resolveGltfEmissiveStrengthDescriptors({
    extensionsUsed: [KHR_MATERIALS_EMISSIVE_STRENGTH],
    materials: [{ extensions: { [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: 1e100 } } }],
  });
  assert.equal(hugeValid.materials[0]!.emissiveStrength, 1e100, 'schema has no upper bound; f32 conversion is a separate concern');
});

test('accepts the extension non-negative finite range and rejects malformed values', () => {
  for (const value of [0, 1, 4, Number.MAX_VALUE]) {
    const descriptors = resolveGltfEmissiveStrengthDescriptors({
      extensionsUsed: [KHR_MATERIALS_EMISSIVE_STRENGTH],
      materials: [{ extensions: { [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: value } } }],
    });
    assert.equal(descriptors.materials[0]!.emissiveStrength, value);
  }

  for (const value of [-1, -Number.MIN_VALUE, Infinity, -Infinity, NaN, null, '2']) {
    assert.throws(
      () => resolveGltfEmissiveStrengthDescriptors({
        extensionsUsed: [KHR_MATERIALS_EMISSIVE_STRENGTH],
        materials: [{ extensions: { [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: value } } }],
      }),
      GltfEmissiveStrengthError,
    );
  }

  assert.throws(
    () => resolveGltfEmissiveStrengthDescriptors({
      extensionsUsed: [KHR_MATERIALS_EMISSIVE_STRENGTH],
      materials: [{ extensions: { [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: 1, unknown: true } } }],
    }),
    /unsupported property/,
  );
});

test('validates required/used declarations and the unlit incompatibility', () => {
  assert.throws(
    () => resolveGltfEmissiveStrengthDescriptors({
      extensionsRequired: [KHR_MATERIALS_EMISSIVE_STRENGTH],
      materials: [],
    }),
    /must also be listed in extensionsUsed/,
  );
  assert.throws(
    () => resolveGltfEmissiveStrengthDescriptors({
      extensionsUsed: [KHR_MATERIALS_EMISSIVE_STRENGTH, 'EXT_unknown'],
      extensionsRequired: ['EXT_unknown'],
      materials: [],
    }),
    /Unsupported required glTF extension/,
  );
  assert.throws(
    () => resolveGltfEmissiveStrengthDescriptors({
      extensionsUsed: [KHR_MATERIALS_EMISSIVE_STRENGTH],
      materials: [{
        extensions: {
          KHR_materials_unlit: {},
          [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength: 2 },
        },
      }],
    }),
    /incompatible KHR_materials_unlit/,
  );
  assert.throws(
    () => resolveGltfEmissiveStrengthDescriptors({
      materials: [{ extensions: { [KHR_MATERIALS_EMISSIVE_STRENGTH]: {} } }],
    }),
    /must declare it in extensionsUsed/,
  );
});

test('decodes emissive texture RGB from sRGB before finite-f32 HDR multiplication', () => {
  const linearTexture = gltfEmissiveSrgbToLinearRgb([0.5, 0.25, 1]);
  const expectedLinear = new Float32Array([
    Math.fround(((0.5 + 0.055) / 1.055) ** 2.4),
    Math.fround(((0.25 + 0.055) / 1.055) ** 2.4),
    1,
  ]);
  assert.deepEqual(linearTexture, expectedLinear);

  const radiance = evaluateGltfEmissiveRadiance([0.5, 0.25, 1], linearTexture, 4);
  assert.deepEqual(radiance, new Float32Array([
    Math.fround(Math.fround(Math.fround(0.5) * expectedLinear[0]!) * 4),
    Math.fround(Math.fround(Math.fround(0.25) * expectedLinear[1]!) * 4),
    4,
  ]));
  assert.ok(radiance[2]! > 1, 'emissive output remains unclamped HDR');
});

test('keeps f32 shader inputs/output finite and reports strength overflow explicitly', () => {
  assert.equal(gltfEmissiveStrengthToF32(3.4028234663852886e38), Math.fround(3.4028234663852886e38));
  assert.throws(() => gltfEmissiveStrengthToF32(Number.MAX_VALUE), /exceeds finite Float32 range/);
  assert.throws(() => gltfEmissiveStrengthToF32(Number.MIN_VALUE), /underflows to zero/);
  assert.deepEqual(
    evaluateGltfEmissiveRadiance([1, 1, 1], [1, 0.5, 0], 3.4028234663852886e38),
    new Float32Array([3.4028234663852886e38, Math.fround(3.4028234663852886e38 * 0.5), 0]),
  );
  assert.throws(
    () => evaluateGltfEmissiveRadiance([1.1, 0, 0], [1, 1, 1], 1),
    /emissiveFactor\[0\].*\[0, 1\]/,
  );
});

test('WGSL helper multiplies already-linear texture samples without clamping HDR', () => {
  assert.match(TERRA_GLTF_EMISSIVE_STRENGTH_WGSL, /emissiveTextureLinear/);
  assert.match(TERRA_GLTF_EMISSIVE_STRENGTH_WGSL, /\* emissiveStrength/);
  assert.equal(TERRA_GLTF_EMISSIVE_STRENGTH_WGSL.split('\n').length, 3);
  assert.equal(TERRA_GLTF_EMISSIVE_STRENGTH_WGSL.includes(String.fromCharCode(92) + 'n'), false);
});
