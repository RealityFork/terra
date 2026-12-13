import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticGLB, StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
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

function makeGlb(update: (document: Record<string, unknown>) => void = () => {}): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('fixture GLB must have a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  update(document);
  return packGlb(document, parsed.bin);
}

function textureInfo(document: Record<string, unknown>): Record<string, unknown> {
  const materials = document.materials as Array<Record<string, unknown>>;
  const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
  return pbr.baseColorTexture as Record<string, unknown>;
}

const externalOptions = {
  textureHandling: 'external' as const,
  textureTransformHandling: 'external' as const,
};

test('static importer rejects KHR_texture_transform by default, then opt-in preserves the TextureInfo', () => {
  const bytes = makeGlb();
  assert.throws(
    () => parseStaticGLB(bytes, { textureHandling: 'external' }),
    /uses unsupported textureInfo extension\(s\): KHR_texture_transform/,
  );

  const imported = parseStaticGLB(bytes, externalOptions);
  assert.equal(imported.primitives.length, 1);
  const preserved = imported.materials[0]!.textureInfos?.baseColor;
  assert.ok(preserved);
  assert.equal(preserved.index, 0);
  assert.equal(preserved.texCoord, 0);
  assert.deepEqual(preserved.extensions, textureInfo(parseGLB(bytes).json as Record<string, unknown>).extensions);
  assert.ok(Object.isFrozen(preserved));
  assert.equal(imported.materials[0]!.textureInfos?.metallicRoughness, null);
});

test('opt-in validates and accepts a declared required KHR_texture_transform', () => {
  const bytes = makeGlb((document) => {
    document.extensionsRequired = [KHR_TEXTURE_TRANSFORM];
  });
  assert.throws(
    () => parseStaticGLB(bytes, { textureHandling: 'external' }),
    /Unsupported required glTF extension/,
  );
  assert.doesNotThrow(() => parseStaticGLB(bytes, externalOptions));
});

test('unknown required extensions stay fail-closed in external transform mode', () => {
  const bytes = makeGlb((document) => {
    document.extensionsUsed = [KHR_TEXTURE_TRANSFORM, 'EXT_vendor_transform'];
    document.extensionsRequired = [KHR_TEXTURE_TRANSFORM, 'EXT_vendor_transform'];
  });
  assert.throws(
    () => parseStaticGLB(bytes, externalOptions),
    /Unsupported required glTF extension\(s\): EXT_vendor_transform/,
  );
});

test('malformed transform declarations and transform payloads are rejected in opt-in mode', () => {
  const missingUsed = makeGlb((document) => {
    document.extensionsUsed = [];
  });
  assert.throws(
    () => parseStaticGLB(missingUsed, externalOptions),
    /extensionsUsed must contain at least one extension/,
  );

  const undeclaredUsed = makeGlb((document) => {
    document.extensionsUsed = ['KHR_materials_unlit'];
  });
  assert.throws(
    () => parseStaticGLB(undeclaredUsed, externalOptions),
    /must declare it in extensionsUsed/,
  );

  const malformed = makeGlb((document) => {
    const info = textureInfo(document);
    const extensions = info.extensions as Record<string, Record<string, unknown>>;
    extensions[KHR_TEXTURE_TRANSFORM]!.rotation = 'quarter-turn';
  });
  assert.throws(
    () => parseStaticGLB(malformed, externalOptions),
    /rotation must be a finite number/,
  );

  const unsupportedTextureInfoExtension = makeGlb((document) => {
    const info = textureInfo(document);
    info.extensions = {
      ...(info.extensions as Record<string, unknown>),
      EXT_vendor_uv: {},
    };
  });
  assert.throws(
    () => parseStaticGLB(unsupportedTextureInfoExtension, externalOptions),
    /Unsupported textureInfo extension/,
  );
});

test('external transform handling requires external texture handling', () => {
  assert.throws(
    () => parseStaticGLB(makeGlb(), { textureTransformHandling: 'external' }),
    /requires textureHandling:'external'/,
  );
});

test('validates texture indexes and texCoord references in external mode', () => {
  const missingTextures = makeGlb((document) => {
    delete document.textures;
  });
  assert.throws(
    () => parseStaticGLB(missingTextures, externalOptions),
    /requires a glTF textures array/,
  );
  const invalidIndex = makeGlb((document) => {
    textureInfo(document).index = 7;
  });
  assert.throws(
    () => parseStaticGLB(invalidIndex, externalOptions),
    StaticMeshError,
  );
  const invalidTexCoord = makeGlb((document) => {
    textureInfo(document).texCoord = -1;
  });
  assert.throws(
    () => parseStaticGLB(invalidTexCoord, externalOptions),
    /texCoord must be a non-negative safe integer/,
  );
});
