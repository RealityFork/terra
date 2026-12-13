import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES,
  packTerraGltfClearcoatTextureUniformTail,
  prepareGltfClearcoatTextureMaterials,
  transformTerraGltfClearcoatNormalFromTexture,
} from '../src/terra/gltf/materials/gltf-clearcoat-texture-pbr.ts';
import { createGltfClearcoatTextureTransformFixtureGlb } from './terra-gltf-clearcoat-material-gpu.browser.ts';
import { resolveGltfTextureImages, type GltfImageDocument } from '../src/terra/gltf/gltf-images.ts';
import { resolveTerraGltfClearcoatDataImages } from '../src/terra/gltf/materials/gltf-clearcoat-texture-owner.ts';

function documentFromFixture() {
  return parseGLB(createGltfClearcoatTextureTransformFixtureGlb()).json as Record<string, unknown>;
}

test('actual clearcoat GLB preserves independent linear slot transforms and packs exact ABI rows', async () => {
  const parsedGlb = parseGLB(createGltfClearcoatTextureTransformFixtureGlb());
  assert.ok(parsedGlb.bin);
  const document = parsedGlb.json as Record<string, unknown>;
  const imageResolution = await resolveGltfTextureImages(document as unknown as GltfImageDocument, [parsedGlb.bin], {
    createImageBitmap: async () => ({
      width: 2,
      height: 2,
      close() {},
    }) as unknown as ImageBitmap,
  });
  try {
    assert.deepEqual(imageResolution.textures.map((entry) => [entry.textureIndex, entry.imageIndex, entry.image.width, entry.image.height]), [
      [0, 0, 2, 2], [1, 1, 2, 2], [2, 2, 2, 2],
    ]);
  } finally {
    imageResolution.dispose();
  }
  const prepared = prepareGltfClearcoatTextureMaterials(document as never, { enabled: true });
  assert.equal(prepared.materials.length, 1);
  assert.equal(prepared.textureReferenceCount, 3);
  const material = prepared.materials[0]!;
  assert.equal(material.abiBytes, TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES);
  assert.deepEqual(material.textures.clearcoat, {
    textureIndex: 0, texCoord: 0, colorSpace: 'linear', channel: 'r',
    transform: { offset: [0, 0], rotation: 0, scale: [0.5, 0.5], texCoord: 0 },
  });
  assert.deepEqual(material.textures.roughness, {
    textureIndex: 1, texCoord: 0, colorSpace: 'linear', channel: 'g',
    transform: { offset: [0.5, 0], rotation: 0, scale: [0.5, 0.5], texCoord: 0 },
  });
  assert.deepEqual(material.textures.normal, {
    textureIndex: 2, texCoord: 0, colorSpace: 'linear', channel: 'rgb',
    transform: { offset: [0.5, 0.5], rotation: Math.fround(Math.PI / 2), scale: [0.5, 0.5], texCoord: 0 },
  });
  assert.equal(material.clearcoatNormalScale, Math.fround(0.75));

  const packed = packTerraGltfClearcoatTextureUniformTail(material);
  assert.equal(packed.byteLength, 112);
  assert.deepEqual(Array.from(packed.slice(0, 4)), [
    Math.fround(0.68), Math.fround(0.4), Math.fround(0.75), 7,
  ]);
  assert.deepEqual(Array.from(packed.slice(4, 12)), [0.5, 0, 0, 0, 0, 0.5, 0, 0]);
  assert.deepEqual(Array.from(packed.slice(12, 20)), [0.5, 0, 0.5, 0, 0, 0.5, 0, 0]);
  const normalRotation = Math.fround(Math.PI / 2);
  const normalCosine = Math.cos(normalRotation);
  const normalSine = Math.sin(normalRotation);
  const expectedNormalRows = new Float32Array([
    normalCosine * 0.5, -normalSine * 0.5, 0.5, 0,
    normalSine * 0.5, normalCosine * 0.5, 0.5, 0,
  ]);
  assert.deepEqual(Array.from(packed.slice(20, 28)), Array.from(expectedNormalRows));
});

test('clearcoat image decode preserves linear data channels and non-premultiplied alpha', async () => {
  const parsed = parseGLB(createGltfClearcoatTextureTransformFixtureGlb());
  assert.ok(parsed.bin);
  let decodeCalls = 0;
  let closeCalls = 0;
  const resolved = await resolveTerraGltfClearcoatDataImages(
    parsed.json as unknown as GltfImageDocument,
    [parsed.bin],
    {
      createImageBitmap: async (_blob, options) => {
        decodeCalls += 1;
        assert.deepEqual(options, {
          colorSpaceConversion: 'none',
          premultiplyAlpha: 'none',
        });
        return {
          width: 2,
          height: 2,
          close() { closeCalls += 1; },
        } as unknown as ImageBitmap;
      },
    },
  );
  assert.equal(decodeCalls, 3);
  assert.equal(resolved.textures.length, 3);
  resolved.dispose();
  assert.equal(closeCalls, 3);
});

test('transform textures require explicit opt-in and reject effective TEXCOORD_1', () => {
  const document = documentFromFixture();
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(document as never, { enabled: false }),
    /requires explicit opt-in/,
  );
  const materials = document.materials as Record<string, unknown>[];
  const ext = materials[0]!.extensions as Record<string, Record<string, Record<string, unknown>>>;
  const clearcoat = ext.KHR_materials_clearcoat!;
  const normal = clearcoat.clearcoatNormalTexture as Record<string, unknown>;
  const infoExt = normal.extensions as Record<string, Record<string, unknown>>;
  infoExt.KHR_texture_transform = { texCoord: 1, scale: [1, 1] };
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(document as never, { enabled: true }),
    /only TEXCOORD_0 is supported/,
  );
});

test('reject malformed, undeclared, unknown texture extensions and over-cap plans', () => {
  const missingDeclaration = documentFromFixture();
  missingDeclaration.extensionsUsed = ['KHR_materials_clearcoat'];
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(missingDeclaration as never, { enabled: true }),
    /extensionsRequired .* must also be listed in extensionsUsed/,
  );

  const malformed = documentFromFixture();
  const materials = malformed.materials as Record<string, unknown>[];
  const extensions = materials[0]!.extensions as Record<string, Record<string, Record<string, unknown>>>;
  const info = extensions.KHR_materials_clearcoat!.clearcoatTexture as Record<string, unknown>;
  info.extensions = { KHR_texture_transform: { scale: [1] } };
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(malformed as never, { enabled: true }),
    /exactly 2 numbers/,
  );

  const unknown = documentFromFixture();
  const unknownMat = (unknown.materials as Record<string, unknown>[])[0]!;
  const unknownExtensions = unknownMat.extensions as Record<string, Record<string, Record<string, unknown>>>;
  const unknownInfo = unknownExtensions.KHR_materials_clearcoat!.clearcoatTexture as Record<string, unknown>;
  unknownInfo.extensions = { EXT_unknown: {} };
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(unknown as never, { enabled: true }),
    /unsupported here|Unsupported textureInfo extension/,
  );

  const capped = documentFromFixture();
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(capped as never, { enabled: true, maxTextureReferences: 2 }),
    /exceed configured cap/,
  );
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(documentFromFixture() as never, { enabled: true, maxMaterials: 0 }),
    /materials count exceeds/,
  );
});

test('normal-map tangent frame follows rotated and mirrored KHR texture transforms', () => {
  const rotated = transformTerraGltfClearcoatNormalFromTexture(
    [1, 0.5, 0.5], 1,
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    { offset: [0, 0], rotation: Math.PI / 2, scale: [0.5, 0.5], texCoord: 0 },
  );
  assert.ok(rotated);
  assert.ok(Math.abs(rotated[0]) < 1e-12);
  assert.ok(Math.abs(rotated[1] + 1) < 1e-12);
  assert.ok(Math.abs(rotated[2]) < 1e-12);

  const mirrored = transformTerraGltfClearcoatNormalFromTexture(
    [1, 0.5, 0.5], 1,
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    { offset: [0, 0], rotation: 0, scale: [-1, 1], texCoord: 0 },
  );
  assert.ok(mirrored);
  assert.ok(Math.abs(mirrored[0] + 1) < 1e-12);
  assert.ok(Math.abs(mirrored[1]) < 1e-12);
  assert.ok(Math.abs(mirrored[2]) < 1e-12);

  const singular = transformTerraGltfClearcoatNormalFromTexture(
    [1, 0.5, 0.5], 1,
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    { offset: [0, 0], rotation: 0, scale: [0, 1], texCoord: 0 },
  );
  assert.equal(singular, null);
});

test('clearcoat normal transform rejects singular normal UV frames in an actual GLB', () => {
  const document = documentFromFixture();
  const material = (document.materials as Record<string, unknown>[])[0]!;
  const extensions = material.extensions as Record<string, Record<string, unknown>>;
  const clearcoat = extensions.KHR_materials_clearcoat as Record<string, unknown>;
  const normalInfo = clearcoat.clearcoatNormalTexture as Record<string, unknown>;
  const infoExtensions = normalInfo.extensions as Record<string, Record<string, unknown>>;
  infoExtensions.KHR_texture_transform = { scale: [0, 1] };
  assert.throws(
    () => prepareGltfClearcoatTextureMaterials(document as never, { enabled: true }),
    /normal orientation is undefined/,
  );
});

test('missing texture slots remain identity and use clearcoat channel defaults', () => {
  const document = documentFromFixture();
  const materials = document.materials as Record<string, unknown>[];
  const extensions = materials[0]!.extensions as Record<string, Record<string, unknown>>;
  extensions.KHR_materials_clearcoat = { clearcoatFactor: 0.25 };
  const used = document.extensionsUsed as string[];
  document.extensionsUsed = used.filter((name) => name !== 'KHR_texture_transform');
  document.extensionsRequired = ['KHR_materials_clearcoat'];
  const prepared = prepareGltfClearcoatTextureMaterials(document as never, { enabled: false });
  const material = prepared.materials[0]!;
  assert.equal(prepared.textureReferenceCount, 0);
  assert.deepEqual(material.textures, { clearcoat: null, roughness: null, normal: null });
  assert.deepEqual(Array.from(packTerraGltfClearcoatTextureUniformTail(material)), [
    0.25, 0, 1, 0,
    1, 0, 0, 0, 0, 1, 0, 0,
    1, 0, 0, 0, 0, 1, 0, 0,
    1, 0, 0, 0, 0, 1, 0, 0,
  ]);
});
