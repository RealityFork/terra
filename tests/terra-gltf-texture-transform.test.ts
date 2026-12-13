import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { readAccessor } from '../src/terra/gltf/gltf-accessor.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';
import {
  GltfTextureTransformError,
  KHR_TEXTURE_TRANSFORM,
  TERRA_GLTF_TEXTURE_TRANSFORM_WGSL,
  prepareGltfTextureTransformGpuInputs,
  resolveGltfTextureTransform,
  transformGltfUv,
} from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { createGltfUnlitMaterialGpuFixtureGlb } from './terra-gltf-unlit-material-gpu.browser.ts';

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(jsonBytes.length);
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
  bytes.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(bin, binHeader + 8);
  return bytes;
}

function transformedGlb(
  extension: Record<string, unknown>,
  baseTexCoord?: number,
  extensionLists: { used?: unknown; required?: unknown } = {},
): Uint8Array {
  const parsed = parseGLB(createGltfUnlitMaterialGpuFixtureGlb());
  if (!parsed.bin) throw new Error('shared fixture must include BIN');
  const doc = structuredClone(parsed.json) as Record<string, unknown>;
  const used = extensionLists.used ?? ['KHR_materials_unlit', KHR_TEXTURE_TRANSFORM];
  const materials = doc.materials as Array<Record<string, unknown>>;
  const material = materials[0]!;
  const pbr = material.pbrMetallicRoughness as Record<string, unknown>;
  const texture = { ...(pbr.baseColorTexture as Record<string, unknown>) };
  if (baseTexCoord !== undefined) texture.texCoord = baseTexCoord;
  texture.extensions = { [KHR_TEXTURE_TRANSFORM]: extension };
  pbr.baseColorTexture = texture;
  doc.extensionsUsed = used;
  if (extensionLists.required !== undefined) doc.extensionsRequired = extensionLists.required;
  return packGlb(doc, parsed.bin);
}

function fixtureTextureInfo(glb: Uint8Array): { document: Record<string, unknown>; textureInfo: unknown } {
  const parsed = parseGLB(glb);
  const document = parsed.json as Record<string, unknown>;
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  const pbr = material.pbrMetallicRoughness as Record<string, unknown>;
  return { document, textureInfo: pbr.baseColorTexture };
}

test('embedded GPU GLB fixture has varied texCoords whose transform lands at each pixel center', () => {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  assert.ok(parsed.bin);
  const document = parsed.json as Record<string, unknown>;
  const mesh = (document.meshes as Array<Record<string, unknown>>)[0]!;
  const primitive = (mesh.primitives as Array<Record<string, unknown>>)[0]!;
  const attributes = primitive.attributes as Record<string, number>;
  const position = readAccessor(document, [parsed.bin!], attributes.POSITION!);
  const texCoord0 = readAccessor(document, [parsed.bin!], attributes.TEXCOORD_0!);
  const texCoord1 = readAccessor(document, [parsed.bin!], attributes.TEXCOORD_1!);
  const material = (document.materials as Array<Record<string, unknown>>)[0]!;
  const pbr = material.pbrMetallicRoughness as Record<string, unknown>;
  const transform = resolveGltfTextureTransform(document, pbr.baseColorTexture);
  assert.equal(position.values.length / 3, 16 * 6);
  assert.equal(texCoord0.values.length / 2, 16 * 6);
  assert.equal(texCoord1.values.length / 2, 16 * 6);
  assert.equal(transform.texCoord, 1);

  for (let pixel = 0; pixel < 16; pixel += 1) {
    const firstVertex = pixel * 6;
    const uv = [texCoord1.values[firstVertex * 2]!, texCoord1.values[firstVertex * 2 + 1]!];
    const transformed = transformGltfUv(uv, transform);
    const x = pixel % 4;
    const y = Math.floor(pixel / 4);
    assert.ok(Math.abs(transformed[0] - (x + 0.5) / 4) < 1e-6);
    assert.ok(Math.abs(transformed[1] - (y + 0.5) / 4) < 1e-6);
    const decoy = transformGltfUv([
      texCoord0.values[firstVertex * 2]!,
      texCoord0.values[firstVertex * 2 + 1]!,
    ], transform);
    assert.ok(Math.abs(decoy[0] - transformed[0]) > 0.01 || Math.abs(decoy[1] - transformed[1]) > 0.01);
  }
});

test('parses real GLB TextureInfo transform, applies extension texCoord override and Khronos matrix order', () => {
  const { document, textureInfo } = fixtureTextureInfo(transformedGlb({
    offset: [0.25, -0.5],
    rotation: Math.PI / 2,
    scale: [2, -0.5],
    texCoord: 2,
  }, 1));
  const transform = resolveGltfTextureTransform(document, textureInfo);
  assert.deepEqual(transform, {
    offset: [0.25, -0.5],
    rotation: Math.PI / 2,
    scale: [2, -0.5],
    texCoord: 2,
    transformed: true,
  });
  const uv = transformGltfUv([0.2, 0.4], transform);
  assert.ok(Math.abs(uv[0] - 0.45) < 1e-12);
  assert.ok(Math.abs(uv[1] + 0.1) < 1e-12);
  assert.deepEqual(prepareGltfTextureTransformGpuInputs(transform), {
    offset: [0.25, -0.5],
    rotation: Math.fround(Math.PI / 2),
    scale: [2, -0.5],
    texCoord: 2,
  });
  assert.match(TERRA_GLTF_TEXTURE_TRANSFORM_WGSL, /c \* scaled\.x - s \* scaled\.y/);
  assert.match(TERRA_GLTF_TEXTURE_TRANSFORM_WGSL, /offset \+ vec2<f32>/);
});

test('identity defaults preserve base TextureInfo texCoord; omitted texCoord defaults to zero', () => {
  const parsed = parseGLB(createGltfUnlitMaterialGpuFixtureGlb());
  const doc = parsed.json as Record<string, unknown>;
  const textureInfo = { index: 0, texCoord: 1 };
  const inherited = resolveGltfTextureTransform(doc, textureInfo);
  assert.deepEqual(inherited, {
    offset: [0, 0],
    rotation: 0,
    scale: [1, 1],
    texCoord: 1,
    transformed: false,
  });
  assert.deepEqual(transformGltfUv([0.25, 0.75], inherited), [0.25, 0.75]);
  assert.equal(resolveGltfTextureTransform(doc, { index: 0 }).texCoord, 0);
});

test('supports negative scale, offsets, and unbounded finite JSON numbers', () => {
  const { document, textureInfo } = fixtureTextureInfo(transformedGlb({
    offset: [1, 1],
    scale: [1, -1],
    rotation: 0,
  }));
  const transform = resolveGltfTextureTransform(document, textureInfo);
  assert.deepEqual(transformGltfUv([0.2, 0.3], transform), [1.2, 0.7]);

  const largeGlb = transformedGlb({ offset: [1e40, 0], scale: [1e40, 1], rotation: 1e30 });
  const large = fixtureTextureInfo(largeGlb);
  const largeTransform = resolveGltfTextureTransform(large.document, large.textureInfo);
  assert.equal(largeTransform.scale[0], 1e40);
  assert.throws(() => prepareGltfTextureTransformGpuInputs(largeTransform), /outside finite Float32 range/);
  assert.throws(() => prepareGltfTextureTransformGpuInputs(resolveGltfTextureTransform(
    fixtureTextureInfo(transformedGlb({ scale: [1e-100, 1] })).document,
    fixtureTextureInfo(transformedGlb({ scale: [1e-100, 1] })).textureInfo,
  )), /underflows to zero/);
});

test('validates local declarations, textureInfo extensions and texCoord indexes', () => {
  assert.throws(() => {
    const { document, textureInfo } = fixtureTextureInfo(transformedGlb(
      { offset: [0, 0] },
      0,
      { used: ['KHR_materials_unlit'] },
    ));
    resolveGltfTextureTransform(document, textureInfo);
  }, /must declare it in extensionsUsed/);
  assert.throws(() => {
    const { document, textureInfo } = fixtureTextureInfo(transformedGlb(
      { offset: [0, 0] },
      0,
      { used: ['KHR_materials_unlit', KHR_TEXTURE_TRANSFORM], required: ['KHR_draco_mesh_compression'] },
    ));
    resolveGltfTextureTransform(document, textureInfo);
  }, /must also be listed in extensionsUsed/);
  assert.throws(() => resolveGltfTextureTransform({ extensionsUsed: [KHR_TEXTURE_TRANSFORM, 'KHR_draco_mesh_compression'], extensionsRequired: ['KHR_draco_mesh_compression'] }, {
    index: 0,
    extensions: { [KHR_TEXTURE_TRANSFORM]: {} },
  }), /Unsupported required glTF extension/);
  assert.throws(() => resolveGltfTextureTransform({ extensionsUsed: [KHR_TEXTURE_TRANSFORM] }, {
    index: 0,
    extensions: { VENDOR_transform: {} },
  }), /Unsupported textureInfo extension/);
  assert.throws(() => resolveGltfTextureTransform({}, { index: 0, texCoord: -1 }), /non-negative safe integer/);
  assert.throws(() => resolveGltfTextureTransform({ textures: [{}] }, { texCoord: 0 }), /textureInfo.index must be/);
  assert.throws(() => resolveGltfTextureTransform({ textures: [{}] }, { index: 1 }), /references a missing textures/);
  assert.throws(() => resolveGltfTextureTransform({ extensionsUsed: [KHR_TEXTURE_TRANSFORM] }, {
    index: 0,
    extensions: { [KHR_TEXTURE_TRANSFORM]: { texCoord: 1.5 } },
  }), /non-negative safe integer/);
});

test('rejects malformed vectors, non-finite transform fields, and unknown extension members', () => {
  const malformed: Array<Record<string, unknown>> = [
    { offset: [0] },
    { offset: [0, Infinity] },
    { scale: [1, 1, 1] },
    { scale: [NaN, 1] },
    { rotation: Infinity },
    { rotation: '90deg' },
    { texCoord: -1 },
    { unrecognizedField: 1 },
    { extensions: { KHR_some_nested_extension: {} } },
  ];
  for (const extension of malformed) {
    assert.throws(() => {
      const { document, textureInfo } = fixtureTextureInfo(transformedGlb(extension));
      resolveGltfTextureTransform(document, textureInfo);
    }, GltfTextureTransformError);
  }
  assert.throws(() => transformGltfUv([1, Infinity], {
    offset: [0, 0], rotation: 0, scale: [1, 1], texCoord: 0, transformed: true,
  }), /finite number/);
  assert.throws(() => transformGltfUv([1e308, 1e308], {
    offset: [0, 0], rotation: 0, scale: [1e308, 1e308], texCoord: 0, transformed: true,
  }), /transformed UV is not finite/);
});
