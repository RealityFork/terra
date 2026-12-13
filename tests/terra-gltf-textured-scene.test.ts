import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import {
  parseTexturedSceneGLB,
  parseAnimatedTexturedSceneGLB,
  TexturedSceneError,
} from '../src/terra/gltf/gltf-textured-scene.ts';

const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const GLB_MAGIC = 0x46546c67;

function align4(value: number): number {
  return (value + 3) & ~3;
}

function appendBytes(chunks: Uint8Array[], bytes: Uint8Array, alignment = 4): { offset: number; length: number } {
  const current = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const offset = Math.ceil(current / alignment) * alignment;
  if (offset > current) chunks.push(new Uint8Array(offset - current));
  chunks.push(bytes);
  return { offset, length: bytes.byteLength };
}

function floatBytes(values: number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setFloat32(index * 4, value, true));
  return bytes;
}

function pngHeader(width: number, height: number): Uint8Array {
  const bytes = new Uint8Array(24);
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  bytes.set([0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52], 8);
  const view = new DataView(bytes.buffer);
  view.setUint32(16, width, false);
  view.setUint32(20, height, false);
  return bytes;
}

function makeGlb(document: Record<string, unknown>, payload: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(payload.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, JSON_CHUNK, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, BIN_CHUNK, true);
  glb.set(payload, binHeader + 8);
  return glb;
}

function syntheticAsset(options: { includeUv?: boolean; texCoordType?: 'float' | 'ubyte' } = {}) {
  const chunks: Uint8Array[] = [];
  const positions = appendBytes(chunks, floatBytes([0, 0, 0, 1, 0, 0, 0, 1, 0]));
  const uv = appendBytes(chunks, floatBytes([0, 0, 1, 0, 0, 1]));
  const image = appendBytes(chunks, pngHeader(1, 1));
  const byteLength = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const payload = new Uint8Array(byteLength);
  let cursor = 0;
  for (const chunk of chunks) {
    payload.set(chunk, cursor);
    cursor += chunk.byteLength;
  }

  const attributes: Record<string, number> = { POSITION: 0 };
  if (options.includeUv !== false) attributes.TEXCOORD_0 = 1;
  const document: Record<string, unknown> = {
    asset: { version: '2.0', generator: 'textured scene unit test' },
    buffers: [{ byteLength: payload.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: positions.offset, byteLength: positions.length },
      { buffer: 0, byteOffset: uv.offset, byteLength: uv.length },
      { buffer: 0, byteOffset: image.offset, byteLength: image.length },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] },
      {
        bufferView: 1,
        componentType: options.texCoordType === 'ubyte' ? 5121 : 5126,
        normalized: options.texCoordType === 'ubyte',
        count: 3,
        type: 'VEC2',
      },
    ],
    images: [{ bufferView: 2, mimeType: 'image/png' }],
    textures: [{ source: 0 }, { source: 0 }],
    materials: [{
      name: 'Paint',
      pbrMetallicRoughness: {
        baseColorFactor: [0.8, 0.7, 0.6, 1],
        baseColorTexture: { index: 0 },
      },
      emissiveTexture: { index: 1 },
    }],
    meshes: [{ primitives: [{ attributes, material: 0 }] }],
    nodes: [{ name: 'placed mesh', mesh: 0, translation: [4, 0, 0] }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  return { document, payload, bytes: makeGlb(document, payload) };
}

function animatedSyntheticAsset() {
  const base = syntheticAsset();
  const chunks: Uint8Array[] = [base.payload];
  const times = appendBytes(chunks, floatBytes([0, 1]));
  const translations = appendBytes(chunks, floatBytes([4, 0, 0, 6, 0, 0]));
  const payloadLength = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const payload = new Uint8Array(payloadLength);
  let cursor = 0;
  for (const chunk of chunks) { payload.set(chunk, cursor); cursor += chunk.byteLength; }

  const document = structuredClone(base.document);
  (document.buffers as Array<Record<string, unknown>>)[0].byteLength = payload.byteLength;
  (document.bufferViews as Array<Record<string, unknown>>).push(
    { buffer: 0, byteOffset: times.offset, byteLength: times.length },
    { buffer: 0, byteOffset: translations.offset, byteLength: translations.length },
  );
  (document.accessors as Array<Record<string, unknown>>).push(
    { bufferView: 3, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
    { bufferView: 4, componentType: 5126, count: 2, type: 'VEC3' },
  );
  (document.nodes as Array<Record<string, unknown>>)[0].translation = [4, 0, 0];
  document.animations = [{
    samplers: [{ input: 2, output: 3, interpolation: 'LINEAR' }],
    channels: [{ sampler: 0, target: { node: 0, path: 'translation' } }],
  }];
  return { document, payload, bytes: makeGlb(document, payload) };
}

function decoderFixture() {
  let decodes = 0;
  let closes = 0;
  const bitmap = {
    width: 1,
    height: 1,
    close() { closes += 1; },
  } as unknown as ImageBitmap;
  return {
    bitmap,
    get decodes() { return decodes; },
    get closes() { return closes; },
    async createImageBitmap(blob: Blob) {
      decodes += 1;
      assert.equal(blob.type, 'image/png');
      return bitmap;
    },
  };
}

test('textured-scene transform opt-in validates and exposes TextureInfo transforms while default stays fail-closed', async () => {
  const asset = syntheticAsset();
  const document = structuredClone(asset.document);
  document.extensionsUsed = [KHR_TEXTURE_TRANSFORM];
  const materials = document.materials as Array<Record<string, unknown>>;
  const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
  pbr.baseColorTexture = {
    index: 0,
    extensions: {
      [KHR_TEXTURE_TRANSFORM]: { offset: [0.25, -0.5], rotation: 0.75, scale: [2, 3] },
    },
  };
  const bytes = makeGlb(document, asset.payload);
  const defaultDecoder = decoderFixture();
  await assert.rejects(
    parseTexturedSceneGLB(bytes, { createImageBitmap: defaultDecoder.createImageBitmap }),
    /KHR_texture_transform/,
  );
  assert.equal(defaultDecoder.decodes, 0, 'the default parser rejects before decoding image resources');

  const externalDecoder = decoderFixture();
  const result = await parseTexturedSceneGLB(bytes, {
    textureTransformHandling: 'external',
    createImageBitmap: externalDecoder.createImageBitmap,
  });
  const baseColor = result.materialDescriptors.materials[0]!.textures.baseColor!;
  assert.equal(baseColor.index, 0);
  assert.equal(baseColor.texCoord, 0);
  assert.deepEqual(baseColor.textureTransform, {
    offset: [0.25, -0.5],
    rotation: 0.75,
    scale: [2, 3],
    texCoord: 0,
    transformed: true,
  });
  assert.equal(result.materialDescriptors.materials[0]!.textures.emissive!.textureTransform, undefined);
  result.dispose();
});

test('textured-scene transform opt-in rejects undeclared and malformed transform data before decoding', async () => {
  const asset = syntheticAsset();
  for (const mutate of [
    (document: Record<string, unknown>) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
      pbr.baseColorTexture = { index: 0, extensions: { [KHR_TEXTURE_TRANSFORM]: {} } };
    },
    (document: Record<string, unknown>) => {
      document.extensionsUsed = [KHR_TEXTURE_TRANSFORM];
      const materials = document.materials as Array<Record<string, unknown>>;
      const pbr = materials[0]!.pbrMetallicRoughness as Record<string, unknown>;
      pbr.baseColorTexture = {
        index: 0,
        extensions: { [KHR_TEXTURE_TRANSFORM]: { rotation: 'bad' } },
      };
    },
  ]) {
    const document = structuredClone(asset.document);
    mutate(document);
    const decoder = decoderFixture();
    await assert.rejects(
      parseTexturedSceneGLB(makeGlb(document, asset.payload), {
        textureTransformHandling: 'external',
        createImageBitmap: decoder.createImageBitmap,
      }),
    );
    assert.equal(decoder.decodes, 0);
  }
});

test('joins scene-local geometry, descriptors and one shared embedded image reference', async () => {
  const asset = syntheticAsset();
  const decoder = decoderFixture();
  const result = await parseTexturedSceneGLB(asset.bytes, {
    createImageBitmap: decoder.createImageBitmap,
  });

  assert.equal(decoder.decodes, 1, 'both glTF textures reference one images[] entry');
  assert.equal(result.textureImages.textures.length, 2);
  assert.equal(result.textureImages.textures[0].image, result.textureImages.textures[1].image);
  assert.equal(result.textureImages.textures[0].image, decoder.bitmap);
  assert.equal(result.materialDescriptors.materials[0].textures.baseColor?.colorSpace, 'srgb');
  assert.equal(result.materialDescriptors.materials[0].textures.emissive?.colorSpace, 'srgb');
  assert.deepEqual(Array.from(result.primitives[0].positions.slice(0, 3)), [0, 0, 0]);
  assert.equal(result.scene.meshInstances[0].node.name, 'placed mesh');
  assert.equal(result.scene.meshInstances[0].node.worldMatrix[12], 4);

  result.dispose();
  result.dispose();
  assert.equal(decoder.closes, 1);
});

test('uses glTF normalized unsigned texture coordinates and validates UV type', async () => {
  const valid = syntheticAsset({ texCoordType: 'ubyte' });
  const decoder = decoderFixture();
  const result = await parseTexturedSceneGLB(valid.bytes, {
    createImageBitmap: decoder.createImageBitmap,
  });
  assert.equal(result.primitives[0].attributes.TEXCOORD_0.normalized, true);
  result.dispose();
  assert.equal(decoder.closes, 1);

  const invalid = syntheticAsset();
  const document = structuredClone(invalid.document);
  const accessors = document.accessors as Array<Record<string, unknown>>;
  accessors[1].componentType = 5121;
  accessors[1].normalized = false;
  const badType = makeGlb(document, invalid.payload);
  const badDecoder = decoderFixture();
  await assert.rejects(
    parseTexturedSceneGLB(badType, { createImageBitmap: badDecoder.createImageBitmap }),
    (error: unknown) => error instanceof TexturedSceneError && /TEXCOORD_0 must be FLOAT VEC2 or normalized/.test(error.message),
  );
  assert.equal(badDecoder.decodes, 1);
  assert.equal(badDecoder.closes, 1, 'a UV failure after decoding must release the bitmap');
});

test('rejects textured primitives without TEXCOORD_0 and disposes decoded image on error', async () => {
  const asset = syntheticAsset({ includeUv: false });
  const decoder = decoderFixture();
  await assert.rejects(
    parseTexturedSceneGLB(asset.bytes, { createImageBitmap: decoder.createImageBitmap }),
    (error: unknown) => error instanceof TexturedSceneError && /no TEXCOORD_0/.test(error.message),
  );
  assert.equal(decoder.decodes, 1);
  assert.equal(decoder.closes, 1);
});

test('validates UV count through mesh import before decoding', async () => {
  const asset = syntheticAsset();
  const document = structuredClone(asset.document);
  const accessors = document.accessors as Array<Record<string, unknown>>;
  accessors[1].count = 2;
  const decoder = decoderFixture();
  await assert.rejects(
    parseTexturedSceneGLB(makeGlb(document, asset.payload), {
      createImageBitmap: decoder.createImageBitmap,
    }),
    /attribute TEXCOORD_0 count does not match POSITION/,
  );
  assert.equal(decoder.decodes, 0);
  assert.equal(decoder.closes, 0);
});

test('rejects textures by default in static mesh parsing but permits explicit external handling', () => {
  const asset = syntheticAsset();
  assert.throws(() => parseStaticGLB(asset.bytes, { sceneHandling: 'external' }), /textureHandling to external/);
  assert.doesNotThrow(() => parseStaticGLB(asset.bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
  }));
});

test('rejects invalid materials and unsupported extensions before image decoding', async () => {
  const asset = syntheticAsset();
  for (const mutate of [
    (document: Record<string, unknown>) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      materials[0].occlusionTexture = { index: 0, strength: 1.2 };
    },
    (document: Record<string, unknown>) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      materials[0].extensions = { KHR_materials_unlit: {} };
    },
    (document: Record<string, unknown>) => {
      const materials = document.materials as Array<Record<string, unknown>>;
      const pbr = materials[0].pbrMetallicRoughness as Record<string, unknown>;
      pbr.baseColorTexture = { index: 0, extensions: { KHR_texture_transform: {} } };
    },
  ]) {
    const document = structuredClone(asset.document);
    mutate(document);
    const decoder = decoderFixture();
    await assert.rejects(
      parseTexturedSceneGLB(makeGlb(document, asset.payload), {
        createImageBitmap: decoder.createImageBitmap,
      }),
    );
    assert.equal(decoder.decodes, 0);
    assert.equal(decoder.closes, 0);
  }
});

test('textured scene keeps unlit extension fail-closed by default and opts in for an external shader', async () => {
  const asset = syntheticAsset();
  const document = structuredClone(asset.document);
  const materials = document.materials as Array<Record<string, unknown>>;
  materials[0]!.extensions = { KHR_materials_unlit: {} };
  document.extensionsUsed = ['KHR_materials_unlit'];
  const bytes = makeGlb(document, asset.payload);
  const rejectedDecoder = decoderFixture();
  await assert.rejects(parseTexturedSceneGLB(bytes, { createImageBitmap: rejectedDecoder.createImageBitmap }));
  assert.equal(rejectedDecoder.decodes, 0);

  const decoder = decoderFixture();
  const result = await parseTexturedSceneGLB(bytes, {
    unlitHandling: 'external',
    createImageBitmap: decoder.createImageBitmap,
  });
  const descriptors = resolveGltfUnlitMaterialDescriptors(document);
  assert.equal(descriptors.materials[0]?.sourceIndex, 0);
  assert.equal(result.materialDescriptors.materials[0]?.sourceIndex, 0);
  result.dispose();
  assert.equal(decoder.closes, 1);
});

test('parses animated textured scene, updates node transforms, and owns one decoded bitmap', async () => {
  const asset = animatedSyntheticAsset();
  const decoder = decoderFixture();
  const result = await parseAnimatedTexturedSceneGLB(asset.bytes, {
    createImageBitmap: decoder.createImageBitmap,
  });

  assert.equal(result.animations.length, 1);
  assert.equal(result.animations[0].duration, 1);
  assert.equal(decoder.decodes, 1);
  assert.equal(result.scene.meshInstances[0].node.worldMatrix[12], 4);
  result.animations[0].update(0.5);
  assert.equal(result.scene.meshInstances[0].node.worldMatrix[12], 5);
  assert.equal(result.primitives[0].attributes.TEXCOORD_0.count, 3);

  result.dispose();
  result.dispose();
  assert.equal(decoder.closes, 1);
});

test('rejects malformed animation before image decoding and closes bitmap on post-decode UV failure', async () => {
  const base = animatedSyntheticAsset();
  const invalidAnimation = structuredClone(base.document);
  const animations = invalidAnimation.animations as Array<{ channels: Array<{ target: Record<string, unknown> }> }>;
  animations[0].channels[0].target.path = 'weights';
  const animationDecoder = decoderFixture();
  await assert.rejects(
    parseAnimatedTexturedSceneGLB(makeGlb(invalidAnimation, base.payload), {
      createImageBitmap: animationDecoder.createImageBitmap,
    }),
    /weights animation channels are not supported/,
  );
  assert.equal(animationDecoder.decodes, 0);
  assert.equal(animationDecoder.closes, 0);

  const invalidUv = structuredClone(base.document);
  const accessors = invalidUv.accessors as Array<Record<string, unknown>>;
  accessors[1].componentType = 5121;
  accessors[1].normalized = false;
  const decoder = decoderFixture();
  await assert.rejects(
    parseAnimatedTexturedSceneGLB(makeGlb(invalidUv, base.payload), {
      createImageBitmap: decoder.createImageBitmap,
    }),
    (error: unknown) => error instanceof TexturedSceneError && /TEXCOORD_0 must be FLOAT VEC2 or normalized/.test(error.message),
  );
  assert.equal(decoder.decodes, 1);
  assert.equal(decoder.closes, 1);
});

test('continues rejecting animation, skin and morph input', async () => {
  const asset = syntheticAsset();
  const cases = [
    (document: Record<string, unknown>) => { document.animations = [{}]; },
    (document: Record<string, unknown>) => { document.skins = [{}]; },
    (document: Record<string, unknown>) => {
      const meshes = document.meshes as Array<{ primitives: Array<Record<string, unknown>> }>;
      meshes[0].primitives[0].targets = [{ POSITION: 0 }];
    },
  ];
  for (const mutate of cases) {
    const document = structuredClone(asset.document);
    mutate(document);
    await assert.rejects(parseTexturedSceneGLB(makeGlb(document, asset.payload)));
  }
});
