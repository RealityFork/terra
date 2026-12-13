import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { readAccessor } from '../src/terra/gltf/gltf-accessor.ts';
import {
  GltfUnlitMaterialError,
  KHR_MATERIALS_UNLIT,
  resolveGltfUnlitMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import {
  evaluateGltfUnlitMaterial,
  prepareGltfUnlitGpuMaterialInputs,
  srgbChannelToLinear,
} from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const typeBytes = new TextEncoder().encode(type);
  const output = new Uint8Array(12 + data.byteLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, data.byteLength, false);
  output.set(typeBytes, 4);
  output.set(data, 8);
  const crcInput = new Uint8Array(typeBytes.byteLength + data.byteLength);
  crcInput.set(typeBytes);
  crcInput.set(data, typeBytes.byteLength);
  view.setUint32(8 + data.byteLength, crc32(crcInput), false);
  return output;
}

function png1x1(pixel: readonly [number, number, number, number]): Uint8Array {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, 1, false);
  header.setUint32(4, 1, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const scanline = new Uint8Array([0, ...pixel]);
  const zlib = new Uint8Array(2 + 5 + scanline.byteLength + 4);
  zlib.set([0x78, 0x01, 0x01, scanline.byteLength, 0, 0xff - scanline.byteLength, 0xff]);
  zlib.set(scanline, 7);
  let a = 1;
  let b = 0;
  for (const value of scanline) {
    a = (a + value) % 65521;
    b = (b + a) % 65521;
  }
  new DataView(zlib.buffer).setUint32(7 + scanline.byteLength, ((b << 16) | a) >>> 0, false);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array(0))];
  const total = signature.byteLength + chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const png = new Uint8Array(total);
  let offset = 0;
  png.set(signature, offset);
  offset += signature.byteLength;
  for (const chunk of chunks) {
    png.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return png;
}

function makeGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(jsonBytes.byteLength);
  const binLength = align4(bin.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  output.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(bin, binHeader + 8);
  return output;
}

/** A self-authored GLB with embedded PNG, triangle POSITION/indices, and normalized COLOR_0. */
function makeUnlitGlb(): Uint8Array {
  const png = png1x1([128, 64, 192, 128]);
  const imageOffset = 56;
  const rawBinLength = imageOffset + png.byteLength;
  const bin = new Uint8Array(align4(rawBinLength));
  const binView = new DataView(bin.buffer);
  const positions = [
    -1, -1, 0,
    1, -1, 0,
    0, 1, 0,
  ];
  positions.forEach((value, index) => binView.setFloat32(index * 4, value, true));
  bin.set([
    255, 128, 64, 128,
    64, 255, 128, 255,
    128, 64, 255, 64,
  ], 36);
  binView.setUint16(48, 0, true);
  binView.setUint16(50, 1, true);
  binView.setUint16(52, 2, true);
  bin.set(png, imageOffset);

  return makeGlb({
    asset: { version: '2.0', generator: 'Terra self-authored unlit regression' },
    extensionsUsed: [KHR_MATERIALS_UNLIT],
    buffers: [{ byteLength: rawBinLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 36, target: 34962 },
      { buffer: 0, byteOffset: 36, byteLength: 12, target: 34962 },
      { buffer: 0, byteOffset: 48, byteLength: 6, target: 34963 },
      { buffer: 0, byteOffset: imageOffset, byteLength: png.byteLength },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5121, normalized: true, count: 3, type: 'VEC4' },
      { bufferView: 2, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
    images: [{ bufferView: 3, mimeType: 'image/png' }],
    textures: [{ source: 0 }],
    materials: [{
      name: 'unlit-alpha-mask-double-sided',
      pbrMetallicRoughness: {
        baseColorFactor: [0.8, 0.6, 0.4, 0.75],
        baseColorTexture: { index: 0, texCoord: 0 },
        metallicFactor: 0.9,
        roughnessFactor: 0.2,
      },
      alphaMode: 'MASK',
      alphaCutoff: 0.18,
      doubleSided: true,
      extensions: { [KHR_MATERIALS_UNLIT]: {} },
    }],
    meshes: [{
      primitives: [{
        attributes: { POSITION: 0, COLOR_0: 1 },
        indices: 2,
        material: 0,
      }],
    }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  }, bin);
}

function resolveSingle(material: Record<string, unknown>, overrides: Record<string, unknown> = {}) {
  const extension = material.extensions ?? { [KHR_MATERIALS_UNLIT]: {} };
  return resolveGltfUnlitMaterialDescriptors({
    extensionsUsed: [KHR_MATERIALS_UNLIT],
    textures: [{}],
    materials: [{ ...material, extensions: extension }],
    ...overrides,
  }).materials[0]!;
}

test('real embedded GLB retains unlit base-color texture, alpha, double-sided state, and normalized vertex color', () => {
  const parsed = parseGLB(makeUnlitGlb());
  assert.ok(parsed.bin);
  const json = parsed.json as Record<string, unknown>;
  const descriptors = resolveGltfUnlitMaterialDescriptors(json);
  const descriptor = descriptors.materials[0]!;
  assert.ok(descriptor);
  assert.deepEqual(descriptor, {
    sourceIndex: 0,
    name: 'unlit-alpha-mask-double-sided',
    baseColorFactor: [0.8, 0.6, 0.4, 0.75],
    baseColorTexture: { index: 0, texCoord: 0, colorSpace: 'srgb' },
    alphaMode: 'MASK',
    alphaCutoff: 0.18,
    doubleSided: true,
  });
  const colors = readAccessor(json, [parsed.bin!], 1);
  assert.deepEqual(Array.from(colors.values.slice(0, 4)), [1, 128 / 255, 64 / 255, 128 / 255]);

  const gpu = prepareGltfUnlitGpuMaterialInputs(descriptor, 1);
  assert.equal(gpu.baseColorTexture?.colorSpace, 'srgb');
  assert.equal(gpu.baseColorTexture?.texCoord, 0);
  assert.equal(gpu.doubleSided, true);
  const result = evaluateGltfUnlitMaterial(gpu, {
    baseColorTextureLinearRgba: [
      srgbChannelToLinear(128 / 255),
      srgbChannelToLinear(64 / 255),
      srgbChannelToLinear(192 / 255),
      128 / 255,
    ],
    vertexColor: colors.values.slice(0, 4),
  });
  assert.equal(result.discarded, false);
  assert.equal(result.rgba[3], 1);
  assert.ok(Math.abs(result.alphaBeforeMode - Math.fround(Math.fround(0.75 * (128 / 255)) * (128 / 255))) < 1e-7);
});

test('preserves source material indices and leaves ordinary materials for the regular path', () => {
  const parsed = resolveGltfUnlitMaterialDescriptors({
    extensionsUsed: [KHR_MATERIALS_UNLIT],
    materials: [
      {},
      { extensions: { [KHR_MATERIALS_UNLIT]: {} } },
      { pbrMetallicRoughness: { baseColorFactor: [0.2, 0.3, 0.4, 1] } },
      { extensions: { [KHR_MATERIALS_UNLIT]: {} }, doubleSided: true },
    ],
    textures: [],
  });
  assert.deepEqual(parsed.materials.map((value) => value?.sourceIndex ?? null), [null, 1, null, 3]);
  assert.deepEqual(parsed.materials[1]?.baseColorFactor, [1, 1, 1, 1]);
  assert.equal(parsed.materials[3]?.doubleSided, true);
  assert.ok(Object.isFrozen(parsed.materials));
});

test('unlit base-color product follows sRGB decode then linear factor and vertex multipliers', () => {
  const gpu = prepareGltfUnlitGpuMaterialInputs(resolveSingle({
    pbrMetallicRoughness: { baseColorFactor: [0.5, 0.25, 0.8, 0.5] },
  }), 1);
  const result = evaluateGltfUnlitMaterial(gpu, {
    baseColorTextureLinearRgba: undefined,
    vertexColor: [0.4, 0.8, 0.5],
  });
  assert.deepEqual(result.rgba, [
    Math.fround(Math.fround(0.5 * 0.4)),
    Math.fround(Math.fround(0.25 * 0.8)),
    Math.fround(Math.fround(0.8 * 0.5)),
    1,
  ]);
  assert.equal(result.alphaBeforeMode, 0.5);
  assert.equal(srgbChannelToLinear(0.04045), Math.fround(0.04045 / 12.92));
});

test('OPAQUE ignores alpha, MASK uses inclusive cutoff and writes opaque coverage, BLEND preserves alpha', () => {
  const opaque = prepareGltfUnlitGpuMaterialInputs(resolveSingle({
    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0] },
    alphaMode: 'OPAQUE',
  }), 1);
  assert.deepEqual(evaluateGltfUnlitMaterial(opaque).rgba, [1, 1, 1, 1]);
  assert.equal(evaluateGltfUnlitMaterial(opaque).discarded, false);

  const mask = prepareGltfUnlitGpuMaterialInputs(resolveSingle({
    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.5] },
    alphaMode: 'MASK',
    alphaCutoff: 0.5,
  }), 1);
  assert.equal(evaluateGltfUnlitMaterial(mask).discarded, false);
  assert.equal(evaluateGltfUnlitMaterial(mask, {
    vertexColor: [1, 1, 1, 0.99],
  }).discarded, true);
  assert.deepEqual(evaluateGltfUnlitMaterial(mask).rgba, [1, 1, 1, 1]);

  const blend = prepareGltfUnlitGpuMaterialInputs(resolveSingle({
    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.4] },
    alphaMode: 'BLEND',
    alphaCutoff: 99,
  }), 1);
  assert.equal(evaluateGltfUnlitMaterial(blend).discarded, false);
  assert.equal(evaluateGltfUnlitMaterial(blend).rgba[3], Math.fround(0.4));
});

test('fails closed for missing declarations, required unknown extensions, material-model combinations, and unsupported texture transforms', () => {
  assert.throws(() => resolveGltfUnlitMaterialDescriptors({
    materials: [{ extensions: { [KHR_MATERIALS_UNLIT]: {} } }],
  }), /must declare it in extensionsUsed/);
  assert.throws(() => resolveGltfUnlitMaterialDescriptors({
    extensionsUsed: [KHR_MATERIALS_UNLIT, 'KHR_draco_mesh_compression'],
    extensionsRequired: ['KHR_draco_mesh_compression'],
    materials: [{ extensions: { [KHR_MATERIALS_UNLIT]: {} } }],
  }), /Unsupported required glTF extension/);
  for (const extension of ['KHR_materials_clearcoat', 'KHR_materials_sheen', 'KHR_materials_transmission', 'KHR_materials_pbrSpecularGlossiness']) {
    assert.throws(() => resolveGltfUnlitMaterialDescriptors({
      extensionsUsed: [KHR_MATERIALS_UNLIT, extension],
      materials: [{ extensions: { [KHR_MATERIALS_UNLIT]: {}, [extension]: {} } }],
    }), /unsupported or incompatible material extension/);
  }
  assert.throws(() => resolveSingle({
    pbrMetallicRoughness: { baseColorTexture: { index: 0, texCoord: 1 } },
  }), /only TEXCOORD_0/);
  assert.throws(() => resolveSingle({
    pbrMetallicRoughness: { baseColorTexture: { index: 0, extensions: { KHR_texture_transform: {} } } },
  }), /extensions are unsupported/);
  assert.throws(() => resolveSingle({
    extensions: { [KHR_MATERIALS_UNLIT]: { futureParameter: 1 } },
  }), /unsupported property/);
});

test('validates core factor, alpha, and texture reference boundaries', () => {
  for (const factor of [-0.01, 1.01, NaN, Infinity, null]) {
    assert.throws(() => resolveSingle({
      pbrMetallicRoughness: { baseColorFactor: [1, 1, factor, 1] },
    }), GltfUnlitMaterialError);
  }
  assert.throws(() => resolveSingle({ alphaMode: 'INVALID' }), /alphaMode must be/);
  assert.throws(() => resolveSingle({ alphaCutoff: 0.3 }), /alphaCutoff must not be provided/);
  assert.throws(() => resolveSingle({
    pbrMetallicRoughness: { baseColorTexture: { index: 1 } },
  }), /existing textures/);
  assert.throws(() => prepareGltfUnlitGpuMaterialInputs(resolveSingle({}), -1), /textureCount/);
  assert.throws(() => evaluateGltfUnlitMaterial(
    prepareGltfUnlitGpuMaterialInputs(resolveSingle({
      pbrMetallicRoughness: { baseColorTexture: { index: 0 } },
    }), 1),
  ), /required as RGBA/);
  assert.throws(() => evaluateGltfUnlitMaterial(
    prepareGltfUnlitGpuMaterialInputs(resolveSingle({}), 1),
    { vertexColor: [1, 1, 1, 1, 1] },
  ), /VEC3 or VEC4/);
});
