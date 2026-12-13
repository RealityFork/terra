import { KHR_TEXTURE_TRANSFORM } from '../../../../src/terra/gltf/materials/gltf-texture-transform.ts';

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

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
  const output = new Uint8Array(12 + data.length);
  const view = new DataView(output.buffer);
  view.setUint32(0, data.length, false);
  output.set(typeBytes, 4);
  output.set(data, 8);
  const crcData = new Uint8Array(typeBytes.length + data.length);
  crcData.set(typeBytes);
  crcData.set(data, typeBytes.length);
  view.setUint32(8 + data.length, crc32(crcData), false);
  return output;
}

function createPatternPng(): Uint8Array {
  const width = 4;
  const height = 4;
  const rgba = new Uint8Array(width * height * 4);
  const colors = [
    [255, 24, 20, 255], [255, 24, 20, 255], [24, 230, 40, 255], [24, 230, 40, 255],
    [255, 24, 20, 255], [255, 24, 20, 255], [24, 230, 40, 255], [24, 230, 40, 255],
    [24, 48, 255, 255], [24, 48, 255, 255], [255, 220, 24, 255], [255, 220, 24, 255],
    [24, 48, 255, 255], [24, 48, 255, 255], [255, 220, 24, 255], [255, 220, 24, 255],
  ];
  colors.forEach((color, index) => rgba.set(color, index * 4));
  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const rowBytes = width * 4 + 1;
  const raw = new Uint8Array(rowBytes * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * rowBytes] = 0;
    raw.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), y * rowBytes + 1);
  }
  const deflate = new Uint8Array(2 + 5 + raw.length + 4);
  deflate.set([0x78, 0x01, 0x01, raw.length & 255, raw.length >>> 8]);
  const complement = (~raw.length) & 0xffff;
  deflate[5] = complement & 255;
  deflate[6] = complement >>> 8;
  deflate.set(raw, 7);
  let a = 1;
  let b = 0;
  for (const value of raw) { a = (a + value) % 65521; b = (b + a) % 65521; }
  new DataView(deflate.buffer).setUint32(7 + raw.length, ((b << 16) | a) >>> 0, false);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', deflate), pngChunk('IEND', new Uint8Array())];
  const output = new Uint8Array(8 + chunks.reduce((sum, chunk) => sum + chunk.length, 0));
  output.set([137, 80, 78, 71, 13, 10, 26, 10]);
  let offset = 8;
  for (const chunk of chunks) { output.set(chunk, offset); offset += chunk.length; }
  return output;
}

function packGlb(document: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(binary.length);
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
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(binary, binHeader + 8);
  return bytes;
}

export function buildViewerTextureTransformFixtureGlb(): Uint8Array {
  const png = createPatternPng();
  const positions = new Float32Array([
    -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0,
  ]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const texcoords = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  const positionBytes = new Uint8Array(positions.buffer);
  const normalBytes = new Uint8Array(normals.buffer);
  const uvBytes = new Uint8Array(texcoords.buffer);
  const indexBytes = new Uint8Array(indices.buffer);
  const positionOffset = 0;
  const normalOffset = positionOffset + positionBytes.length;
  const uvOffset = normalOffset + normalBytes.length;
  const indexOffset = uvOffset + uvBytes.length;
  const imageOffset = align4(indexOffset + indexBytes.length);
  const binary = new Uint8Array(align4(imageOffset + png.length));
  binary.set(positionBytes, positionOffset);
  binary.set(normalBytes, normalOffset);
  binary.set(uvBytes, uvOffset);
  binary.set(indexBytes, indexOffset);
  binary.set(png, imageOffset);
  return packGlb({
    asset: { version: '2.0', generator: 'Terra base-color KHR_texture_transform viewer fixture' },
    extensionsUsed: [KHR_TEXTURE_TRANSFORM],
    buffers: [{ byteLength: imageOffset + png.length }],
    bufferViews: [
      { buffer: 0, byteOffset: positionOffset, byteLength: positionBytes.length, target: 34962 },
      { buffer: 0, byteOffset: normalOffset, byteLength: normalBytes.length, target: 34962 },
      { buffer: 0, byteOffset: uvOffset, byteLength: uvBytes.length, target: 34962 },
      { buffer: 0, byteOffset: indexOffset, byteLength: indexBytes.length, target: 34963 },
      { buffer: 0, byteOffset: imageOffset, byteLength: png.length },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 4, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 4, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: 6, type: 'SCALAR', min: [0], max: [3] },
    ],
    images: [{ bufferView: 4, mimeType: 'image/png' }],
    samplers: [{ magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 }],
    textures: [{ source: 0, sampler: 0 }],
    materials: [{
      pbrMetallicRoughness: {
        baseColorFactor: [1, 1, 1, 1],
        baseColorTexture: {
          index: 0,
          texCoord: 0,
          extensions: {
            [KHR_TEXTURE_TRANSFORM]: { offset: [0.25, 0.25], rotation: Math.PI / 2, scale: [0.5, 0.5] },
          },
        },
        metallicFactor: 0,
        roughnessFactor: 1,
      },
    }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  }, binary);
}
