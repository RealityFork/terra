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
  const chunk = new Uint8Array(12 + data.byteLength);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.byteLength, false);
  chunk.set(typeBytes, 4);
  chunk.set(data, 8);
  const crcInput = new Uint8Array(typeBytes.byteLength + data.byteLength);
  crcInput.set(typeBytes);
  crcInput.set(data, typeBytes.byteLength);
  view.setUint32(8 + data.byteLength, crc32(crcInput), false);
  return chunk;
}

function encodeRgbaPng(width: number, height: number, pixels: Uint8Array): Uint8Array {
  if (pixels.byteLength !== width * height * 4) throw new Error('RGBA pixel count does not match PNG dimensions');
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const header = new Uint8Array(13);
  const headerView = new DataView(header.buffer);
  headerView.setUint32(0, width, false);
  headerView.setUint32(4, height, false);
  header[8] = 8;
  header[9] = 6;
  const rowBytes = width * 4 + 1;
  const raw = new Uint8Array(rowBytes * height);
  for (let row = 0; row < height; row += 1) {
    raw[row * rowBytes] = 0;
    raw.set(pixels.subarray(row * width * 4, (row + 1) * width * 4), row * rowBytes + 1);
  }
  const zlib = new Uint8Array(2 + 5 + raw.byteLength + 4);
  zlib.set([0x78, 0x01, 0x01, raw.byteLength & 255, raw.byteLength >>> 8], 0);
  const inverseLength = (~raw.byteLength) & 0xffff;
  zlib[5] = inverseLength & 255;
  zlib[6] = inverseLength >>> 8;
  zlib.set(raw, 7);
  let a = 1;
  let b = 0;
  for (const value of raw) { a = (a + value) % 65521; b = (b + a) % 65521; }
  new DataView(zlib.buffer).setUint32(7 + raw.byteLength, ((b << 16) | a) >>> 0, false);
  const chunks = [pngChunk('IHDR', header), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array(0))];
  const output = new Uint8Array(signature.byteLength + chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0));
  let offset = 0;
  output.set(signature, offset); offset += signature.byteLength;
  for (const chunk of chunks) { output.set(chunk, offset); offset += chunk.byteLength; }
  return output;
}

export function buildViewerPbrTextureUvFixtureGlb(
  options: { readonly metallicRoughnessTexCoord?: 0 | 1 } = {},
): Uint8Array {
  const positions = new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]);
  const uvs = new Float32Array([0, 0, 2, 0, 0, 2]);
  const uv1s = new Float32Array([0.5, 0, 2.5, 0, 0.5, 2]);
  const metallicRoughnessPng = encodeRgbaPng(2, 2, new Uint8Array([
    255, 0, 0, 255, 255, 255, 0, 255,
    255, 0, 255, 255, 255, 255, 255, 255,
  ]));
  const emissivePng = encodeRgbaPng(2, 2, new Uint8Array([
    0, 0, 0, 255, 255, 0, 0, 255,
    0, 255, 0, 255, 0, 0, 255, 255,
  ]));
  const uvOffset = align4(positions.byteLength);
  const uv1Offset = align4(uvOffset + uvs.byteLength);
  const image0Offset = align4(uv1Offset + uv1s.byteLength);
  const image1Offset = align4(image0Offset + metallicRoughnessPng.byteLength);
  const bin = new Uint8Array(align4(image1Offset + emissivePng.byteLength));
  bin.set(new Uint8Array(positions.buffer), 0);
  bin.set(new Uint8Array(uvs.buffer), uvOffset);
  bin.set(new Uint8Array(uv1s.buffer), uv1Offset);
  bin.set(metallicRoughnessPng, image0Offset);
  bin.set(emissivePng, image1Offset);

  const document = {
    asset: { version: '2.0', generator: 'Terra MR/emissive UV transform fixture' },
    extensionsUsed: [KHR_TEXTURE_TRANSFORM],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: uvOffset, byteLength: uvs.byteLength, target: 34962 },
      { buffer: 0, byteOffset: uv1Offset, byteLength: uv1s.byteLength, target: 34962 },
      { buffer: 0, byteOffset: image0Offset, byteLength: metallicRoughnessPng.byteLength },
      { buffer: 0, byteOffset: image1Offset, byteLength: emissivePng.byteLength },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [3, 3, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
    ],
    images: [
      { bufferView: 3, mimeType: 'image/png' },
      { bufferView: 4, mimeType: 'image/png' },
    ],
    textures: [{ source: 0 }, { source: 1 }],
    materials: [{
      emissiveFactor: [1, 1, 1],
      pbrMetallicRoughness: {
        metallicRoughnessTexture: {
          index: 0,
          texCoord: options.metallicRoughnessTexCoord ?? 0,
          extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [0.5, 0], scale: [1, 1], rotation: 0 } },
        },
      },
      emissiveTexture: {
        index: 1,
        extensions: { [KHR_TEXTURE_TRANSFORM]: { offset: [0, 0.5], scale: [1, 1], rotation: 0 } },
      },
    }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1, TEXCOORD_1: 2 }, material: 0 }] }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(bin.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(bin, binHeader + 8);
  return glb;
}
