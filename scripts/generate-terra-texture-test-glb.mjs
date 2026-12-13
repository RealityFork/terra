// Generate an original textured quad GLB with a 2x2 nonuniform PNG.
import { deflateSync } from 'node:zlib';
import { writeFile } from 'node:fs/promises';

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
function pngChunk(type, payload) {
  const typeBytes = new TextEncoder().encode(type);
  const chunk = new Uint8Array(12 + payload.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, payload.length, false);
  chunk.set(typeBytes, 4);
  chunk.set(payload, 8);
  view.setUint32(8 + payload.length, crc32(chunk.subarray(4, 8 + payload.length)), false);
  return chunk;
}
function makePng2x2() {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, 2, false);
  header.setUint32(4, 2, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  // Top row: vivid red, yellow. Bottom row: blue, green. Filter type 0 per row.
  const raw = new Uint8Array([
    0, 255, 24, 16, 255, 255, 220, 12, 255,
    0, 20, 64, 255, 255, 24, 232, 72, 255,
  ]);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', new Uint8Array(deflateSync(raw))), pngChunk('IEND', new Uint8Array())];
  const length = signature.length + chunks.reduce((sum, part) => sum + part.length, 0);
  const png = new Uint8Array(length);
  let offset = 0;
  png.set(signature, offset); offset += signature.length;
  for (const chunk of chunks) { png.set(chunk, offset); offset += chunk.length; }
  return png;
}

const positionBytes = new Uint8Array(4 * 3 * 4);
const positionView = new DataView(positionBytes.buffer);
const positions = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0];
positions.forEach((value, index) => positionView.setFloat32(index * 4, value, true));
const uvBytes = new Uint8Array(4 * 2 * 4);
const uvView = new DataView(uvBytes.buffer);
[0, 0, 1, 0, 1, 1, 0, 1].forEach((value, index) => uvView.setFloat32(index * 4, value, true));
const indexBytes = new Uint8Array([0, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]);
const png = makePng2x2();
const buffer = new Uint8Array(positionBytes.length + uvBytes.length + indexBytes.length + png.length);
buffer.set(positionBytes, 0);
buffer.set(uvBytes, positionBytes.length);
buffer.set(indexBytes, positionBytes.length + uvBytes.length);
buffer.set(png, positionBytes.length + uvBytes.length + indexBytes.length);

const document = {
  asset: { version: '2.0', generator: 'Terra original texture sample generator' },
  buffers: [{ byteLength: buffer.length }],
  bufferViews: [
    { buffer: 0, byteOffset: 0, byteLength: positionBytes.length },
    { buffer: 0, byteOffset: positionBytes.length, byteLength: uvBytes.length },
    { buffer: 0, byteOffset: positionBytes.length + uvBytes.length, byteLength: indexBytes.length },
    { buffer: 0, byteOffset: positionBytes.length + uvBytes.length + indexBytes.length, byteLength: png.length },
  ],
  accessors: [
    { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
    { bufferView: 1, componentType: 5126, count: 4, type: 'VEC2' },
    { bufferView: 2, componentType: 5123, count: 6, type: 'SCALAR' },
  ],
  images: [{ bufferView: 3, mimeType: 'image/png' }],
  textures: [{ source: 0 }],
  materials: [{
    name: 'Bright 2x2 base color',
    pbrMetallicRoughness: {
      baseColorFactor: [1, 1, 1, 1],
      metallicFactor: 0,
      roughnessFactor: 1,
      baseColorTexture: { index: 0, texCoord: 0 },
    },
  }],
  meshes: [{ name: 'Textured UV quad without normals', primitives: [{
    attributes: { POSITION: 0, TEXCOORD_0: 1 },
    indices: 2,
    material: 0,
  }]}],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
};
const encodedJson = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = Math.ceil(encodedJson.length / 4) * 4;
const paddedBinLength = Math.ceil(buffer.length / 4) * 4;
const totalLength = 12 + 8 + jsonLength + 8 + paddedBinLength;
const glb = new Uint8Array(totalLength);
const view = new DataView(glb.buffer);
view.setUint32(0, 0x46546c67, true);
view.setUint32(4, 2, true);
view.setUint32(8, totalLength, true);
view.setUint32(12, jsonLength, true);
view.setUint32(16, 0x4e4f534a, true);
glb.fill(0x20, 20, 20 + jsonLength);
glb.set(encodedJson, 20);
const binHeader = 20 + jsonLength;
view.setUint32(binHeader, paddedBinLength, true);
view.setUint32(binHeader + 4, 0x004e4942, true);
glb.set(buffer, binHeader + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-texture.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-texture.glb');
