// Generate an original high-frequency mipmap GLB sample for the Terra viewer.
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

function makeCheckerPng() {
  const width = 8;
  const height = 8;
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, width, false);
  header.setUint32(4, height, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const raw = new Uint8Array(height * (1 + width * 4));
  for (let y = 0; y < height; y += 1) {
    const row = y * (1 + width * 4);
    raw[row] = 0;
    for (let x = 0; x < width; x += 1) {
      const offset = row + 1 + x * 4;
      const cyan = (x + y) % 2 === 0;
      raw[offset] = cyan ? 0 : 255;
      raw[offset + 1] = cyan ? 230 : 24;
      raw[offset + 2] = cyan ? 255 : 12;
      raw[offset + 3] = 255;
    }
  }
  const chunks = [
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', new Uint8Array(deflateSync(raw))),
    pngChunk('IEND', new Uint8Array()),
  ];
  const png = new Uint8Array(signature.length + chunks.reduce((sum, chunk) => sum + chunk.length, 0));
  let offset = 0;
  png.set(signature, offset);
  offset += signature.length;
  for (const chunk of chunks) {
    png.set(chunk, offset);
    offset += chunk.length;
  }
  return png;
}

function floats(values) {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setFloat32(index * 4, value, true));
  return bytes;
}

const positions = floats([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
const normals = floats([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
const uvs = floats([0, 0, 64, 0, 64, 64, 0, 64]);
const indices = new Uint8Array([0, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]);
const png = makeCheckerPng();
const chunks = [positions, normals, uvs, indices, png];
const offsets = [];
let payloadSize = 0;
for (const chunk of chunks) {
  payloadSize = (payloadSize + 3) & ~3;
  offsets.push(payloadSize);
  payloadSize += chunk.length;
}
const payload = new Uint8Array(payloadSize);
chunks.forEach((chunk, index) => payload.set(chunk, offsets[index]));

const document = {
  asset: { version: '2.0', generator: 'Terra original mipmap texture sample generator' },
  buffers: [{ byteLength: payload.byteLength }],
  bufferViews: [
    { buffer: 0, byteOffset: offsets[0], byteLength: positions.length },
    { buffer: 0, byteOffset: offsets[1], byteLength: normals.length },
    { buffer: 0, byteOffset: offsets[2], byteLength: uvs.length },
    { buffer: 0, byteOffset: offsets[3], byteLength: indices.length },
    { buffer: 0, byteOffset: offsets[4], byteLength: png.length },
  ],
  accessors: [
    { bufferView: 0, componentType: 5126, count: 4, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
    { bufferView: 1, componentType: 5126, count: 4, type: 'VEC3' },
    { bufferView: 2, componentType: 5126, count: 4, type: 'VEC2', min: [0, 0], max: [64, 64] },
    { bufferView: 3, componentType: 5123, count: 6, type: 'SCALAR' },
  ],
  images: [{ bufferView: 4, mimeType: 'image/png' }],
  samplers: [{ magFilter: 9729, minFilter: 9987, wrapS: 10497, wrapT: 10497 }],
  textures: [{ sampler: 0, source: 0 }],
  materials: [{
    name: 'High frequency cyan and orange checker',
    pbrMetallicRoughness: {
      baseColorFactor: [1, 1, 1, 1],
      metallicFactor: 0,
      roughnessFactor: 1,
      baseColorTexture: { index: 0, texCoord: 0 },
    },
  }],
  meshes: [{ name: 'Mipmap minification quad', primitives: [{
    attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 },
    indices: 3,
    material: 0,
  }]}],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
};
const json = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = (json.length + 3) & ~3;
const binLength = (payload.length + 3) & ~3;
const totalLength = 12 + 8 + jsonLength + 8 + binLength;
const glb = new Uint8Array(totalLength);
const glbView = new DataView(glb.buffer);
glbView.setUint32(0, 0x46546c67, true);
glbView.setUint32(4, 2, true);
glbView.setUint32(8, totalLength, true);
glbView.setUint32(12, jsonLength, true);
glbView.setUint32(16, 0x4e4f534a, true);
glb.fill(0x20, 20, 20 + jsonLength);
glb.set(json, 20);
const binHeader = 20 + jsonLength;
glbView.setUint32(binHeader, binLength, true);
glbView.setUint32(binHeader + 4, 0x004e4942, true);
glb.set(payload, binHeader + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-mipmap.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-mipmap.glb');
