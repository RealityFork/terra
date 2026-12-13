// Generate an original animated GLB with an embedded, nonuniform 2x2 PNG.
import { writeFile } from 'node:fs/promises';
import { deflateSync } from 'node:zlib';

function align4(value) { return (value + 3) & ~3; }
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
  ihdr[8] = 8;
  ihdr[9] = 6;
  const scanlines = new Uint8Array([
    0, 248, 24, 20, 255, 255, 218, 16, 255,
    0, 16, 76, 255, 255, 32, 236, 68, 255,
  ]);
  const chunks = [
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', new Uint8Array(deflateSync(scanlines))),
    pngChunk('IEND', new Uint8Array()),
  ];
  const output = new Uint8Array(signature.length + chunks.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  output.set(signature, offset); offset += signature.length;
  for (const chunk of chunks) { output.set(chunk, offset); offset += chunk.length; }
  return output;
}
function floatBytes(values) {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setFloat32(index * 4, value, true));
  return bytes;
}
function uint16Bytes(values) {
  const bytes = new Uint8Array(values.length * 2);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setUint16(index * 2, value, true));
  return bytes;
}

const bufferViews = [];
const accessors = [];
const chunks = [];
let cursor = 0;
function appendView(bytes, alignment = 4) {
  const offset = align4(cursor);
  if (offset > cursor) chunks.push(new Uint8Array(offset - cursor));
  chunks.push(bytes);
  cursor = offset + bytes.byteLength;
  const bufferView = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength });
  return bufferView;
}
function appendAccessor(bytes, descriptor, alignment = 4) {
  const bufferView = appendView(bytes, alignment);
  const accessor = accessors.length;
  accessors.push({ bufferView, componentType: descriptor.componentType, count: descriptor.count, type: descriptor.type, ...(descriptor.min ? { min: descriptor.min } : {}), ...(descriptor.max ? { max: descriptor.max } : {}) });
  return accessor;
}

const positions = appendAccessor(floatBytes([-1, -1, 0, 1, -1, 0, 0, 1, 0]), {
  componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0],
});
const uvs = appendAccessor(floatBytes([0, 0, 1, 0, 0.5, 1]), { componentType: 5126, count: 3, type: 'VEC2' });
const indices = appendAccessor(uint16Bytes([0, 1, 2]), { componentType: 5123, count: 3, type: 'SCALAR' }, 2);
const imageView = appendView(makePng2x2(), 1);
const input = appendAccessor(floatBytes([0, 2]), {
  componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [2],
});
const output = appendAccessor(floatBytes([-0.65, 0, 0, 0.65, 0, 0]), {
  componentType: 5126, count: 2, type: 'VEC3',
});
const buffer = new Uint8Array(cursor);
let offset = 0;
for (const chunk of chunks) { buffer.set(chunk, offset); offset += chunk.byteLength; }

const document = {
  asset: { version: '2.0', generator: 'Terra animated texture sample generator' },
  buffers: [{ byteLength: buffer.byteLength }],
  bufferViews,
  accessors,
  images: [{ bufferView: imageView, mimeType: 'image/png' }],
  textures: [{ source: 0 }],
  materials: [{
    name: 'Animated bright base color',
    pbrMetallicRoughness: {
      baseColorFactor: [1, 1, 1, 1],
      metallicFactor: 0,
      roughnessFactor: 1,
      baseColorTexture: { index: 0 },
    },
  }],
  meshes: [{ name: 'Animated textured triangle', primitives: [{
    attributes: { POSITION: positions, TEXCOORD_0: uvs },
    indices,
    material: 0,
  }]}],
  nodes: [{ name: 'Texture test animated node', mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
  animations: [{
    name: 'Sweep',
    samplers: [{ input, output, interpolation: 'LINEAR' }],
    channels: [{ sampler: 0, target: { node: 0, path: 'translation' } }],
  }],
};
const json = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = align4(json.byteLength);
const binLength = align4(buffer.byteLength);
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
glb.set(buffer, binHeader + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-animated-texture.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-animated-texture.glb');
