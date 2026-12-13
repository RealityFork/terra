// Generate an original quad GLB with a shared sRGB albedo and linear MR image.
import { deflateSync } from 'node:zlib';
import { writeFile } from 'node:fs/promises';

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
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, 2, false);
  view.setUint32(4, 2, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  // RGBA rows: R and A are intentionally irrelevant to MR; G/B vary strongly.
  const scanlines = new Uint8Array([
    0, 250, 38, 8, 255, 18, 225, 250, 255,
    0, 238, 225, 20, 255, 240, 30, 236, 255,
  ]);
  const chunks = [
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', new Uint8Array(deflateSync(scanlines))),
    pngChunk('IEND', new Uint8Array()),
  ];
  const output = new Uint8Array(signature.length + chunks.reduce((sum, chunk) => sum + chunk.length, 0));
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

const chunks = [];
const bufferViews = [];
const accessors = [];
let cursor = 0;
function appendView(bytes) {
  const offset = align4(cursor);
  if (offset > cursor) chunks.push(new Uint8Array(offset - cursor));
  chunks.push(bytes);
  cursor = offset + bytes.byteLength;
  const index = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength });
  return index;
}
function appendAccessor(bytes, componentType, count, type, min, max) {
  const bufferView = appendView(bytes);
  const index = accessors.length;
  accessors.push({
    bufferView,
    componentType,
    count,
    type,
    ...(min === undefined ? {} : { min }),
    ...(max === undefined ? {} : { max }),
  });
  return index;
}

const positionAccessor = appendAccessor(
  floatBytes([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
  5126, 4, 'VEC3', [-1, -1, 0], [1, 1, 0],
);
const uvAccessor = appendAccessor(floatBytes([0, 0, 1, 0, 1, 1, 0, 1]), 5126, 4, 'VEC2');
const indexAccessor = appendAccessor(uint16Bytes([0, 1, 2, 0, 2, 3]), 5123, 6, 'SCALAR');
const pngView = appendView(makePng2x2());

const buffer = new Uint8Array(cursor);
let bufferCursor = 0;
for (const chunk of chunks) { buffer.set(chunk, bufferCursor); bufferCursor += chunk.byteLength; }

const document = {
  asset: { version: '2.0', generator: 'Terra metallic-roughness sample generator' },
  buffers: [{ byteLength: buffer.byteLength }],
  bufferViews,
  accessors,
  images: [{ bufferView: pngView, mimeType: 'image/png' }],
  textures: [{ source: 0 }, { source: 0 }],
  materials: [{
    name: 'Shared image with separate color-space uses',
    pbrMetallicRoughness: {
      baseColorFactor: [0.82, 0.9, 1, 1],
      metallicFactor: 0.85,
      roughnessFactor: 0.72,
      baseColorTexture: { index: 0, texCoord: 0 },
      metallicRoughnessTexture: { index: 1, texCoord: 0 },
    },
  }],
  meshes: [{ name: 'Four-zone textured quad', primitives: [{
    attributes: { POSITION: positionAccessor, TEXCOORD_0: uvAccessor },
    indices: indexAccessor,
    material: 0,
  }]}],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
};
const encodedJson = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = align4(encodedJson.byteLength);
const binLength = align4(buffer.byteLength);
const totalLength = 12 + 8 + jsonLength + 8 + binLength;
const glb = new Uint8Array(totalLength);
const header = new DataView(glb.buffer);
header.setUint32(0, 0x46546c67, true);
header.setUint32(4, 2, true);
header.setUint32(8, totalLength, true);
header.setUint32(12, jsonLength, true);
header.setUint32(16, 0x4e4f534a, true);
glb.fill(0x20, 20, 20 + jsonLength);
glb.set(encodedJson, 20);
const binHeader = 20 + jsonLength;
header.setUint32(binHeader, binLength, true);
header.setUint32(binHeader + 4, 0x004e4942, true);
glb.set(buffer, binHeader + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-metalrough.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-metalrough.glb');
