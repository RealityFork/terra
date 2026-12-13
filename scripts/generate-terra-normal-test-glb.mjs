// Generate an original side-by-side normal-map comparison GLB.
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
function makeNormalPng(rgba) {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, 2, false);
  header.setUint32(4, 2, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const scanlines = new Uint8Array([
    0, ...rgba, ...rgba,
    0, ...rgba, ...rgba,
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
    bufferView, componentType, count, type,
    ...(min === undefined ? {} : { min }),
    ...(max === undefined ? {} : { max }),
  });
  return index;
}

const position = appendAccessor(
  floatBytes([-0.8, -0.8, 0, 0.8, -0.8, 0, 0.8, 0.8, 0, -0.8, 0.8, 0]),
  5126, 4, 'VEC3', [-0.8, -0.8, 0], [0.8, 0.8, 0],
);
const normal = appendAccessor(floatBytes([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), 5126, 4, 'VEC3');
const tangent = appendAccessor(floatBytes([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]), 5126, 4, 'VEC4');
const uv = appendAccessor(floatBytes([0, 0, 1, 0, 1, 1, 0, 1]), 5126, 4, 'VEC2');
const indices = appendAccessor(uint16Bytes([0, 1, 2, 0, 2, 3]), 5123, 6, 'SCALAR');
// Flat (0,0,1) versus an angled (-0.65,+0.55,+0.52) tangent-space normal.
const flatPngView = appendView(makeNormalPng([128, 128, 255, 255]));
const tiltedPngView = appendView(makeNormalPng([45, 198, 194, 255]));
const buffer = new Uint8Array(cursor);
let bufferCursor = 0;
for (const chunk of chunks) { buffer.set(chunk, bufferCursor); bufferCursor += chunk.byteLength; }

const commonPbr = {
  baseColorFactor: [0.9, 0.9, 0.9, 1],
  metallicFactor: 0,
  roughnessFactor: 0.42,
};
const commonAttributes = { POSITION: position, NORMAL: normal, TANGENT: tangent, TEXCOORD_0: uv };
const document = {
  asset: { version: '2.0', generator: 'Terra side-by-side normal-map comparison' },
  buffers: [{ byteLength: buffer.byteLength }],
  bufferViews,
  accessors,
  images: [
    { bufferView: flatPngView, mimeType: 'image/png' },
    { bufferView: tiltedPngView, mimeType: 'image/png' },
  ],
  textures: [{ source: 0 }, { source: 1 }],
  materials: [
    {
      name: 'Flat normal reference',
      pbrMetallicRoughness: commonPbr,
      normalTexture: { index: 0, scale: 1 },
    },
    {
      name: 'Tilted normal, same surface factors',
      pbrMetallicRoughness: commonPbr,
      normalTexture: { index: 1, scale: 1 },
    },
  ],
  meshes: [
    { name: 'Flat normal reference plane', primitives: [{
      attributes: commonAttributes, indices, material: 0,
    }]},
    { name: 'Tilted normal comparison plane', primitives: [{
      attributes: commonAttributes, indices, material: 1,
    }]},
  ],
  nodes: [
    { name: 'Flat normal plane', mesh: 0, translation: [-0.92, 0, 0] },
    { name: 'Tilted normal plane (mirrored)', mesh: 1, translation: [0.92, 0, 0], scale: [-1, 1, 1] },
  ],
  scenes: [{ nodes: [0, 1] }],
  scene: 0,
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
await writeFile(new URL('../tests/fixtures/public/terra-test-normal.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-normal.glb');
