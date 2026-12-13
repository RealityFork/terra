// Generate three alpha-mask planes: texture alpha below, above, and factor-adjusted below cutoff.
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
function solidAlphaPng(alpha) {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, 2, false);
  header.setUint32(4, 2, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const row = [0, 255, 255, 255, alpha, 255, 255, 255, alpha];
  const raw = new Uint8Array([...row, ...row]);
  const chunks = [
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', new Uint8Array(deflateSync(raw))),
    pngChunk('IEND', new Uint8Array()),
  ];
  const result = new Uint8Array(signature.length + chunks.reduce((sum, chunk) => sum + chunk.length, 0));
  let offset = 0;
  result.set(signature, offset);
  offset += signature.length;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }
  return result;
}
function floats(values) {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => view.setFloat32(index * 4, value, true));
  return bytes;
}
function uint16(values) {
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
  cursor = offset + bytes.length;
  const index = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.length });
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
  floats([-0.48, -0.48, 0, 0.48, -0.48, 0, 0.48, 0.48, 0, -0.48, 0.48, 0]),
  5126, 4, 'VEC3', [-0.48, -0.48, 0], [0.48, 0.48, 0],
);
const normal = appendAccessor(floats([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), 5126, 4, 'VEC3');
const uv = appendAccessor(floats([0, 0, 32, 0, 32, 32, 0, 32]), 5126, 4, 'VEC2', [0, 0], [32, 32]);
const indices = appendAccessor(uint16([0, 1, 2, 0, 2, 3]), 5123, 6, 'SCALAR');
const belowImage = appendView(solidAlphaPng(102)); // 0.4, below default 0.5
const aboveImage = appendView(solidAlphaPng(204)); // 0.8, above default 0.5
const payload = new Uint8Array(cursor);
let payloadOffset = 0;
for (const chunk of chunks) {
  payload.set(chunk, payloadOffset);
  payloadOffset += chunk.length;
}
const meshes = [
  { name: 'Below alpha cutoff', material: 0 },
  { name: 'Above alpha cutoff', material: 1 },
  { name: 'Factor alpha below cutoff', material: 2 },
].map(({ name, material }) => ({
  name,
  primitives: [{
    attributes: { POSITION: position, NORMAL: normal, TEXCOORD_0: uv },
    indices,
    material,
  }],
}));
const document = {
  asset: { version: '2.0', generator: 'Terra original alpha mask test generator' },
  buffers: [{ byteLength: payload.length }],
  bufferViews,
  accessors,
  images: [
    { bufferView: belowImage, mimeType: 'image/png' },
    { bufferView: aboveImage, mimeType: 'image/png' },
  ],
  samplers: [{ magFilter: 9729, minFilter: 9987, wrapS: 10497, wrapT: 10497 }],
  textures: [{ sampler: 0, source: 0 }, { sampler: 0, source: 1 }],
  materials: [
    {
      name: 'Texture alpha below default cutoff',
      alphaMode: 'MASK',
      pbrMetallicRoughness: { baseColorFactor: [1, 0.2, 0.2, 1], metallicFactor: 0, roughnessFactor: 0.85, baseColorTexture: { index: 0 } },
    },
    {
      name: 'Texture alpha above default cutoff',
      alphaMode: 'MASK',
      pbrMetallicRoughness: { baseColorFactor: [0.2, 1, 0.2, 1], metallicFactor: 0, roughnessFactor: 0.85, baseColorTexture: { index: 1 } },
    },
    {
      name: 'Base factor alpha lowers combined opacity',
      alphaMode: 'MASK',
      alphaCutoff: 0.5,
      pbrMetallicRoughness: { baseColorFactor: [0.2, 0.2, 1, 0.5], metallicFactor: 0, roughnessFactor: 0.85, baseColorTexture: { index: 1 } },
    },
  ],
  meshes,
  nodes: [
    { name: 'Below cutoff plane', mesh: 0, translation: [-1.2, 0, 0] },
    { name: 'Above cutoff plane', mesh: 1, translation: [0, 0, 0] },
    { name: 'Factor alpha plane', mesh: 2, translation: [1.2, 0, 0] },
  ],
  scenes: [{ nodes: [0, 1, 2] }],
  scene: 0,
};
const json = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = align4(json.length);
const binLength = align4(payload.length);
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
glb.set(payload, binHeader + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-alpha-mask.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-alpha-mask.glb');
