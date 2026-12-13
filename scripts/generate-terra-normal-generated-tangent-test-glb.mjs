// Generate an original glTF normal-map sample with NORMAL and UV but no TANGENT.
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
  const name = new TextEncoder().encode(type);
  const chunk = new Uint8Array(12 + payload.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, payload.length, false);
  chunk.set(name, 4);
  chunk.set(payload, 8);
  view.setUint32(8 + payload.length, crc32(chunk.subarray(4, 8 + payload.length)), false);
  return chunk;
}
function makeNormalPng() {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const header = new Uint8Array(13);
  const view = new DataView(header.buffer);
  view.setUint32(0, 2, false);
  view.setUint32(4, 2, false);
  header[8] = 8;
  header[9] = 6;
  const pixel = [205, 128, 218, 255]; // noticeably tilted tangent-space normal, linear data
  const scanlines = new Uint8Array([0, ...pixel, ...pixel, 0, ...pixel, ...pixel]);
  const chunks = [
    pngChunk('IHDR', header),
    pngChunk('IDAT', new Uint8Array(deflateSync(scanlines))),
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

const position = appendAccessor(
  floats([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
  5126, 4, 'VEC3', [-1, -1, 0], [1, 1, 0],
);
const normal = appendAccessor(floats([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), 5126, 4, 'VEC3');
const texcoord = appendAccessor(floats([0, 0, 1, 0, 1, 1, 0, 1]), 5126, 4, 'VEC2');
const indices = appendAccessor(uint16([0, 1, 2, 0, 2, 3]), 5123, 6, 'SCALAR');
const normalImage = appendView(makeNormalPng());
const payload = new Uint8Array(cursor);
let payloadOffset = 0;
for (const chunk of chunks) {
  payload.set(chunk, payloadOffset);
  payloadOffset += chunk.byteLength;
}
const document = {
  asset: { version: '2.0', generator: 'Terra experimental generated tangent sample' },
  buffers: [{ byteLength: payload.byteLength }],
  bufferViews,
  accessors,
  images: [{ bufferView: normalImage, mimeType: 'image/png' }],
  textures: [{ source: 0 }],
  materials: [{
    name: 'Normal map without authored tangents',
    pbrMetallicRoughness: {
      baseColorFactor: [0.85, 0.86, 0.9, 1],
      metallicFactor: 0,
      roughnessFactor: 0.48,
    },
    normalTexture: { index: 0, scale: 1 },
  }],
  meshes: [{ name: 'One indexed plane', primitives: [{
    attributes: { POSITION: position, NORMAL: normal, TEXCOORD_0: texcoord },
    indices,
    material: 0,
  }]}],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
};
const json = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = align4(json.length);
const binLength = align4(payload.length);
const totalLength = 12 + 8 + jsonLength + 8 + binLength;
const glb = new Uint8Array(totalLength);
const container = new DataView(glb.buffer);
container.setUint32(0, 0x46546c67, true);
container.setUint32(4, 2, true);
container.setUint32(8, totalLength, true);
container.setUint32(12, jsonLength, true);
container.setUint32(16, 0x4e4f534a, true);
glb.fill(0x20, 20, 20 + jsonLength);
glb.set(json, 20);
const binHeader = 20 + jsonLength;
container.setUint32(binHeader, binLength, true);
container.setUint32(binHeader + 4, 0x004e4942, true);
glb.set(payload, binHeader + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-normal-generated-tangent.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-normal-generated-tangent.glb');
