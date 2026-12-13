// Generate a self-contained original GLB for linear occlusion texture checks.
import { deflateSync } from 'node:zlib';
import { writeFile } from 'node:fs/promises';

const align4 = (value) => (value + 3) & ~3;

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) {
      crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(name, payload) {
  const nameBytes = new TextEncoder().encode(name);
  const bytes = new Uint8Array(12 + payload.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, payload.length, false);
  bytes.set(nameBytes, 4);
  bytes.set(payload, 8);
  view.setUint32(8 + payload.length, crc32(bytes.subarray(4, 8 + payload.length)), false);
  return bytes;
}

function makeOcclusionPng() {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const header = new Uint8Array(13);
  const view = new DataView(header.buffer);
  view.setUint32(0, 1, false);
  view.setUint32(4, 1, false);
  header[8] = 8;
  header[9] = 6;
  // Linear R is exactly 128/255; G/B are chosen independently of AO.
  const scanline = new Uint8Array([0, 128, 48, 24, 255]);
  const chunks = [
    pngChunk('IHDR', header),
    pngChunk('IDAT', new Uint8Array(deflateSync(scanline))),
    pngChunk('IEND', new Uint8Array()),
  ];
  const size = signature.length + chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const png = new Uint8Array(size);
  let offset = 0;
  png.set(signature, offset); offset += signature.length;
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

const sourceParts = [];
const bufferViews = [];
let cursor = 0;
function addView(bytes) {
  const aligned = align4(cursor);
  if (aligned !== cursor) sourceParts.push(new Uint8Array(aligned - cursor));
  sourceParts.push(bytes);
  const viewIndex = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: aligned, byteLength: bytes.byteLength });
  cursor = aligned + bytes.byteLength;
  return viewIndex;
}

const positions = floats([-1, -1, 0, 3, -1, 0, -1, 3, 0]);
const normals = floats([0, 0, 1, 0, 0, 1, 0, 0, 1]);
const tangents = floats([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
const uvs = floats([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
const positionView = addView(positions);
const normalView = addView(normals);
const tangentView = addView(tangents);
const uvView = addView(uvs);
const imageView = addView(makeOcclusionPng());
const bin = new Uint8Array(cursor);
let binOffset = 0;
for (const part of sourceParts) {
  bin.set(part, binOffset);
  binOffset += part.byteLength;
}

const accessors = [
  { bufferView: positionView, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [3, 3, 0] },
  { bufferView: normalView, componentType: 5126, count: 3, type: 'VEC3' },
  { bufferView: tangentView, componentType: 5126, count: 3, type: 'VEC4' },
  { bufferView: uvView, componentType: 5126, count: 3, type: 'VEC2' },
];

const document = {
  asset: { version: '2.0', generator: 'Terra linear occlusion fixture generator' },
  buffers: [{ byteLength: bin.byteLength }],
  bufferViews,
  accessors,
  images: [{ bufferView: imageView, mimeType: 'image/png' }],
  samplers: [{ magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 }],
  textures: [{ source: 0, sampler: 0 }],
  materials: [{
    name: 'Linear R occlusion, strength 1',
    pbrMetallicRoughness: {
      baseColorFactor: [0.8, 0.62, 0.42, 1],
      metallicFactor: 0,
      roughnessFactor: 0.5,
    },
    emissiveFactor: [0.12, 0.07, 0.03],
    occlusionTexture: { index: 0, strength: 1 },
  }],
  meshes: [{
    name: 'Occlusion test triangle',
    primitives: [{
      attributes: { POSITION: 0, NORMAL: 1, TANGENT: 2, TEXCOORD_0: 3 },
      material: 0,
    }],
  }],
  nodes: [{ name: 'Occlusion test node', mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
};

const json = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = align4(json.byteLength);
const binLength = align4(bin.byteLength);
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
glb.set(bin, binHeader + 8);

await writeFile(new URL('../tests/fixtures/public/terra-test-occlusion.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-occlusion.glb');
