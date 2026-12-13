// Generate a fully self-contained animated GLB with a static opaque backing plane and two overlapping straight-alpha planes.
import { writeFile } from 'node:fs/promises';

function align4(value) { return (value + 3) & ~3; }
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

function appendAccessor(values, componentType, components, type, min, max) {
  const bytesPerComponent = componentType === 5126 ? 4 : 2;
  const bytes = new Uint8Array(values.length * bytesPerComponent);
  const view = new DataView(bytes.buffer);
  values.forEach((value, index) => {
    if (componentType === 5126) view.setFloat32(index * 4, value, true);
    else view.setUint16(index * 2, value, true);
  });
  const bufferView = appendView(bytes);
  const index = accessors.length;
  accessors.push({
    bufferView,
    componentType,
    count: values.length / components,
    type,
    ...(min === undefined ? {} : { min }),
    ...(max === undefined ? {} : { max }),
  });
  return index;
}

const position = appendAccessor(
  [-0.8, -0.8, 0, 0.8, -0.8, 0, 0.8, 0.8, 0, -0.8, 0.8, 0],
  5126, 3, 'VEC3', [-0.8, -0.8, 0], [0.8, 0.8, 0],
);
const normal = appendAccessor([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 5126, 3, 'VEC3');
const tangent = appendAccessor([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1], 5126, 4, 'VEC4');
const texcoord = appendAccessor([0, 0, 1, 0, 1, 1, 0, 1], 5126, 2, 'VEC2');
const indices = appendAccessor([0, 1, 2, 0, 2, 3], 5123, 1, 'SCALAR');
const times = appendAccessor([0, 1, 2], 5126, 1, 'SCALAR', [0], [2]);
const redTranslations = appendAccessor([0, 0, -0.5, 0, 0, 0, 0, 0, 0.5], 5126, 3, 'VEC3');

const primitive = (material) => ({
  attributes: { POSITION: position, NORMAL: normal, TANGENT: tangent, TEXCOORD_0: texcoord },
  indices,
  material,
  mode: 4,
});
const meshes = [
  { name: 'Opaque gray backing', primitives: [primitive(0)] },
  { name: 'Animated transparent red plane', primitives: [primitive(1)] },
  { name: 'Static transparent blue plane', primitives: [primitive(2)] },
];

const payload = new Uint8Array(cursor);
let payloadCursor = 0;
for (const chunk of chunks) {
  payload.set(chunk, payloadCursor);
  payloadCursor += chunk.byteLength;
}

const document = {
  asset: { version: '2.0', generator: 'Terra animated BLEND sample generator' },
  buffers: [{ byteLength: payload.byteLength }],
  bufferViews,
  accessors,
  materials: [
    {
      name: 'Opaque neutral backdrop',
      pbrMetallicRoughness: { baseColorFactor: [0.34, 0.34, 0.34, 1], metallicFactor: 0, roughnessFactor: 1 },
    },
    {
      name: 'Half-transparent red',
      alphaMode: 'BLEND',
      pbrMetallicRoughness: { baseColorFactor: [1, 0.035, 0.018, 0.54], metallicFactor: 0, roughnessFactor: 1 },
    },
    {
      name: 'Half-transparent blue',
      alphaMode: 'BLEND',
      pbrMetallicRoughness: { baseColorFactor: [0.02, 0.08, 1, 0.54], metallicFactor: 0, roughnessFactor: 1 },
    },
  ],
  meshes,
  nodes: [
    { name: 'Opaque backing', mesh: 0, translation: [0, 0, -0.9] },
    { name: 'Animated red layer crosses through blue', mesh: 1, translation: [0, 0, -0.5] },
    { name: 'Blue layer', mesh: 2, translation: [0, 0, 0] },
  ],
  scenes: [{ nodes: [0, 1, 2] }],
  scene: 0,
  animations: [{
    name: 'Red layer moves from behind to in front',
    samplers: [{ input: times, output: redTranslations, interpolation: 'LINEAR' }],
    channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
  }],
};

const json = new TextEncoder().encode(JSON.stringify(document));
const jsonLength = align4(json.byteLength);
const binLength = align4(payload.byteLength);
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

await writeFile(new URL('../tests/fixtures/public/terra-test-blend-animation.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-blend-animation.glb');
