// Generate an original procedural octahedron GLB for local Terra testing.
import { writeFile } from 'node:fs/promises';

const faces = [
  [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
  [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
  [[0, 1, 0], [0, 0, -1], [-1, 0, 0]],
  [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
  [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
  [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
  [[0, -1, 0], [-1, 0, 0], [0, 0, -1]],
  [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
];
const vertices = faces.flat(2);
const binary = new Uint8Array(vertices.length * 4);
const binView = new DataView(binary.buffer);
vertices.forEach((value, index) => binView.setFloat32(index * 4, value, true));
const document = {
  asset: { version: '2.0', generator: 'Terra test geometry generator' },
  buffers: [{ byteLength: binary.length }],
  bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: binary.length }],
  accessors: [{ bufferView: 0, componentType: 5126, count: 24, type: 'VEC3', min: [-1, -1, -1], max: [1, 1, 1] }],
  materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.18, 0.65, 0.8, 1], metallicFactor: 0.35, roughnessFactor: 0.32 } }],
  meshes: [{ name: 'Terra test octahedron', primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
  scene: 0,
};
const encoded = new TextEncoder().encode(JSON.stringify(document));
const paddedJson = Math.ceil(encoded.length / 4) * 4;
const total = 12 + 8 + paddedJson + 8 + binary.length;
const glb = new Uint8Array(total);
const view = new DataView(glb.buffer);
view.setUint32(0, 0x46546c67, true);
view.setUint32(4, 2, true);
view.setUint32(8, total, true);
view.setUint32(12, paddedJson, true);
view.setUint32(16, 0x4e4f534a, true);
glb.fill(0x20, 20, 20 + paddedJson);
glb.set(encoded, 20);
const binOffset = 20 + paddedJson;
view.setUint32(binOffset, binary.length, true);
view.setUint32(binOffset + 4, 0x004e4942, true);
glb.set(binary, binOffset + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test.glb');
