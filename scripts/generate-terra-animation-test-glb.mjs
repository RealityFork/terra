// Derive a small original GLB with one looping translation channel.
import { readFile, writeFile } from 'node:fs/promises';

const source = await readFile(new URL('../tests/fixtures/public/terra-test.glb', import.meta.url));
const input = new DataView(source.buffer, source.byteOffset, source.byteLength);
const sourceJsonLength = input.getUint32(12, true);
const document = JSON.parse(new TextDecoder().decode(source.subarray(20, 20 + sourceJsonLength)));
const binHeader = 20 + sourceJsonLength;
const binLength = input.getUint32(binHeader, true);
const original = source.subarray(binHeader + 8, binHeader + 8 + binLength);
const binary = new Uint8Array(binLength + 12 + 36);
binary.set(original);
const data = new DataView(binary.buffer);
[0, 1, 2].forEach((value, index) => data.setFloat32(binLength + index * 4, value, true));
[-1.4, 0, 0, 1.4, 0, 0, -1.4, 0, 0].forEach((value, index) =>
  data.setFloat32(binLength + 12 + index * 4, value, true));
document.buffers[0].byteLength = binary.length;
document.bufferViews.push(
  { buffer: 0, byteOffset: binLength, byteLength: 12 },
  { buffer: 0, byteOffset: binLength + 12, byteLength: 36 },
);
document.accessors.push(
  { bufferView: 1, componentType: 5126, count: 3, type: 'SCALAR', min: [0], max: [2] },
  { bufferView: 2, componentType: 5126, count: 3, type: 'VEC3' },
);
document.nodes = [{ mesh: 0 }];
document.scenes = [{ nodes: [0] }];
document.scene = 0;
document.animations = [{
  name: 'Side-to-side',
  samplers: [{ input: 1, output: 2, interpolation: 'LINEAR' }],
  channels: [{ sampler: 0, target: { node: 0, path: 'translation' } }],
}];
const json = new TextEncoder().encode(JSON.stringify(document));
const paddedJson = Math.ceil(json.length / 4) * 4;
const length = 12 + 8 + paddedJson + 8 + binary.length;
const output = new Uint8Array(length);
const view = new DataView(output.buffer);
view.setUint32(0, 0x46546c67, true);
view.setUint32(4, 2, true);
view.setUint32(8, length, true);
view.setUint32(12, paddedJson, true);
view.setUint32(16, 0x4e4f534a, true);
output.fill(0x20, 20, 20 + paddedJson);
output.set(json, 20);
const offset = 20 + paddedJson;
view.setUint32(offset, binary.length, true);
view.setUint32(offset + 4, 0x004e4942, true);
output.set(binary, offset + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-animation.glb', import.meta.url), output);
console.log('Generated tests/fixtures/public/terra-test-animation.glb');
