// Derive a small original two-instance GLB from the generated Terra geometry.
import { readFile, writeFile } from 'node:fs/promises';

const source = await readFile(new URL('../tests/fixtures/public/terra-test.glb', import.meta.url));
const input = new DataView(source.buffer, source.byteOffset, source.byteLength);
const jsonLength = input.getUint32(12, true);
const document = JSON.parse(new TextDecoder().decode(source.subarray(20, 20 + jsonLength)));
const binHeader = 20 + jsonLength;
const binLength = input.getUint32(binHeader, true);
const bin = source.subarray(binHeader + 8, binHeader + 8 + binLength);
document.nodes = [
  { mesh: 0, translation: [-1.4, 0, 0] },
  { mesh: 0, translation: [1.4, 0, 0], scale: [0.65, 1.2, 0.8] },
];
document.scenes = [{ nodes: [0, 1] }];
document.scene = 0;
const json = new TextEncoder().encode(JSON.stringify(document));
const paddedJson = Math.ceil(json.length / 4) * 4;
const length = 12 + 8 + paddedJson + 8 + bin.length;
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
view.setUint32(offset, bin.length, true);
view.setUint32(offset + 4, 0x004e4942, true);
output.set(bin, offset + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-instances.glb', import.meta.url), output);
console.log('Generated tests/fixtures/public/terra-test-instances.glb');
