// Produce a separate animated-texture GLB that is eligible for viewer cluster culling.
// The original animated-texture sample remains unchanged and exercises direct fallback.
import { readFile, writeFile } from 'node:fs/promises';

const source = await readFile(new URL('../tests/fixtures/public/terra-test-animated-texture.glb', import.meta.url));
const sourceView = new DataView(source.buffer, source.byteOffset, source.byteLength);
if (sourceView.getUint32(0, true) !== 0x46546c67 || sourceView.getUint32(4, true) !== 2) {
  throw new Error('Expected a GLB 2.0 animated-texture source');
}
const jsonLength = sourceView.getUint32(12, true);
if (sourceView.getUint32(16, true) !== 0x4e4f534a) throw new Error('Source GLB JSON chunk is missing');
const document = JSON.parse(new TextDecoder().decode(source.subarray(20, 20 + jsonLength)));
const binHeader = 20 + jsonLength;
const binLength = sourceView.getUint32(binHeader, true);
if (sourceView.getUint32(binHeader + 4, true) !== 0x004e4942) throw new Error('Source GLB BIN chunk is missing');
const declaredBufferLength = document.buffers?.[0]?.byteLength;
if (!Number.isSafeInteger(declaredBufferLength) || declaredBufferLength < 0 || declaredBufferLength > binLength) {
  throw new Error('Source GLB buffer declaration does not fit its BIN chunk');
}
if (!Array.isArray(document.meshes) || document.meshes.length !== 1 ||
    !Array.isArray(document.meshes[0].primitives) || document.meshes[0].primitives.length !== 1) {
  throw new Error('Expected exactly one mesh primitive in the animated-texture source');
}
const primitive = document.meshes[0].primitives[0];
const positionAccessorIndex = primitive.attributes?.POSITION;
const positionAccessor = document.accessors?.[positionAccessorIndex];
if (!Number.isSafeInteger(positionAccessor?.count) || positionAccessor.count < 3 ||
    positionAccessor.componentType !== 5126 || positionAccessor.type !== 'VEC3') {
  throw new Error('Source primitive must have a FLOAT VEC3 POSITION accessor');
}
if (primitive.attributes.NORMAL !== undefined) throw new Error('Source animated-texture sample already has NORMAL');

const sourceBin = source.subarray(binHeader + 8, binHeader + 8 + declaredBufferLength);
const normalOffset = (declaredBufferLength + 3) & ~3;
const normalValues = new Float32Array(positionAccessor.count * 3);
for (let vertex = 0; vertex < positionAccessor.count; vertex += 1) {
  normalValues[vertex * 3 + 2] = 1;
}
const normalBytes = new Uint8Array(normalValues.buffer);
const outputBin = new Uint8Array(normalOffset + normalBytes.byteLength);
outputBin.set(sourceBin);
outputBin.set(normalBytes, normalOffset);

const normalBufferView = document.bufferViews.length;
document.bufferViews.push({
  buffer: 0,
  byteOffset: normalOffset,
  byteLength: normalBytes.byteLength,
});
const normalAccessor = document.accessors.length;
document.accessors.push({
  bufferView: normalBufferView,
  componentType: 5126,
  count: positionAccessor.count,
  type: 'VEC3',
});
primitive.attributes.NORMAL = normalAccessor;
document.buffers[0].byteLength = outputBin.byteLength;

const json = new TextEncoder().encode(JSON.stringify(document));
const paddedJsonLength = (json.byteLength + 3) & ~3;
const paddedBinLength = (outputBin.byteLength + 3) & ~3;
const totalLength = 12 + 8 + paddedJsonLength + 8 + paddedBinLength;
const glb = new Uint8Array(totalLength);
const outputView = new DataView(glb.buffer);
outputView.setUint32(0, 0x46546c67, true);
outputView.setUint32(4, 2, true);
outputView.setUint32(8, totalLength, true);
outputView.setUint32(12, paddedJsonLength, true);
outputView.setUint32(16, 0x4e4f534a, true);
glb.fill(0x20, 20, 20 + paddedJsonLength);
glb.set(json, 20);
const outputBinHeader = 20 + paddedJsonLength;
outputView.setUint32(outputBinHeader, paddedBinLength, true);
outputView.setUint32(outputBinHeader + 4, 0x004e4942, true);
glb.set(outputBin, outputBinHeader + 8);
await writeFile(new URL('../tests/fixtures/public/terra-test-animated-texture-cluster.glb', import.meta.url), glb);
console.log('Generated tests/fixtures/public/terra-test-animated-texture-cluster.glb');
