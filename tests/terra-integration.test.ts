import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AnimationPlayer, Node, normalizeGltfMaterialParameters, parseGLB, prepareAnimationSampler, readAccessor,
} from '../src/terra/index.ts';

// Self-contained minimal fixture created here so the test does not depend on an external asset.
function makeFixture(): ArrayBuffer {
  const binary = new Uint8Array(76);
  const data = new DataView(binary.buffer);
  const position = [0, 0, 0, 1, 0, 0, 0, 1, 0];
  position.forEach((value, index) => data.setFloat32(index * 4, value, true));
  [0, 1, 2].forEach((value, index) => data.setUint16(36 + index * 2, value, true));
  [0, 1].forEach((value, index) => data.setFloat32(44 + index * 4, value, true));
  [0, 0, 0, 2, 0, 0].forEach((value, index) => data.setFloat32(52 + index * 4, value, true));
  const json = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 36 },
      { buffer: 0, byteOffset: 36, byteLength: 6 },
      { buffer: 0, byteOffset: 44, byteLength: 8 },
      { buffer: 0, byteOffset: 52, byteLength: 24 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR' },
      { bufferView: 2, componentType: 5126, count: 2, type: 'SCALAR' },
      { bufferView: 3, componentType: 5126, count: 2, type: 'VEC3' },
    ],
  };
  const jsonData = new TextEncoder().encode(JSON.stringify(json));
  const padded = Math.ceil(jsonData.length / 4) * 4;
  const length = 12 + 8 + padded + 8 + binary.length;
  const result = new ArrayBuffer(length);
  const bytes = new Uint8Array(result);
  const view = new DataView(result);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, length, true);
  view.setUint32(12, padded, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + padded);
  bytes.set(jsonData, 20);
  const binOffset = 20 + padded;
  view.setUint32(binOffset, binary.length, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(binary, binOffset + 8);
  return result;
}

test('Terra modules decode geometry and apply a sampled transform to a scene node', () => {
  const container = parseGLB(makeFixture());
  assert.ok(container.bin);
  const buffers = [container.bin];
  const positions = readAccessor(container.json, buffers, 0);
  const indices = readAccessor(container.json, buffers, 1);
  const time = readAccessor(container.json, buffers, 2);
  const translations = readAccessor(container.json, buffers, 3);
  assert.deepEqual(Array.from(positions.values), [0, 0, 0, 1, 0, 0, 0, 1, 0]);
  assert.deepEqual(Array.from(indices.values), [0, 1, 2]);

  const sampler = prepareAnimationSampler({
    input: time.values, output: translations.values, targetPath: 'translation',
  });
  const material = normalizeGltfMaterialParameters({ pbrMetallicRoughness: { metallicFactor: 0.7 } });
  assert.equal(material.pbrMetallicRoughness.metallicFactor, 0.7);
  const root = new Node('root');
  const child = new Node('mesh');
  root.add(child);
  const player = new AnimationPlayer({
    node: child, channels: [{ targetPath: 'translation', sampler }],
  });
  player.update(0.5);
  assert.equal(child.worldMatrix[12], 1);
});
