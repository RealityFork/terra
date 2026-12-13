import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildMorphAnimationDemoGLB } from './support/terra/fixtures/gltf-morph-demo.ts';
import {
  prepareGltfMorphWeightsChannel,
  sampleLoopedGltfMorphWeightsChannel,
} from '../src/terra/gltf/animation/gltf-morph-weights-animation.ts';

function rewriteGlb(
  glb: Uint8Array,
  mutate: (document: Record<string, any>, binary: Uint8Array) => void,
): Uint8Array {
  const parsed = parseGLB(glb);
  if (parsed.bin === undefined) throw new Error('expected BIN chunk');
  mutate(parsed.json as Record<string, any>, parsed.bin);
  const jsonBytes = new TextEncoder().encode(JSON.stringify(parsed.json));
  const jsonLength = (jsonBytes.byteLength + 3) & ~3;
  const binLength = (parsed.bin.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const result = new Uint8Array(totalLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(parsed.bin, binHeader + 8);
  return result;
}

test('looped morph weights wrap absolute channel time with a nonzero first key', () => {
  const shiftedGlb = rewriteGlb(buildMorphAnimationDemoGLB(), (document, binary) => {
    const accessor = document.accessors[7];
    accessor.min = [1];
    accessor.max = [3];
    const bufferView = document.bufferViews[accessor.bufferView];
    const offset = bufferView.byteOffset ?? 0;
    const view = new DataView(binary.buffer, binary.byteOffset, binary.byteLength);
    view.setFloat32(offset, 1, true);
    view.setFloat32(offset + 4, 2, true);
    view.setFloat32(offset + 8, 3, true);
  });
  const parsed = parseGLB(shiftedGlb);
  assert.ok(parsed.bin);
  const channel = prepareGltfMorphWeightsChannel(parsed.json, [parsed.bin], {
    animationIndex: 0,
    nodeIndex: 0,
    meshIndex: 0,
  });

  assert.equal(channel.startTime, 1);
  assert.equal(channel.duration, 3);
  assert.deepEqual([...sampleLoopedGltfMorphWeightsChannel(channel, 0)], [-0.5, 0.25]);
  assert.deepEqual([...sampleLoopedGltfMorphWeightsChannel(channel, 0.5)], [0.25, 0.625]);
  assert.deepEqual([...sampleLoopedGltfMorphWeightsChannel(channel, 2)], [-0.5, 0.25],
    'elapsed time equal to the channel span wraps to its nonzero first key');
  assert.deepEqual([...sampleLoopedGltfMorphWeightsChannel(channel, 2.25)], [-0.125, 0.4375]);
  assert.deepEqual([...sampleLoopedGltfMorphWeightsChannel(channel, -0.25)], [0.0625, Math.fround(0.775)],
    'negative elapsed time wraps backward within the same absolute key interval');
});
