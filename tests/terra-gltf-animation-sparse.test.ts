import assert from 'node:assert/strict';
import test from 'node:test';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { prepareSceneAnimations } from '../src/terra/gltf/animation/gltf-animated-scene.ts';

function makeSparseRotationFixture() {
  // Four tightly packed views: input sparse indices/values, then output
  // sparse indices/normalized-U8 values. Each view obeys accessor alignment.
  const binary = new Uint8Array(24);
  const view = new DataView(binary.buffer);
  binary.set([0, 1], 0);
  view.setFloat32(4, 0, true);
  view.setFloat32(8, 2, true);
  binary.set([0, 1], 12);
  binary.set([0, 0, 0, 255, 0, 0, 255, 0], 16);

  const gltf = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 2 },
      { buffer: 0, byteOffset: 4, byteLength: 8 },
      { buffer: 0, byteOffset: 12, byteLength: 2 },
      { buffer: 0, byteOffset: 16, byteLength: 8 },
    ],
    accessors: [
      {
        componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [2],
        sparse: {
          count: 2,
          indices: { bufferView: 0, componentType: 5121 },
          values: { bufferView: 1 },
        },
      },
      {
        componentType: 5121, normalized: true, count: 2, type: 'VEC4',
        sparse: {
          count: 2,
          indices: { bufferView: 2, componentType: 5121 },
          values: { bufferView: 3 },
        },
      },
    ],
    nodes: [{}],
    scenes: [{ nodes: [0] }],
    scene: 0,
    animations: [{
      samplers: [{ input: 0, output: 1, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 0, path: 'rotation' } }],
    }],
  };
  return { gltf, binary };
}

test('animation decodes sparse FLOAT times and sparse normalized integer quaternion outputs', () => {
  const { gltf, binary } = makeSparseRotationFixture();
  const scene = importGltfScene(gltf);
  const node = scene.getNode(0)!;
  const [clip] = prepareSceneAnimations(gltf, [binary], scene);

  assert.equal(clip!.duration, 2);
  clip!.update(1);
  const expected = new Float32Array([
    0, 1, 0, 0,
    -1, 0, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
  // The sampled quaternion is a 90-degree Z rotation.
  for (let index = 0; index < 16; index += 1) {
    assert.ok(Math.abs(node.localMatrix[index]! - expected[index]!) <= 1e-5,
      `matrix component ${index}: expected ${expected[index]}, got ${node.localMatrix[index]}`);
  }
});

test('animation rejects out-of-range sparse input indices before sampling', () => {
  const { gltf, binary } = makeSparseRotationFixture();
  const corrupt = binary.slice();
  corrupt[1] = 2;
  assert.throws(
    () => prepareSceneAnimations(gltf, [corrupt], importGltfScene(gltf)),
    /sparse index 2 is out of range/,
  );
});
