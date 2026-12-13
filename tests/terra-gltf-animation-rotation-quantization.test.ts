import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfAnimation } from '../src/terra/gltf/animation/gltf-animation.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

type SignedRotationComponentType = 5120 | 5122;

function fixture(
  componentType: SignedRotationComponentType,
  outputValues: readonly number[],
  interpolation: 'LINEAR' | 'CUBICSPLINE',
) {
  const input = new Uint8Array(8);
  const inputView = new DataView(input.buffer);
  inputView.setFloat32(0, 0, true);
  inputView.setFloat32(4, 2, true);

  const componentBytes = componentType === 5120 ? 1 : 2;
  const output = new Uint8Array(outputValues.length * componentBytes);
  const outputView = new DataView(output.buffer);
  outputValues.forEach((value, index) => {
    if (componentType === 5120) outputView.setInt8(index, value);
    else outputView.setInt16(index * 2, value, true);
  });

  const binary = new Uint8Array(input.length + output.length);
  binary.set(input);
  binary.set(output, input.length);
  return {
    gltf: {
      asset: { version: '2.0' },
      buffers: [{ byteLength: binary.length }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: input.length },
        { buffer: 0, byteOffset: input.length, byteLength: output.length },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [2] },
        { bufferView: 1, componentType, normalized: true, count: outputValues.length / 4, type: 'VEC4' },
      ],
      nodes: [{}],
      animations: [{
        samplers: [{ input: 0, output: 1, interpolation }],
        channels: [{ sampler: 0, target: { node: 0, path: 'rotation' } }],
      }],
    },
    buffers: [binary],
  };
}

function sampleMatrix(componentType: SignedRotationComponentType, output: readonly number[], interpolation: 'LINEAR' | 'CUBICSPLINE') {
  const data = fixture(componentType, output, interpolation);
  const node = new Node('quantized rotation');
  prepareGltfAnimation(data.gltf, data.buffers, new Map([[0, node]])).update(1);
  return node.localMatrix;
}

function close(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number): void {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    assert.ok(
      Math.abs(actual[i]! - expected[i]!) <= tolerance,
      'matrix component ' + i + ': expected ' + expected[i] + ', got ' + actual[i],
    );
  }
}

test('signed normalized minima decode to -1 and integer LINEAR follows the short quaternion arc', () => {
  const expectedHalfTurnAroundNegativeX = new Float32Array([
    1, 0, 0, 0,
    0, 0, -1, 0,
    0, 1, 0, 0,
    0, 0, 0, 1,
  ]);
  const byteMinimum = sampleMatrix(5120, [
    0, 0, 0, 127,
    -128, 0, 0, 0,
  ], 'LINEAR');
  close(byteMinimum, expectedHalfTurnAroundNegativeX, 2e-6);

  const shortMinimum = sampleMatrix(5122, [
    0, 0, 0, 32767,
    -32768, 0, 0, 0,
  ], 'LINEAR');
  close(shortMinimum, expectedHalfTurnAroundNegativeX, 2e-6);

  const antipodal = sampleMatrix(5120, [
    0, 0, 0, 127,
    0, 0, 0, -127,
  ], 'LINEAR');
  close(antipodal, new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]), 2e-6);
});

test('normalized SHORT CUBICSPLINE decodes nonzero tangents and scales them by key duration', () => {
  const decodedEndpoint = 23170 / 32767;
  const decodedTangent = 16384 / 32767;
  const rawZ = 0.5 * decodedEndpoint + 0.5 * decodedTangent;
  const rawW = 0.5 + 0.5 * decodedEndpoint;
  const length = Math.hypot(rawZ, rawW);
  const z = rawZ / length;
  const w = rawW / length;
  const diagonal = 1 - 2 * z * z;
  const offDiagonal = 2 * z * w;
  const expected = new Float32Array([
    diagonal, offDiagonal, 0, 0,
    -offDiagonal, diagonal, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);

  const actual = sampleMatrix(5122, [
    0, 0, 0, 0,       0, 0, 0, 32767, 0, 0, 16384, 0,
    0, 0, -16384, 0,  0, 0, 23170, 23170, 0, 0, 0, 0,
  ], 'CUBICSPLINE');
  close(actual, expected, 2e-6);
});
