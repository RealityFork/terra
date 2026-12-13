import assert from 'node:assert/strict';
import test from 'node:test';
import {
  generateGltfTangents,
  generateGltfTangentsWithSeams,
  GltfTangentGenerationError,
} from '../src/terra/gltf/gltf-tangents.ts';

const planePositions = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0];
const planeNormals = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
const planeIndices = [0, 1, 2, 0, 2, 3];

function vector(tangents: Float32Array, vertex: number): number[] {
  return Array.from(tangents.slice(vertex * 4, vertex * 4 + 4));
}

test('builds an orthogonal right-handed tangent frame for ordinary indexed UVs', () => {
  const result = generateGltfTangents({
    positions: planePositions,
    normals: planeNormals,
    texcoords: [0, 0, 1, 0, 1, 1, 0, 1],
    indices: planeIndices,
  });
  for (let vertex = 0; vertex < 4; vertex += 1) {
    const tangent = vector(result, vertex);
    assert.ok(Math.abs(tangent[0]! - 1) < 1e-6);
    assert.ok(Math.abs(tangent[1]!) < 1e-6);
    assert.ok(Math.abs(tangent[2]!) < 1e-6);
    assert.equal(tangent[3], 1);
    const normal = planeNormals.slice(vertex * 3, vertex * 3 + 3);
    assert.ok(Math.abs(tangent[0]! * normal[0]! + tangent[1]! * normal[1]! + tangent[2]! * normal[2]!) < 1e-6);
  }
  assert.deepEqual(
    generateGltfTangents({
      positions: planePositions,
      normals: planeNormals,
      texcoords: [0, 0, 1, 0, 1, 1, 0, 1],
      indices: planeIndices,
    }),
    result,
    'same input yields byte-for-byte deterministic Float32 output',
  );
});

test('mirrored UVs produce reversed tangent direction and negative handedness', () => {
  const result = generateGltfTangents({
    positions: planePositions,
    normals: planeNormals,
    texcoords: [1, 0, 0, 0, 0, 1, 1, 1],
    indices: planeIndices,
  });
  for (let vertex = 0; vertex < 4; vertex += 1) {
    const tangent = vector(result, vertex);
    assert.ok(Math.abs(tangent[0]! + 1) < 1e-6);
    assert.ok(Math.abs(tangent[1]!) < 1e-6);
    assert.equal(tangent[3], -1);
  }
});

test('preserves explicitly split indexed UV seams with independent tangent frames', () => {
  const positions = [
    0, 0, 0, 1, 0, 0, 1, 1, 0,
    0, 0, 0, 1, 0, 0, 1, 1, 0,
  ];
  const normals = Array.from({ length: 6 }, () => [0, 0, 1]).flat();
  const texcoords = [
    0, 0, 1, 0, 1, 1,
    1, 0, 0, 0, 0, 1,
  ];
  const result = generateGltfTangents({
    positions,
    normals,
    texcoords,
    indices: [0, 1, 2, 3, 4, 5],
  });
  assert.equal(vector(result, 0)[3], 1);
  assert.ok(Math.abs(vector(result, 0)[0]! - 1) < 1e-6);
  assert.equal(vector(result, 3)[3], -1);
  assert.ok(Math.abs(vector(result, 3)[0]! + 1) < 1e-6);
});

test('splits only vertices shared by mirrored UV charts for skinned import', () => {
  const result = generateGltfTangentsWithSeams({
    positions: planePositions,
    normals: planeNormals,
    texcoords: [0, 0, 1, 0, 1, 1, 0, -1],
    indices: planeIndices,
  });
  assert.deepEqual(result.sourceVertices, [0, 1, 2, 3, 0, 2]);
  assert.deepEqual([...result.indices], [0, 1, 2, 4, 5, 3]);
  assert.equal(vector(result.tangents, 0)[3], 1);
  assert.equal(vector(result.tangents, 4)[3], -1);
});

test('rejects a shared indexed vertex whose incident UV charts disagree on handedness', () => {
  assert.throws(
    () => generateGltfTangents({
      positions: [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
      normals: [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
      texcoords: [0, 0, 1, 0, 1, 1, 0, -1],
      indices: planeIndices,
    }),
    (error: unknown) => error instanceof GltfTangentGenerationError &&
      /conflicting handedness.*split the vertex at the seam/.test(error.message),
  );
});

test('rejects degenerate UV mappings and degenerate triangle geometry explicitly', () => {
  const shared = {
    positions: planePositions,
    normals: planeNormals,
    indices: planeIndices,
  };
  assert.throws(
    () => generateGltfTangents({ ...shared, texcoords: [0, 0, 1, 0, 2, 0, 0, 1] }),
    /degenerate UV coordinates/,
  );
  assert.throws(
    () => generateGltfTangents({
      positions: [0, 0, 0, 1, 0, 0, 2, 0, 0],
      normals: [0, 0, 1, 0, 0, 1, 0, 0, 1],
      texcoords: [0, 0, 1, 0, 0, 1],
      indices: [0, 1, 2],
    }),
    /degenerate geometry/,
  );
});

test('rejects missing and invalid per-vertex basis data', () => {
  assert.throws(
    () => generateGltfTangents({
      positions: [0, 0, 0, 1, 0, 0, 0, 1, 0],
      normals: [0, 0, 1, 0, 0, 1, 0, 0, 1],
      texcoords: [0, 0, 1, 0, 0, 1],
      indices: [0, 1, 3],
    }),
    /outside the vertex range/,
  );
  assert.throws(
    () => generateGltfTangents({
      positions: [0, 0, 0, 1, 0, 0, 0, 1, 0],
      normals: [0, 0, 0, 0, 0, 1, 0, 0, 1],
      texcoords: [0, 0, 1, 0, 0, 1],
      indices: [0, 1, 2],
    }),
    /normal at vertex 0 has no direction/,
  );
});
