import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive } from '../src/terra/viewer/animation/viewer-morph-gltf-bounds-adapter.ts';
import type { PreparedGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';

function makePrepared(): PreparedGltfGpuMorphPrimitive {
  return {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 2,
    vertexCount: 3,
    targetCount: 3,
    source: {
      positions: new Float32Array([
        -1, 0, 0,
        2, 1, 0,
        0, -2, 1,
      ]),
      normals: new Float32Array([
        0, 0, 1,
        0, 0, 1,
        0, 0, 1,
      ]),
      targets: [
        { positionDeltas: new Float32Array([
          1, 0, 0,
          -2, 1, 0,
          0.5, -1, 0,
        ]) },
        {},
        { positionDeltas: new Float32Array([
          4, -2, 0,
          -1, 2, 0,
          0, 3, -1,
        ]) },
      ],
    },
    initialWeights: new Float32Array([0, 0, 0]),
  };
}

function transform(matrix: ArrayLike<number>, x: number, y: number, z: number): [number, number, number] {
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

function assertInside(box: { min: ArrayLike<number>; max: ArrayLike<number> }, point: readonly number[]): void {
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(box.min[axis]! <= point[axis]!, 'below min axis ' + axis);
    assert.ok(box.max[axis]! >= point[axis]!, 'above max axis ' + axis);
  }
}

test('adapts prepared POSITION targets with signed weights and preserves omitted target slots', () => {
  const prepared = makePrepared();
  const updater = createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(prepared);
  assert.equal(updater.vertexCount, 3);
  assert.equal(updater.targetCount, 3);
  const weights = new Float32Array([0.5, -9, -1.25]);
  const world = new Float32Array([
    -1.5, 0.1, 0, 0,
    0.2, 2, 0.05, 0,
    0, 0.1, 0.75, 0,
    3, -4, 2, 1,
  ]);
  const bounds = updater.update(weights, world);
  const positions = prepared.source.positions;
  const first = prepared.source.targets[0]!.positionDeltas!;
  const third = prepared.source.targets[2]!.positionDeltas!;
  for (let vertex = 0; vertex < updater.vertexCount; vertex += 1) {
    const offset = vertex * 3;
    const point: [number, number, number] = [
      positions[offset]! + first[offset]! * weights[0]! + third[offset]! * weights[2]!,
      positions[offset + 1]! + first[offset + 1]! * weights[0]! + third[offset + 1]! * weights[2]!,
      positions[offset + 2]! + first[offset + 2]! * weights[0]! + third[offset + 2]! * weights[2]!,
    ];
    assertInside(bounds.local, point);
    assertInside(bounds.world, transform(world, ...point));
  }
});

test('adapter summarizes prepared arrays without retaining a vertex-sized copy', () => {
  const prepared = makePrepared();
  const positions = prepared.source.positions;
  const firstDelta = prepared.source.targets[0]!.positionDeltas!;
  const thirdDelta = prepared.source.targets[2]!.positionDeltas!;
  const updater = createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(prepared);
  // Three 3-axis boxes/workspaces and target extrema are the retained typed
  // arrays; input POSITION and target streams are summarized, not copied.
  assert.equal(updater.persistentCpuBytes, (27 + 6 * 3) * Float64Array.BYTES_PER_ELEMENT);
  assert.equal(prepared.source.positions, positions);
  assert.equal(prepared.source.targets[0]!.positionDeltas, firstDelta);
  assert.equal(prepared.source.targets[2]!.positionDeltas, thirdDelta);
  assert.throws(() => updater.update(new Float32Array([0, 0]), new Float32Array(16)), /weights/);
});

test('passes configured position, target and weight limits through and rejects malformed prepared metadata', () => {
  const prepared = makePrepared();
  assert.throws(() => createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(prepared, { maxVertices: 2 }), /vertexCount exceeds/);
  assert.throws(() => createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(prepared, { maxTargets: 2 }), /targets must be an array/);
  const updater = createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(prepared, { maxAbsWeight: 2 });
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  assert.throws(() => updater.update(new Float32Array([3, 0, 0]), identity), /weight exceeds/);

  const malformed = makePrepared() as PreparedGltfGpuMorphPrimitive & { vertexCount: number };
  malformed.vertexCount = 4;
  assert.throws(() => createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(malformed), /counts do not match/);
  const badDelta = makePrepared();
  (badDelta.source.targets[0] as { positionDeltas: Float32Array }).positionDeltas = new Float32Array(3);
  assert.throws(() => createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(badDelta), /invalid shape/);
});
