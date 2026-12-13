import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfMorphViewerPlanError,
  planGltfMorphViewerInstances,
  type GltfMorphViewerSlot,
} from '../src/terra/gltf/animation/gltf-morph-viewer-plan.ts';
import type { PreparedGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';

function slot(nodeIndex: number, overrides: Partial<GltfMorphViewerSlot> = {}): GltfMorphViewerSlot {
  return { meshIndex: 2, primitiveIndex: 1, nodeIndex, vertexCount: 3, targetCount: 2, ...overrides };
}

function primitive(nodeIndex: number | undefined): PreparedGltfGpuMorphPrimitive {
  return {
    meshIndex: 2,
    primitiveIndex: 1,
    nodeIndex,
    vertexCount: 3,
    targetCount: 2,
    source: {
      positions: new Float32Array(9),
      normals: new Float32Array(9),
      targets: [{}, {}],
    },
    initialWeights: new Float32Array([0, 0]),
  };
}

test('maps a shared mesh primitive to distinct node instances and sums exact GPU buffer budgets', () => {
  const plan = planGltfMorphViewerInstances(
    [slot(7), slot(11)],
    [primitive(11), primitive(7)],
  );

  assert.deepEqual(plan.entries.map((entry) => entry.nodeIndex), [7, 11]);
  assert.deepEqual(plan.entries.map((entry) => [entry.meshIndex, entry.primitiveIndex]), [[2, 1], [2, 1]]);
  assert.equal(plan.entries[0]!.primitive.nodeIndex, 7);
  assert.equal(plan.entries[1]!.primitive.nodeIndex, 11);
  assert.equal(plan.entries[0]!.gpuBufferBytes, 3 * 16 * 4 + 2 * 3 * 16 * 2 + 16 + 20);
  assert.equal(plan.totalGpuBufferBytes, plan.entries.reduce((sum, entry) => sum + entry.gpuBufferBytes, 0));
});

test('requires exact scene-slot coverage and matching counts', () => {
  assert.throws(
    () => planGltfMorphViewerInstances([slot(7), slot(11)], [primitive(7)]),
    /no prepared source/,
  );
  assert.throws(
    () => planGltfMorphViewerInstances([slot(7)], [primitive(7), primitive(7)]),
    /duplicate prepared/,
  );
  assert.throws(
    () => planGltfMorphViewerInstances([slot(7)], [primitive(8)]),
    /no selected-scene slot/,
  );
  assert.throws(
    () => planGltfMorphViewerInstances([slot(7, { vertexCount: 4 })], [primitive(7)]),
    /counts do not match/,
  );
});

test('requires explicit node binding for node-specific weights and rejects morph plus skin', () => {
  assert.throws(
    () => planGltfMorphViewerInstances([slot(7)], [primitive(undefined)]),
    /explicit nodeIndex/,
  );
  assert.throws(
    () => planGltfMorphViewerInstances([slot(7, { skinned: true })], [primitive(7)]),
    /morph\+skin is unsupported/,
  );
});

test('applies per-instance and aggregate GPU buffer caps before GPU creation', () => {
  const twoNodes = [slot(7), slot(11)];
  const twoPrimitives = [primitive(7), primitive(11)];
  assert.throws(
    () => planGltfMorphViewerInstances(twoNodes, twoPrimitives, { maxTargetsPerInstance: 1 }),
    /maxTargetsPerInstance/,
  );
  assert.throws(
    () => planGltfMorphViewerInstances(twoNodes, twoPrimitives, { maxGpuBytesPerInstance: 400 }),
    /maxGpuBytesPerInstance/,
  );
  assert.throws(
    () => planGltfMorphViewerInstances(twoNodes, twoPrimitives, { maxTotalGpuBytes: 800 }),
    /maxTotalGpuBytes/,
  );
  const zero = planGltfMorphViewerInstances([], [], { maxTotalGpuBytes: 0 });
  assert.deepEqual(zero.entries, []);
  assert.equal(zero.totalGpuBufferBytes, 0);
});

test('rejects malformed and non-morph slots instead of silently allowing a base-geometry fallback', () => {
  assert.throws(
    () => planGltfMorphViewerInstances([slot(-1)], [primitive(-1)]),
    GltfMorphViewerPlanError,
  );
  assert.throws(
    () => planGltfMorphViewerInstances([slot(7, { targetCount: 0 })], [primitive(7)]),
    /positive vertex and target counts/,
  );
});
