import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL,
  CLUSTER_INDEX_COMPACTION_WGSL,
  ClusterIndexCompactionError,
  buildCpuCompactReference,
  prepareCompactIndexLayout,
} from '../src/terra/geometry/cluster-index-compaction.ts';
import type { ClusterCullInput, FrustumPlane } from '../src/terra/geometry/cluster-cull-gpu.ts';

const boxPlanes: readonly FrustumPlane[] = [
  [1, 0, 0, 1], [-1, 0, 0, 1],
  [0, 1, 0, 1], [0, -1, 0, 1],
  [0, 0, 1, 0], [0, 0, -1, 1],
];

const source = new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7, 8]);
const clusters: readonly ClusterCullInput[] = [
  { center: [-0.5, 0, 0.5], radius: 0.1, firstIndex: 0, indexCount: 3 },
  { center: [2, 0, 0.5], radius: 0.1, firstIndex: 3, indexCount: 3 },
  { center: [0.5, 0, 0.5], radius: 0.1, firstIndex: 6, indexCount: 3 },
];

test('prepares a full contiguous source partition and computes a CPU oracle from packed f32 data', () => {
  const layout = prepareCompactIndexLayout(source, clusters, boxPlanes);
  assert.equal(layout.sourceIndexCount, 9);
  assert.equal(layout.outputCapacityIndexCount, source.length);
  assert.equal(layout.clusterCount, 3);
  const reference = buildCpuCompactReference(source, layout);
  assert.deepEqual(reference.visibleClusterIndices, [0, 2]);
  assert.deepEqual([...reference.compactedIndices], [0, 1, 2, 6, 7, 8]);
});

test('CPU oracle identifies zero, all, and partial visibility cases', () => {
  const hidden = clusters.map((cluster, i) => ({
    ...cluster,
    center: [3 + i, 0, 0.5] as const,
  }));
  const all = clusters.map((cluster) => ({
    ...cluster,
    center: [0, 0, 0.5] as const,
  }));
  assert.deepEqual(
    buildCpuCompactReference(source, prepareCompactIndexLayout(source, hidden, boxPlanes)).visibleClusterIndices,
    [],
  );
  assert.deepEqual(
    buildCpuCompactReference(source, prepareCompactIndexLayout(source, all, boxPlanes)).visibleClusterIndices,
    [0, 1, 2],
  );
  assert.deepEqual(
    buildCpuCompactReference(source, prepareCompactIndexLayout(source, clusters, boxPlanes)).visibleClusterIndices,
    [0, 2],
  );
});

test('rejects incomplete, overlapping, misaligned, and undersized compact partitions', () => {
  assert.throws(() => prepareCompactIndexLayout(source, [], boxPlanes), ClusterIndexCompactionError);
  assert.throws(() => prepareCompactIndexLayout(source, [
    clusters[0]!, { ...clusters[1]!, firstIndex: 4 }, clusters[2]!,
  ], boxPlanes), /contiguous/);
  assert.throws(() => prepareCompactIndexLayout(source, [
    clusters[0]!, { ...clusters[1]!, indexCount: 4 }, clusters[2]!,
  ], boxPlanes), /multiple of three/);
  assert.throws(() => prepareCompactIndexLayout(source, clusters.slice(0, 2), boxPlanes), /cover every source/);
  assert.throws(() => prepareCompactIndexLayout(source, clusters, boxPlanes, 6), /cover the full source/);
  assert.throws(() => prepareCompactIndexLayout(new Uint32Array([0, 1]), [
    { center: [0, 0, 0], radius: 1, firstIndex: 0, indexCount: 2 },
  ], boxPlanes), /triangle indices/);
  assert.throws(() => buildCpuCompactReference(new Uint32Array(6), prepareCompactIndexLayout(source, clusters, boxPlanes)), /does not match/);
});

test('f32 sphere packing expands radius to enclose the original center, and tangency stays visible', () => {
  const almostTangent: readonly ClusterCullInput[] = [
    { center: [-1.00001, 0, 0.5], radius: 0.00001, firstIndex: 0, indexCount: 9 },
  ];
  const layout = prepareCompactIndexLayout(source, almostTangent, boxPlanes);
  const view = new DataView(layout.clusterBytes.buffer, layout.clusterBytes.byteOffset, layout.clusterBytes.byteLength);
  const x = view.getFloat32(0, true);
  const radius = view.getFloat32(12, true);
  assert.ok(Math.abs(x + 1.00001) <= radius);
  assert.deepEqual(buildCpuCompactReference(source, layout).visibleClusterIndices, [0]);
  assert.match(CLUSTER_INDEX_COMPACTION_WGSL, /radius \* length\(plane\.xyz\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_WGSL, /magnitude \* 0\.000001/);
});

test('GPU path reserves/copies in one pass and finalizes in a separate pass with fail-closed overflow', () => {
  assert.match(CLUSTER_INDEX_COMPACTION_WGSL, /atomicAdd\(&compactCount, source\.draw\.y\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_WGSL, /atomicStore\(&overflowFlag, 1u\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /commands\.values\[0\]\.indexCount = select\(count, 0u, overflowed\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /commands\.values\[0\]\.instanceCount = select\(1u, 0u, overflowed \|\| count == 0u\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /firstIndex = 0u/);
  assert.match(CLUSTER_INDEX_COMPACTION_WGSL, /binding\(4\) var<storage, read_write> compactCount: atomic<u32>/);
  assert.match(CLUSTER_INDEX_COMPACTION_WGSL, /binding\(5\) var<storage, read_write> overflowFlag: atomic<u32>/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /binding\(1\) var<storage, read_write> compactCount: atomic<u32>/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /binding\(2\) var<storage, read_write> overflowFlag: atomic<u32>/);
});
