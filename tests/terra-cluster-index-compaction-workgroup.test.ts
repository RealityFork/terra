import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CLUSTER_INDEX_COMPACTION_WORKGROUP_SIZE,
  CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL,
  createClusterIndexWorkgroupCompactionResources,
  validateClusterWorkgroupDispatchCount,
} from '../src/terra/geometry/cluster-index-compaction-workgroup.ts';
import { CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL } from '../src/terra/geometry/cluster-index-compaction.ts';

test('experimental shader uses one 64-lane workgroup and exactly one lane-zero reservation per cluster', () => {
  assert.equal(CLUSTER_INDEX_COMPACTION_WORKGROUP_SIZE, 64);
  assert.match(CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL, /@compute @workgroup_size\(64\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL, /if \(lane == 0u\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL, /atomicAdd\(&compactCount, source\.draw\.y\)/);
  assert.equal(
    CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL.match(/atomicAdd\(&compactCount/g)?.length,
    1,
  );
});

test('every invocation crosses the workgroup barrier before cull returns or copy work', () => {
  const barrierIndex = CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL.indexOf('workgroupBarrier();');
  const afterBarrier = CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL.slice(barrierIndex);
  assert.ok(barrierIndex > 0, 'barrier is present');
  assert.match(afterBarrier, /if \(groupVisible == 0u\)\s*\{\s*return;/);
  assert.match(afterBarrier, /for \(var localIndex = lane; localIndex < indexCount; localIndex = localIndex \+ 64u\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL, /groupVisible = 0u/);
});

test('fail-closed finalize retains zero-draw behavior and storage atomics use read_write access', () => {
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /binding\(1\) var<storage, read_write> compactCount: atomic<u32>/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /binding\(2\) var<storage, read_write> overflowFlag: atomic<u32>/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /indexCount = select\(count, 0u, overflowed\)/);
  assert.match(CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL, /instanceCount = select\(1u, 0u, overflowed \|\| count == 0u\)/);
});

test('host validates the full cluster dispatch count and keeps finalize in a separate pass', () => {
  assert.doesNotThrow(() => validateClusterWorkgroupDispatchCount(5000, 5000));
  assert.throws(() => validateClusterWorkgroupDispatchCount(5000, 4096), /maxComputeWorkgroupsPerDimension/);
  assert.throws(() => validateClusterWorkgroupDispatchCount(0, 4096), /positive safe integers/);
  assert.match(createClusterIndexWorkgroupCompactionResources.toString(), /dispatchWorkgroups\(layout\.clusterCount\)/);
  assert.match(createClusterIndexWorkgroupCompactionResources.toString(), /workgroup compact indirect finalize/);
  assert.match(createClusterIndexWorkgroupCompactionResources.toString(), /dispatchWorkgroups\(layout\.clusterCount\)/);
});
