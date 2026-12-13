import assert from 'node:assert/strict';
import test from 'node:test';
import { clusterTriangleMesh, type MeshClusterBounds, type MeshClusterResult } from '../src/terra/geometry/mesh-clusters.ts';
import { buildClusterHierarchy } from '../src/terra/geometry/cluster-hierarchy.ts';

function meshWithSeparatedTriangles(count: number): MeshClusterResult {
  const positions: number[] = [];
  const indices: number[] = [];
  for (let triangle = 0; triangle < count; triangle += 1) {
    const x = (triangle - count / 2) * 3;
    const vertex = positions.length / 3;
    positions.push(x, triangle % 2, triangle, x + 1, triangle % 2, triangle, x, triangle % 2 + 1, triangle);
    indices.push(vertex, vertex + 1, vertex + 2);
  }
  return clusterTriangleMesh(new Float32Array(positions), new Uint32Array(indices), { maxTriangles: 1 });
}

function sphereContains(parent: MeshClusterBounds, child: MeshClusterBounds): boolean {
  const distance = Math.hypot(
    parent.center[0] - child.center[0],
    parent.center[1] - child.center[1],
    parent.center[2] - child.center[2],
  );
  return distance + child.radius <= parent.radius + 1e-9 * Math.max(1, parent.radius);
}

function assertContains(parent: MeshClusterBounds, child: MeshClusterBounds): void {
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(parent.min[axis]! <= child.min[axis]!);
    assert.ok(parent.max[axis]! >= child.max[axis]!);
  }
  assert.ok(sphereContains(parent, child), 'parent sphere must contain the child sphere');
}

function collectLeaves(
  hierarchy: ReturnType<typeof buildClusterHierarchy>,
  nodeIndex: number,
): number[] {
  const node = hierarchy.nodes[nodeIndex]!;
  if (node.kind === 'leaf') return [node.clusterIndex];
  return [
    ...collectLeaves(hierarchy, node.leftChildIndex),
    ...collectLeaves(hierarchy, node.rightChildIndex),
  ];
}

test('builds a balanced hierarchy with exact cluster coverage and conservative ancestors', () => {
  const input = meshWithSeparatedTriangles(7);
  const hierarchy = buildClusterHierarchy(input);

  assert.equal(hierarchy.leafCount, 7);
  assert.ok(hierarchy.rootIndex !== null);
  assert.ok(hierarchy.height <= Math.ceil(Math.log2(hierarchy.leafCount)) + 1);
  assert.equal(hierarchy.nodes.length, 2 * hierarchy.leafCount - 1);

  const leaves = hierarchy.nodes.filter((node) => node.kind === 'leaf');
  assert.deepEqual(leaves.map((node) => node.clusterIndex).sort((a, b) => a - b), [0, 1, 2, 3, 4, 5, 6]);
  assert.deepEqual(collectLeaves(hierarchy, hierarchy.rootIndex!), [0, 1, 2, 3, 4, 5, 6]);

  for (const node of hierarchy.nodes) {
    if (node.kind === 'internal') {
      const left = hierarchy.nodes[node.leftChildIndex]!;
      const right = hierarchy.nodes[node.rightChildIndex]!;
      assertContains(node.bounds, left.bounds);
      assertContains(node.bounds, right.bounds);
      assert.equal(node.leafRange.firstLeaf, left.leafRange.firstLeaf);
      assert.equal(node.leafRange.leafCount, left.leafRange.leafCount + right.leafRange.leafCount);
      assert.equal(left.leafRange.firstLeaf + left.leafRange.leafCount, right.leafRange.firstLeaf);
    }
  }
});

test('hierarchy construction is repeatable and preserves original cluster draw ranges', () => {
  const input = meshWithSeparatedTriangles(5);
  const beforeIndices = input.indices.slice();
  const beforeClusters = input.clusters.map((cluster) => ({ ...cluster, bounds: { ...cluster.bounds } }));
  const first = buildClusterHierarchy(input);
  const second = buildClusterHierarchy(input);

  assert.deepEqual(first, second);
  assert.deepEqual(input.indices, beforeIndices);
  assert.deepEqual(input.clusters, beforeClusters);
  for (const node of first.nodes) {
    if (node.kind === 'leaf') {
      const descriptor = input.clusters[node.clusterIndex]!;
      assert.equal(descriptor.firstIndex, node.leafRange.firstLeaf * 3);
      assert.equal(descriptor.indexCount, descriptor.triangleCount * 3);
    }
  }
});

test('one-cluster and empty results have explicit roots', () => {
  const one = buildClusterHierarchy(meshWithSeparatedTriangles(1));
  assert.equal(one.leafCount, 1);
  assert.equal(one.height, 1);
  assert.equal(one.rootIndex, 0);
  assert.equal(one.nodes.length, 1);
  assert.equal(one.nodes[0]!.kind, 'leaf');

  const empty = buildClusterHierarchy(clusterTriangleMesh(new Float32Array(), new Uint32Array(), { maxTriangles: 4 }));
  assert.deepEqual(empty, { nodes: [], rootIndex: null, leafCount: 0, height: 0 });
});

test('rejects index gaps/overlap and malformed non-finite cluster bounds', () => {
  const valid = meshWithSeparatedTriangles(3);
  const overlapping = {
    ...valid,
    clusters: valid.clusters.map((cluster, index) => index === 1 ? { ...cluster, firstIndex: 0 } : cluster),
  } as MeshClusterResult;
  assert.throws(() => buildClusterHierarchy(overlapping), /contiguous/);

  const missingRange = {
    ...valid,
    clusters: valid.clusters.map((cluster, index) => index === 1 ? { ...cluster, firstIndex: 6 } : cluster),
  } as MeshClusterResult;
  assert.throws(() => buildClusterHierarchy(missingRange), /contiguous/);

  const nonFiniteBounds = {
    ...valid,
    clusters: valid.clusters.map((cluster, index) => index === 0 ? {
      ...cluster,
      bounds: { ...cluster.bounds, center: [Number.NaN, 0, 0] as const },
    } : cluster),
  } as MeshClusterResult;
  assert.throws(() => buildClusterHierarchy(nonFiniteBounds), /finite/);

  const invalidRadius = {
    ...valid,
    clusters: valid.clusters.map((cluster, index) => index === 0 ? {
      ...cluster,
      bounds: { ...cluster.bounds, radius: -1 },
    } : cluster),
  } as MeshClusterResult;
  assert.throws(() => buildClusterHierarchy(invalidRadius), /radius must be finite and nonnegative/);

  const shortIndices = { ...valid, indices: valid.indices.slice(0, 6) } as MeshClusterResult;
  assert.throws(() => buildClusterHierarchy(shortIndices), /packed index count/);
});
