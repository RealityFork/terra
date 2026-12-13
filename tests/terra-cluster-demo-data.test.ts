import assert from 'node:assert/strict';
import test from 'node:test';
import { createClusterDemoMesh } from './support/terra/fixtures/cluster-demo.ts';

function triangleKeys(indices: Uint32Array): string[] {
  const keys: string[] = [];
  for (let offset = 0; offset < indices.length; offset += 3) {
    keys.push([indices[offset]!, indices[offset + 1]!, indices[offset + 2]!].sort((a, b) => a - b).join(','));
  }
  return keys.sort();
}

test('builds deterministic single-material clustered data with exact triangle coverage', () => {
  const first = createClusterDemoMesh();
  const second = createClusterDemoMesh();
  assert.equal(first.positions.length % 3, 0);
  assert.equal(first.clusters.sourceTriangleCount, 15 * 7 * 3 * 4);
  assert.equal(first.clusters.partitionScope, 'single-primitive-material');
  assert.ok(first.clusters.clusters.length > 1);
  assert.ok(first.clusters.clusters.every((cluster) => cluster.triangleCount <= 24));
  assert.deepEqual(first.clusters.indices, second.clusters.indices);
  assert.deepEqual(first.clusters.clusters, second.clusters.clusters);

  const source: number[] = [];
  const elementCount = 15 * 7 * 3;
  const faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]] as const;
  for (let element = 0; element < elementCount; element += 1) {
    const base = element * 4;
    for (const face of faces) source.push(base + face[0], base + face[1], base + face[2]);
  }
  assert.deepEqual(triangleKeys(first.clusters.indices), triangleKeys(new Uint32Array(source)));
});

test('every cluster sphere and AABB enclose all vertices in its packed index range', () => {
  const { positions, clusters } = createClusterDemoMesh();
  for (const cluster of clusters.clusters) {
    const { center, radius, min, max } = cluster.bounds;
    for (let offset = cluster.firstIndex; offset < cluster.firstIndex + cluster.indexCount; offset += 1) {
      const vertex = clusters.indices[offset]! * 3;
      const x = positions[vertex]!;
      const y = positions[vertex + 1]!;
      const z = positions[vertex + 2]!;
      assert.ok(x >= min[0] - 1e-6 && x <= max[0] + 1e-6);
      assert.ok(y >= min[1] - 1e-6 && y <= max[1] + 1e-6);
      assert.ok(z >= min[2] - 1e-6 && z <= max[2] + 1e-6);
      assert.ok(Math.hypot(x - center[0], y - center[1], z - center[2]) <= radius + 1e-6);
    }
  }
});
