import assert from 'node:assert/strict';
import test from 'node:test';
import { clusterTriangleMesh, MeshClusterError } from '../src/terra/geometry/mesh-clusters.ts';

function mesh() {
  const positions = new Float32Array([
    0, 0, 0,
    1, 0, 0,
    0, 1, 0,
    10, 0, 0,
    11, 0, 0,
    10, 1, 0,
    5, 5, 5,
  ]);
  const indices = new Uint32Array([
    0, 1, 2,
    3, 4, 5,
    0, 1, 2, // repeated source triangle must remain repeated
    6, 6, 6, // point-degenerate triangle
    3, 3, 5, // edge-degenerate triangle
    1, 1, 1,
  ]);
  return { positions, indices };
}

function triangleMultiset(indices: Uint32Array): string[] {
  const triangles: string[] = [];
  for (let offset = 0; offset < indices.length; offset += 3) {
    triangles.push(`${indices[offset]},${indices[offset + 1]},${indices[offset + 2]}`);
  }
  return triangles.sort();
}

test('partitions one primitive exactly once and respects the triangle budget', () => {
  const { positions, indices } = mesh();
  const result = clusterTriangleMesh(positions, indices, { maxTriangles: 2 });

  assert.equal(result.partitionScope, 'single-primitive-material');
  assert.equal(result.sourceTriangleCount, 6);
  assert.equal(result.maxTrianglesPerCluster, 2);
  assert.equal(result.indices.length, indices.length);
  assert.deepEqual(triangleMultiset(result.indices), triangleMultiset(indices));
  assert.equal(result.clusters.length, 3);

  let nextIndex = 0;
  for (const cluster of result.clusters) {
    assert.ok(cluster.triangleCount > 0 && cluster.triangleCount <= 2);
    assert.equal(cluster.indexCount, cluster.triangleCount * 3);
    assert.equal(cluster.firstIndex, nextIndex);
    nextIndex += cluster.indexCount;
  }
  assert.equal(nextIndex, result.indices.length);
});

test('cluster AABBs and spheres conservatively contain all referenced vertices', () => {
  const { positions, indices } = mesh();
  const result = clusterTriangleMesh(positions, indices, { maxTriangles: 2 });

  for (const cluster of result.clusters) {
    const { firstIndex, indexCount } = cluster;
    const { center, radius, min, max } = cluster.bounds;
    assert.ok(radius >= 0);
    for (let offset = firstIndex; offset < firstIndex + indexCount; offset += 1) {
      const vertex = result.indices[offset]!;
      const x = positions[vertex * 3]!;
      const y = positions[vertex * 3 + 1]!;
      const z = positions[vertex * 3 + 2]!;
      assert.ok(x >= min[0] && x <= max[0]);
      assert.ok(y >= min[1] && y <= max[1]);
      assert.ok(z >= min[2] && z <= max[2]);
      assert.ok(Math.hypot(x - center[0], y - center[1], z - center[2]) <= radius);
    }
  }
});

test('spatial order and tie breaking are deterministic', () => {
  const { positions, indices } = mesh();
  const first = clusterTriangleMesh(positions, indices, { maxTriangles: 2 });
  const second = clusterTriangleMesh(positions, indices, { maxTriangles: 2 });

  assert.deepEqual(Array.from(first.indices), Array.from(second.indices));
  assert.deepEqual(first.clusters, second.clusters);
});

test('does not mutate source position or index arrays', () => {
  const { positions, indices } = mesh();
  const positionsBefore = positions.slice();
  const indicesBefore = indices.slice();

  clusterTriangleMesh(positions, indices, { maxTriangles: 3 });

  assert.deepEqual(positions, positionsBefore);
  assert.deepEqual(indices, indicesBefore);
});

test('rejects malformed array lengths, non-finite positions, invalid indices, and budgets', () => {
  assert.throws(
    () => clusterTriangleMesh(new Float32Array([0, 0]), new Uint32Array(), { maxTriangles: 1 }),
    /positions length must be divisible by three/,
  );
  assert.throws(
    () => clusterTriangleMesh(new Float32Array(), new Uint32Array([0, 1]), { maxTriangles: 1 }),
    /indices length must be divisible by three/,
  );
  assert.throws(
    () => clusterTriangleMesh(new Float32Array([0, 0, 0]), new Uint32Array([0, 0, 1]), { maxTriangles: 1 }),
    /references missing vertex 1/,
  );
  assert.throws(
    () => clusterTriangleMesh(new Float32Array([Number.NaN, 0, 0]), new Uint32Array([0, 0, 0]), { maxTriangles: 1 }),
    /component 0 must be finite/,
  );
  assert.throws(
    () => clusterTriangleMesh(new Float32Array(), new Uint32Array(), { maxTriangles: 0 }),
    MeshClusterError,
  );
  assert.throws(
    () => clusterTriangleMesh([0, 0, 0] as unknown as Float32Array, new Uint32Array(), { maxTriangles: 1 }),
    /positions must be a Float32Array/,
  );
  assert.throws(
    () => clusterTriangleMesh(new Float32Array(), [0, 0, 0] as unknown as Uint32Array, { maxTriangles: 1 }),
    /indices must be a Uint32Array/,
  );
});

test('accepts an empty primitive and preserves degenerate triangles without dropping them', () => {
  const empty = clusterTriangleMesh(new Float32Array(), new Uint32Array(), { maxTriangles: 4 });
  assert.deepEqual(Array.from(empty.indices), []);
  assert.deepEqual(empty.clusters, []);

  const positions = new Float32Array([2, 3, 4]);
  const indices = new Uint32Array([0, 0, 0]);
  const result = clusterTriangleMesh(positions, indices, { maxTriangles: 1 });
  assert.deepEqual(Array.from(result.indices), [0, 0, 0]);
  assert.equal(result.clusters[0]!.triangleCount, 1);
});

test('preserves full coverage and source arrays for a larger spatial partition', () => {
  const triangleCount = 40_000;
  const positions = new Float32Array(triangleCount * 9);
  const indices = new Uint32Array(triangleCount * 3);
  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    const vertex = triangle * 3;
    const x = triangle % 1000;
    const y = Math.floor(triangle / 1000);
    positions[vertex * 3] = x;
    positions[vertex * 3 + 1] = y;
    positions[(vertex + 1) * 3] = x + 0.25;
    positions[(vertex + 1) * 3 + 1] = y;
    positions[(vertex + 2) * 3] = x;
    positions[(vertex + 2) * 3 + 1] = y + 0.25;
    indices[triangle * 3] = vertex;
    indices[triangle * 3 + 1] = vertex + 1;
    indices[triangle * 3 + 2] = vertex + 2;
  }
  const positionsBefore = positions.slice();
  const indicesBefore = indices.slice();
  const result = clusterTriangleMesh(positions, indices, { maxTriangles: 127 });

  assert.equal(result.sourceTriangleCount, triangleCount);
  assert.equal(result.indices.length, indices.length);
  assert.ok(result.clusters.every((cluster) => cluster.triangleCount <= 127));
  const seen = new Uint8Array(triangleCount);
  for (let offset = 0; offset < result.indices.length; offset += 3) {
    const firstIndex = result.indices[offset]!;
    assert.equal(firstIndex % 3, 0);
    const triangle = firstIndex / 3;
    assert.ok(triangle < triangleCount && seen[triangle] === 0);
    seen[triangle] = 1;
    assert.equal(result.indices[offset + 1], firstIndex + 1);
    assert.equal(result.indices[offset + 2], firstIndex + 2);
  }
  assert.ok(seen.every((count) => count === 1));
  assert.deepEqual(positions, positionsBefore);
  assert.deepEqual(indices, indicesBefore);
});
