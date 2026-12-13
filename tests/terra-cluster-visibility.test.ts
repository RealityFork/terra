import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4, vec3 } from '../src/math.ts';
import { extractFrustumPlanes } from '../src/terra/geometry/frustum.ts';
import { selectVisibleClusters } from '../src/terra/geometry/cluster-visibility.ts';
import { clusterTriangleMesh } from '../src/terra/geometry/mesh-clusters.ts';

function perspectiveFrustum() {
  const view = mat4.create();
  mat4.lookAt(view, vec3.fromValues(0, 0, 5), vec3.fromValues(0, 0, 0), [0, 1, 0]);
  const projection = mat4.create();
  mat4.perspectiveZO(projection, Math.PI / 2, 1, 1, 10);
  const viewProjection = mat4.create();
  mat4.multiply(viewProjection, projection, view);
  return extractFrustumPlanes(viewProjection);
}

function meshFromTriangles(triangles: readonly (readonly [number, number, number])[]) {
  const positions: number[] = [];
  const indices: number[] = [];
  for (const [x, y, z] of triangles) {
    const first = positions.length / 3;
    positions.push(x, y, z, x + 0.4, y, z, x, y + 0.4, z);
    indices.push(first, first + 1, first + 2);
  }
  return clusterTriangleMesh(
    new Float32Array(positions),
    new Uint32Array(indices),
    { maxTriangles: 1 },
  );
}

function translated(x: number, y: number, z: number): Float32Array {
  const matrix = mat4.create();
  matrix[12] = x;
  matrix[13] = y;
  matrix[14] = z;
  return matrix;
}

function combinedNegativeNonUniformTransform(): Float32Array {
  const scale = mat4.create();
  scale[0] = -1;
  scale[5] = 2;
  scale[10] = 0.5;

  const rotation = mat4.create();
  rotation[0] = 0;
  rotation[1] = 1;
  rotation[4] = -1;
  rotation[5] = 0;

  const translation = mat4.create();
  translation[13] = 10;
  const rotatedScale = mat4.create();
  mat4.multiply(rotatedScale, rotation, scale);
  const result = mat4.create();
  mat4.multiply(result, translation, rotatedScale);
  return result;
}

function drawnTriangleIndices(
  mesh: ReturnType<typeof meshFromTriangles>,
  visibility: ReturnType<typeof selectVisibleClusters>,
): number[][] {
  return visibility.visibleClusters.map(({ firstIndex, indexCount }) =>
    Array.from(mesh.indices.slice(firstIndex, firstIndex + indexCount)));
}

test('selects visible clusters and reports triangle counts without losing packed indices', () => {
  const mesh = meshFromTriangles([[0, 0, 0], [30, 0, 0], [0, 0, 0]]);
  const originalIndices = mesh.indices.slice();
  const frustum = perspectiveFrustum();

  const visibility = selectVisibleClusters(mesh, mat4.create(), frustum);
  assert.equal(mesh.clusters.length, 3);
  assert.equal(visibility.visibleTriangleCount, 2);
  assert.equal(visibility.culledTriangleCount, 1);
  assert.equal(visibility.totalTriangleCount, mesh.sourceTriangleCount);
  assert.deepEqual(visibility.visibleClusters.map((cluster) => cluster.triangleCount), [1, 1]);
  assert.deepEqual(
    drawnTriangleIndices(mesh, visibility).flat().sort((a, b) => a - b),
    [0, 1, 2, 6, 7, 8],
  );
  assert.deepEqual(mesh.indices, originalIndices, 'visibility selection leaves packed source indices unchanged');
  assert.ok(visibility.visibleClusters.every((cluster) => cluster.relation !== 'outside'));
});

test('transforms cluster AABBs through translation, rotation, nonuniform and negative scale', () => {
  const mesh = meshFromTriangles([[10, 0, 0]]);
  const frustum = perspectiveFrustum();

  const identityResult = selectVisibleClusters(mesh, mat4.create(), frustum);
  assert.equal(identityResult.visibleTriangleCount, 0);
  assert.equal(identityResult.culledTriangleCount, 1);

  const transformed = selectVisibleClusters(mesh, combinedNegativeNonUniformTransform(), frustum);
  assert.equal(transformed.visibleTriangleCount, 1);
  assert.equal(transformed.culledTriangleCount, 0);
  const worldBounds = transformed.visibleClusters[0]!.worldBounds;
  assert.ok(Math.abs(worldBounds.min[0] + 0.8) < 1e-5);
  assert.ok(Math.abs(worldBounds.min[1] + 0.4) < 1e-5);
  assert.ok(Math.abs(worldBounds.min[2]) < 1e-6);
  assert.ok(worldBounds.max[0] <= 0.001);
});

test('keeps a cluster whose transformed AABB touches a WebGPU perspective side plane', () => {
  const mesh = meshFromTriangles([[5, 0, 0]]);
  const visibility = selectVisibleClusters(mesh, mat4.create(), perspectiveFrustum());

  assert.equal(visibility.visibleTriangleCount, 1);
  assert.equal(visibility.culledTriangleCount, 0);
  assert.equal(visibility.visibleClusters[0]!.relation, 'intersect');
  assert.ok(Math.abs(visibility.visibleClusters[0]!.worldBounds.min[0] - 5) < 1e-6);
});

test('rejects malformed cluster ranges, non-finite and projective matrices, and transformed overflow', () => {
  const mesh = meshFromTriangles([[0, 0, 0]]);
  const frustum = perspectiveFrustum();

  const nonFinite = mat4.create();
  nonFinite[8] = Number.NaN;
  assert.throws(() => selectVisibleClusters(mesh, nonFinite, frustum), /must be finite/);

  const projective = mat4.create();
  projective[3] = 0.01;
  assert.throws(() => selectVisibleClusters(mesh, projective, frustum), /must be affine/);
  projective[3] = 1e-7;
  assert.throws(() => selectVisibleClusters(mesh, projective, frustum), /must be affine/);

  const valid = meshFromTriangles([[0, 0, 0], [2, 0, 0], [4, 0, 0]]);
  const overlap = {
    ...valid,
    clusters: valid.clusters.map((cluster, index) => index === 1 ? { ...cluster, firstIndex: 0 } : cluster),
  };
  assert.throws(() => selectVisibleClusters(overlap, mat4.create(), frustum), /contiguous packed coverage/);

  const gap = {
    ...valid,
    clusters: valid.clusters.map((cluster, index) => index === 1 ? { ...cluster, firstIndex: 6 } : cluster),
  };
  assert.throws(() => selectVisibleClusters(gap, mat4.create(), frustum), /contiguous packed coverage/);

  const missingIndices = { ...valid, indices: valid.indices.slice(0, 6) };
  assert.throws(() => selectVisibleClusters(missingIndices, mat4.create(), frustum), /packed index count/);

  const overflow = Array.from(mat4.create());
  overflow[0] = Number.MAX_VALUE;
  assert.throws(() => selectVisibleClusters(meshFromTriangles([[2, 0, 0]]), overflow, frustum), /non-finite/);
});
