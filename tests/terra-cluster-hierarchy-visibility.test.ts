import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4, vec3 } from '../src/math.ts';
import { extractFrustumPlanes } from '../src/terra/geometry/frustum.ts';
import { buildClusterHierarchy } from '../src/terra/geometry/cluster-hierarchy.ts';
import { selectVisibleClusters } from '../src/terra/geometry/cluster-visibility.ts';
import {
  prepareClusterHierarchyVisibility,
  selectVisibleClustersHierarchically,
} from '../src/terra/geometry/cluster-hierarchy-visibility.ts';
import { clusterTriangleMesh, type MeshClusterResult } from '../src/terra/geometry/mesh-clusters.ts';

function perspectiveFrustum() {
  const view = mat4.create();
  mat4.lookAt(view, vec3.fromValues(0, 0, 5), vec3.fromValues(0, 0, 0), [0, 1, 0]);
  const projection = mat4.create();
  mat4.perspectiveZO(projection, Math.PI / 2, 1, 1, 10);
  const viewProjection = mat4.create();
  mat4.multiply(viewProjection, projection, view);
  return extractFrustumPlanes(viewProjection);
}

function meshAtCenters(centers: readonly (readonly [number, number, number])[]): MeshClusterResult {
  const positions: number[] = [];
  const indices: number[] = [];
  for (const [x, y, z] of centers) {
    const first = positions.length / 3;
    positions.push(x, y, z, x + 0.25, y, z, x, y + 0.25, z);
    indices.push(first, first + 1, first + 2);
  }
  return clusterTriangleMesh(new Float32Array(positions), new Uint32Array(indices), { maxTriangles: 1 });
}

function negativeRotationTransform(): Float32Array {
  const scale = mat4.create();
  scale[0] = -1;
  scale[5] = 2;
  scale[10] = 0.75;

  const rotation = mat4.create();
  rotation[0] = 0;
  rotation[1] = 1;
  rotation[4] = -1;
  rotation[5] = 0;

  const translation = mat4.create();
  translation[12] = -2;
  translation[13] = 10;
  const rotatedScale = mat4.create();
  mat4.multiply(rotatedScale, rotation, scale);
  const result = mat4.create();
  mat4.multiply(result, translation, rotatedScale);
  return result;
}

function visibleClusterIndices(flat: ReturnType<typeof selectVisibleClusters>): number[] {
  return flat.visibleClusters.map((cluster) => cluster.clusterIndex).sort((a, b) => a - b);
}

function hierarchicalClusterIndices(result: ReturnType<typeof selectVisibleClustersHierarchically>): number[] {
  return result.visibleRanges.map((range) => range.clusterIndex).sort((a, b) => a - b);
}

function assertMatchesFlat(
  clusters: MeshClusterResult,
  worldMatrix: ArrayLike<number>,
  frustum: ReturnType<typeof perspectiveFrustum>,
): ReturnType<typeof selectVisibleClustersHierarchically> {
  const flat = selectVisibleClusters(clusters, worldMatrix, frustum);
  const hierarchy = buildClusterHierarchy(clusters);
  const prepared = prepareClusterHierarchyVisibility(clusters, hierarchy);
  const result = prepared.query(worldMatrix, frustum);
  assert.deepEqual(selectVisibleClustersHierarchically(clusters, hierarchy, worldMatrix, frustum), result);

  assert.deepEqual(hierarchicalClusterIndices(result), visibleClusterIndices(flat));
  assert.equal(result.visibleTriangleCount, flat.visibleTriangleCount);
  assert.equal(result.culledTriangleCount, flat.culledTriangleCount);
  assert.equal(result.totalTriangleCount, flat.totalTriangleCount);
  for (const range of result.visibleRanges) {
    const descriptor = clusters.clusters[range.clusterIndex]!;
    assert.equal(range.firstIndex, descriptor.firstIndex);
    assert.equal(range.indexCount, descriptor.indexCount);
    assert.equal(range.triangleCount, descriptor.triangleCount);
  }
  return result;
}

test('hierarchical culling returns exactly the flat visible cluster set and skips offscreen leaves', () => {
  const centers = Array.from({ length: 17 }, (_, i) => [(i - 8) * 3, 0, 0] as const);
  const clusters = meshAtCenters(centers);
  const result = assertMatchesFlat(clusters, mat4.create(), perspectiveFrustum());

  assert.ok(result.visibleTriangleCount > 0);
  assert.ok(result.culledTriangleCount > 0);
  assert.ok(result.leafBoundsTested < clusters.clusters.length);
  assert.ok(result.nodesTested < buildClusterHierarchy(clusters).nodes.length);
});

test('fully inside root accepts all exact ranges without testing leaf bounds', () => {
  const clusters = meshAtCenters(Array.from({ length: 9 }, (_, i) => [(i % 3 - 1) * 0.3, (Math.floor(i / 3) - 1) * 0.3, 0] as const));
  const result = assertMatchesFlat(clusters, mat4.create(), perspectiveFrustum());

  assert.equal(result.visibleTriangleCount, clusters.sourceTriangleCount);
  assert.equal(result.culledTriangleCount, 0);
  assert.equal(result.nodesTested, 1);
  assert.equal(result.leafBoundsTested, 0);
  assert.equal(result.visibleRanges.length, clusters.clusters.length);
});

test('intersecting near-plane/touching leaf stays visible', () => {
  const clusters = meshAtCenters([[0, 0, 4]]);
  const result = assertMatchesFlat(clusters, mat4.create(), perspectiveFrustum());

  assert.equal(result.visibleRanges.length, 1);
  assert.equal(result.visibleRanges[0]!.clusterIndex, 0);
  assert.equal(result.leafBoundsTested, 1);
  assert.equal(result.culledTriangleCount, 0);
});

test('negative and nonuniform rotated transforms match flat culling', () => {
  const clusters = meshAtCenters([[10, 0, 0], [30, 0, 0], [-1, 0, 0]]);
  const result = assertMatchesFlat(clusters, negativeRotationTransform(), perspectiveFrustum());

  assert.ok(result.visibleTriangleCount > 0);
  assert.ok(result.culledTriangleCount > 0);
});

test('prepared query snapshots source ranges and bounds before external mutation', () => {
  const clusters = meshAtCenters([[0, 0, 0], [2, 0, 0], [30, 0, 0]]);
  const hierarchy = buildClusterHierarchy(clusters);
  const prepared = prepareClusterHierarchyVisibility(clusters, hierarchy);
  const before = prepared.query(mat4.create(), perspectiveFrustum());

  const mutable = clusters as unknown as {
    clusters: Array<{ firstIndex: number; indexCount: number; triangleCount: number; bounds: { min: number[]; max: number[]; center: number[]; radius: number } }>;
  };
  mutable.clusters[0] = {
    ...mutable.clusters[0]!,
    firstIndex: 999,
    bounds: { ...mutable.clusters[0]!.bounds, min: [Number.NaN, 0, 0] },
  };

  assert.deepEqual(prepared.query(mat4.create(), perspectiveFrustum()), before);
});

test('prepare rejects a mismatched tree even when its root is completely outside', () => {
  const source = meshAtCenters([[0, 0, 0], [1, 0, 0], [2, 0, 0]]);
  const outside = meshAtCenters([[1000, 0, 0], [1001, 0, 0], [1002, 0, 0]]);
  const outsideHierarchy = buildClusterHierarchy(outside);
  const root = outsideHierarchy.nodes[outsideHierarchy.rootIndex!]!;
  assert.ok(root.bounds.min[0] > 500);

  assert.throws(
    () => prepareClusterHierarchyVisibility(source, outsideHierarchy),
    /leaf bounds do not match/,
  );
});

test('outside root query performs one bounds test and ignores later descriptor mutations', () => {
  const clusters = meshAtCenters([[1000, 0, 0], [1001, 0, 0], [1002, 0, 0], [1003, 0, 0]]);
  const hierarchy = buildClusterHierarchy(clusters);
  const prepared = prepareClusterHierarchyVisibility(clusters, hierarchy);
  const mutable = clusters as unknown as {
    clusters: Array<{ bounds: { min: number[] } }>;
  };
  for (const cluster of mutable.clusters) cluster.bounds.min[0] = Number.NaN;

  const result = prepared.query(mat4.create(), perspectiveFrustum());
  assert.equal(result.visibleRanges.length, 0);
  assert.equal(result.culledTriangleCount, clusters.sourceTriangleCount);
  assert.equal(result.nodesTested, 1);
  assert.equal(result.leafBoundsTested, 0);
});

test('empty hierarchy returns empty ranges and zero diagnostics', () => {
  const clusters = clusterTriangleMesh(new Float32Array(), new Uint32Array(), { maxTriangles: 2 });
  const hierarchy = buildClusterHierarchy(clusters);
  const result = selectVisibleClustersHierarchically(clusters, hierarchy, mat4.create(), perspectiveFrustum());

  assert.deepEqual(result, {
    visibleRanges: [],
    visibleTriangleCount: 0,
    culledTriangleCount: 0,
    totalTriangleCount: 0,
    nodesTested: 0,
    leafBoundsTested: 0,
  });
});

test('rejects a mutable or inconsistent hierarchy', () => {
  const clusters = meshAtCenters([[0, 0, 0], [2, 0, 0]]);
  const hierarchy = buildClusterHierarchy(clusters);
  const mutableCopy = { ...hierarchy };
  assert.throws(
    () => selectVisibleClustersHierarchically(clusters, mutableCopy, mat4.create(), perspectiveFrustum()),
    /immutable buildClusterHierarchy result/,
  );
});
