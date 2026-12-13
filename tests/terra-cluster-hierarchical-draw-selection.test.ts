import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4 } from '../src/math.ts';
import { buildClusterHierarchy } from '../src/terra/geometry/cluster-hierarchy.ts';
import { prepareHierarchicalDrawSelection } from '../src/terra/geometry/cluster-hierarchical-draw-selection.ts';
import { selectVisibleClusters } from '../src/terra/geometry/cluster-visibility.ts';
import { packClusterCullInputs, packFrustumPlanes } from '../src/terra/geometry/cluster-cull-gpu.ts';
import type { Frustum, FrustumPlane } from '../src/terra/geometry/frustum.ts';
import { clusterTriangleMesh } from '../src/terra/geometry/mesh-clusters.ts';

function boxFrustum(
  min: readonly [number, number, number],
  max: readonly [number, number, number],
): Frustum {
  const plane = (normal: readonly [number, number, number], distance: number): FrustumPlane =>
    Object.freeze({ normal, distance });
  return Object.freeze({
    planes: Object.freeze([
      plane([1, 0, 0], -min[0]),
      plane([-1, 0, 0], max[0]),
      plane([0, 1, 0], -min[1]),
      plane([0, -1, 0], max[1]),
      plane([0, 0, 1], -min[2]),
      plane([0, 0, -1], max[2]),
    ]) as unknown as Frustum['planes'],
  });
}

function makeMesh(centers: readonly (readonly [number, number, number])[]) {
  const positions = new Float32Array(centers.length * 9);
  const indices = new Uint32Array(centers.length * 3);
  for (let triangle = 0; triangle < centers.length; triangle += 1) {
    const [x, y, z] = centers[triangle]!;
    const base = triangle * 9;
    const vertex = triangle * 3;
    positions.set([x, y, z, x + 0.08, y, z, x, y + 0.08, z], base);
    indices.set([vertex, vertex + 1, vertex + 2], vertex);
  }
  return { positions, clusters: clusterTriangleMesh(positions, indices, { maxTriangles: 1 }) };
}

function setOf(indices: readonly number[]): Set<number> {
  return new Set(indices);
}

function selectedIndices(query: ReturnType<ReturnType<typeof prepareHierarchicalDrawSelection>['query']>): number[] {
  return query.visibleRanges.map(({ clusterIndex }) => clusterIndex);
}

function transformPoint(matrix: ArrayLike<number>, point: readonly [number, number, number]): [number, number, number] {
  return [
    matrix[0]! * point[0] + matrix[4]! * point[1] + matrix[8]! * point[2] + matrix[12]!,
    matrix[1]! * point[0] + matrix[5]! * point[1] + matrix[9]! * point[2] + matrix[13]!,
    matrix[2]! * point[0] + matrix[6]! * point[1] + matrix[10]! * point[2] + matrix[14]!,
  ];
}

function maxStretch(matrix: ArrayLike<number>): number {
  let frob2 = 0;
  let n1 = 0;
  let nInf = 0;
  for (let column = 0; column < 3; column += 1) {
    let sum = 0;
    for (let row = 0; row < 3; row += 1) {
      const value = Math.abs(matrix[column * 4 + row]!);
      frob2 += value * value;
      sum += value;
    }
    n1 = Math.max(n1, sum);
  }
  for (let row = 0; row < 3; row += 1) {
    nInf = Math.max(nInf, Math.abs(matrix[row]!) + Math.abs(matrix[4 + row]!) + Math.abs(matrix[8 + row]!));
  }
  return Math.min(Math.sqrt(frob2), Math.sqrt(n1 * nInf)) * (1 + 1e-12) + 1e-12;
}

/** Emulate the current shader predicate over the actual f32-packed records. */
function gpuVisibleClusters(
  clusters: ReturnType<typeof makeMesh>['clusters'],
  matrix: ArrayLike<number>,
  frustum: Frustum,
): Set<number> {
  const stretch = maxStretch(matrix);
  const worldInputs = clusters.clusters.map((cluster) => {
    const center = transformPoint(matrix, cluster.bounds.center);
    return {
      center,
      radius: cluster.bounds.radius * stretch,
      firstIndex: cluster.firstIndex,
      indexCount: cluster.indexCount,
    };
  });
  const packedInputs = packClusterCullInputs(worldInputs);
  const packedPlanes = packFrustumPlanes(frustum.planes.map(({ normal, distance }) =>
    [normal[0], normal[1], normal[2], distance] as const));
  const inputs = new DataView(packedInputs.buffer);
  const planes = new DataView(packedPlanes.buffer);
  const visible = new Set<number>();
  for (let clusterIndex = 0; clusterIndex < clusters.clusters.length; clusterIndex += 1) {
    const base = clusterIndex * 32;
    const center = [0, 1, 2].map((axis) => inputs.getFloat32(base + axis * 4, true));
    const radius = inputs.getFloat32(base + 12, true);
    let keep = true;
    for (let planeIndex = 0; planeIndex < 6; planeIndex += 1) {
      const offset = planeIndex * 16;
      const nx = planes.getFloat32(offset, true);
      const ny = planes.getFloat32(offset + 4, true);
      const nz = planes.getFloat32(offset + 8, true);
      const d = planes.getFloat32(offset + 12, true);
      const distance = nx * center[0]! + ny * center[1]! + nz * center[2]! + d;
      const planeRadius = radius * Math.hypot(nx, ny, nz);
      const magnitude =
        Math.abs(nx * center[0]!) + Math.abs(ny * center[1]!) + Math.abs(nz * center[2]!) +
        Math.abs(d) + planeRadius + 1;
      if (distance < -planeRadius - magnitude * 1e-6) {
        keep = false;
        break;
      }
    }
    if (keep) visible.add(clusterIndex);
  }
  return visible;
}

function assertSuperset(actual: Set<number>, expected: Set<number>, label: string): void {
  for (const index of expected) assert.ok(actual.has(index), label + ' omitted cluster ' + index);
}

test('hierarchical candidates contain both flat-AABB visible and f32 GPU-visible clusters across transforms/cameras', () => {
  let state = 0x1a2b3c4d;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
  const centers = Array.from({ length: 700 }, () => [
    (random() - 0.5) * 36,
    (random() - 0.5) * 24,
    (random() - 0.5) * 20,
  ] as const);
  const { clusters } = makeMesh(centers);
  const hierarchy = buildClusterHierarchy(clusters);
  const prepared = prepareHierarchicalDrawSelection(clusters, hierarchy);

  const matrices: Float32Array[] = [mat4.create()];
  const transform = mat4.create();
  transform[0] = -1.7;
  transform[5] = 0.65;
  transform[10] = 1.25;
  transform[1] = 0.35;
  transform[4] = -0.35;
  transform[12] = 2.75;
  transform[13] = -0.5;
  transform[14] = 1.25;
  matrices.push(transform);

  const frusta = [
    boxFrustum([-5, -4, -3], [6, 5, 4]),
    boxFrustum([-18, -7, -2], [-4, 8, 9]),
    boxFrustum([1, -1, 2], [2, 1, 3]),
    boxFrustum([-100, -100, -100], [100, 100, 100]),
  ];

  for (const matrix of matrices) {
    for (const frustum of frusta) {
      const selection = prepared.query(matrix, frustum);
      const selected = setOf(selectedIndices(selection));
      const flat = selectVisibleClusters(clusters, matrix, frustum);
      const flatIndices = new Set(flat.visibleClusters.map(({ clusterIndex }) => clusterIndex));
      const gpuVisible = gpuVisibleClusters(clusters, matrix, frustum);
      assertSuperset(selected, flatIndices, 'hierarchy vs flat AABB');
      assertSuperset(selected, gpuVisible, 'hierarchy vs GPU f32 sphere predicate');
      assert.equal(selection.visibleTriangleCount + selection.culledTriangleCount, clusters.sourceTriangleCount);
      assert.equal(selection.totalTriangleCount, clusters.sourceTriangleCount);
    }
  }
});

test('touching and slightly separated plane bounds remain candidates under the GPU margin', () => {
  const { clusters } = makeMesh([
    [0.92, 0, 0],
    [0.920001, 0, 0],
    [0.9201, 0, 0],
    [-0.92, 0, 0],
  ]);
  const hierarchy = buildClusterHierarchy(clusters);
  const prepared = prepareHierarchicalDrawSelection(clusters, hierarchy);
  const frustum = boxFrustum([-1, -1, -1], [1, 1, 1]);
  const result = prepared.query(mat4.create(), frustum);
  const selected = setOf(selectedIndices(result));
  const gpuVisible = gpuVisibleClusters(clusters, mat4.create(), frustum);

  assertSuperset(selected, gpuVisible, 'GPU tangent/margin case');
  assert.ok(selected.size >= 2);
  assert.ok(result.leafBoundsTested > 0);
});

test('different instance transforms query the same local tree independently', () => {
  const { clusters } = makeMesh([[-2, 0, 0], [0, 0, 0], [2, 0, 0]]);
  const prepared = prepareHierarchicalDrawSelection(clusters, buildClusterHierarchy(clusters));
  const frustum = boxFrustum([-0.25, -1, -1], [0.25, 1, 1]);
  const left = mat4.create();
  left[12] = 2;
  const right = mat4.create();
  right[12] = -2;

  const leftSet = setOf(selectedIndices(prepared.query(left, frustum)));
  const rightSet = setOf(selectedIndices(prepared.query(right, frustum)));

  assert.notDeepEqual([...leftSet].sort(), [...rightSet].sort());
  assert.ok(leftSet.size > 0);
  assert.ok(rightSet.size > 0);
});

test('selection on a separated deterministic scene reduces indirect CPU submissions', () => {
  const centers = Array.from({ length: 4096 }, (_, index) => {
    if (index < 1536) {
      const column = index % 48;
      const row = Math.floor(index / 48);
      return [-0.9 + column * 0.035, -0.7 + row * 0.035, 0] as const;
    }
    const column = index % 64;
    const row = Math.floor(index / 64);
    return [4 + column * 0.06, -3 + row * 0.06, 0] as const;
  });
  const { clusters } = makeMesh(centers);
  const prepared = prepareHierarchicalDrawSelection(clusters, buildClusterHierarchy(clusters));
  const result = prepared.query(mat4.create(), boxFrustum([-1, -1, -1], [1, 1, 1]));

  assert.ok(result.visibleRanges.length > 0);
  assert.ok(result.visibleRanges.length < clusters.clusters.length * 0.5);
  assert.ok(result.nodesTested < clusters.clusters.length * 2 - 1);
  assert.equal(result.culledTriangleCount + result.visibleTriangleCount, 4096);
});
