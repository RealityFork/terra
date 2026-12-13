/**
 * Hierarchical CPU visibility selection over a buildClusterHierarchy result.
 *
 * Internal nodes whose transformed bounds are outside are rejected as a whole;
 * inside nodes contribute their exact source cluster draw ranges without leaf
 * frustum tests. This is CPU traversal, not GPU-driven culling.
 */

import { classifyWorldAabb, type Frustum, type FrustumRelation } from './frustum.ts';
import type {
  ClusterHierarchy,
  ClusterHierarchyBounds,
  ClusterHierarchyNode,
} from './cluster-hierarchy.ts';
import { transformAabbToWorld, type WorldAabb } from './cluster-visibility.ts';
import type { MeshClusterResult } from './mesh-clusters.ts';

export interface VisibleClusterRange {
  readonly clusterIndex: number;
  readonly firstIndex: number;
  readonly indexCount: number;
  readonly triangleCount: number;
}

export interface ClusterHierarchyVisibilityResult {
  readonly visibleRanges: readonly VisibleClusterRange[];
  readonly visibleTriangleCount: number;
  readonly culledTriangleCount: number;
  readonly totalTriangleCount: number;
  /** Number of hierarchy nodes whose bounds were classified against the frustum. */
  readonly nodesTested: number;
  /** Number of leaf bounds classified; accepted/rejected subtrees do not count. */
  readonly leafBoundsTested: number;
}

/** A reusable query prepared by validating and snapshotting clusters and hierarchy once. */
export interface PreparedClusterHierarchyVisibility {
  query(worldMatrix: ArrayLike<number>, frustum: Frustum): ClusterHierarchyVisibilityResult;
}


const SPHERE_TOLERANCE = 1e-9;

function validateAffineWorldMatrix(matrix: ArrayLike<number>): void {
  if (matrix.length !== 16) {
    throw new RangeError('world matrix must contain exactly 16 values');
  }
  for (let i = 0; i < 16; i += 1) {
    if (!Number.isFinite(matrix[i])) {
      throw new TypeError(`world matrix value ${i} must be finite`);
    }
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new RangeError('world matrix must be affine (last row [0, 0, 0, 1])');
  }
}

function validateMeshClusters(result: MeshClusterResult): void {
  if (result === null || typeof result !== 'object' || !(result.indices instanceof Uint32Array)) {
    throw new TypeError('mesh cluster result must contain a Uint32Array index buffer');
  }
  if (!Array.isArray(result.clusters)) {
    throw new TypeError('mesh cluster descriptors must be an array');
  }
  if (!Number.isSafeInteger(result.sourceTriangleCount) || result.sourceTriangleCount < 0) {
    throw new RangeError('sourceTriangleCount must be a nonnegative safe integer');
  }
  if (result.indices.length % 3 !== 0 || result.indices.length !== result.sourceTriangleCount * 3) {
    throw new RangeError('packed index count must equal sourceTriangleCount * 3');
  }

  let nextIndex = 0;
  let triangles = 0;
  for (let index = 0; index < result.clusters.length; index += 1) {
    const cluster = result.clusters[index];
    if (!cluster || cluster.firstIndex !== nextIndex) {
      throw new RangeError('cluster draw ranges must be contiguous, ordered, and non-overlapping');
    }
    if (
      !Number.isSafeInteger(cluster.indexCount) ||
      cluster.indexCount <= 0 ||
      cluster.indexCount !== cluster.triangleCount * 3 ||
      cluster.firstIndex + cluster.indexCount > result.indices.length
    ) {
      throw new RangeError(`cluster ${index} has an invalid draw range`);
    }
    nextIndex += cluster.indexCount;
    triangles += cluster.triangleCount;
  }
  if (nextIndex !== result.indices.length || triangles !== result.sourceTriangleCount) {
    throw new RangeError('cluster ranges must cover the mesh index buffer exactly');
  }
}

function validateHierarchyHeader(
  hierarchy: ClusterHierarchy,
  clusterCount: number,
): void {
  // buildClusterHierarchy freezes the output; requiring that result prevents
  // accidental use of hand-edited mutable node graphs.
  if (
    hierarchy === null ||
    typeof hierarchy !== 'object' ||
    !Object.isFrozen(hierarchy) ||
    !Array.isArray(hierarchy.nodes) ||
    !Object.isFrozen(hierarchy.nodes)
  ) {
    throw new TypeError('hierarchy must be an immutable buildClusterHierarchy result');
  }
  if (hierarchy.leafCount !== clusterCount) {
    throw new RangeError('hierarchy leafCount must match the source cluster count');
  }
  if (clusterCount === 0) {
    if (hierarchy.rootIndex !== null || hierarchy.nodes.length !== 0 || hierarchy.height !== 0) {
      throw new RangeError('empty hierarchy must have no root or nodes');
    }
    return;
  }
  if (
    hierarchy.nodes.length !== clusterCount * 2 - 1 ||
    !Number.isSafeInteger(hierarchy.rootIndex) ||
    hierarchy.rootIndex !== hierarchy.nodes.length - 1
  ) {
    throw new RangeError('hierarchy root or node count is inconsistent with a balanced binary tree');
  }
  const root = hierarchy.nodes[hierarchy.rootIndex]!;
  if (
    !root ||
    root.leafRange.firstLeaf !== 0 ||
    root.leafRange.leafCount !== clusterCount
  ) {
    throw new RangeError('hierarchy root must cover every source cluster');
  }
}

function validateHierarchyBounds(bounds: ClusterHierarchyBounds, label: string): void {
  if (!bounds || typeof bounds !== 'object' || bounds.min.length !== 3 || bounds.max.length !== 3 || bounds.center.length !== 3) {
    throw new RangeError(`${label} bounds must be vec3 values`);
  }
  for (let axis = 0; axis < 3; axis += 1) {
    if (
      !Number.isFinite(bounds.min[axis]) ||
      !Number.isFinite(bounds.max[axis]) ||
      !Number.isFinite(bounds.center[axis]) ||
      bounds.min[axis]! > bounds.max[axis]!
    ) {
      throw new RangeError(`${label} bounds must be finite and ordered`);
    }
  }
  if (!Number.isFinite(bounds.radius) || bounds.radius < 0) {
    throw new RangeError(`${label} sphere bounds must be finite and nonnegative`);
  }
}

function sameBounds(a: ClusterHierarchyBounds, b: ClusterHierarchyBounds): boolean {
  return a.radius === b.radius &&
    a.center[0] === b.center[0] && a.center[1] === b.center[1] && a.center[2] === b.center[2] &&
    a.min[0] === b.min[0] && a.min[1] === b.min[1] && a.min[2] === b.min[2] &&
    a.max[0] === b.max[0] && a.max[1] === b.max[1] && a.max[2] === b.max[2];
}

function aabbContains(parent: ClusterHierarchyBounds, child: ClusterHierarchyBounds): boolean {
  return parent.min[0] <= child.min[0] && parent.min[1] <= child.min[1] && parent.min[2] <= child.min[2] &&
    parent.max[0] >= child.max[0] && parent.max[1] >= child.max[1] && parent.max[2] >= child.max[2];
}

function sphereContains(parent: ClusterHierarchyBounds, child: ClusterHierarchyBounds): boolean {
  const distance = Math.hypot(
    parent.center[0] - child.center[0],
    parent.center[1] - child.center[1],
    parent.center[2] - child.center[2],
  );
  const tolerance = SPHERE_TOLERANCE * Math.max(1, parent.radius);
  return Number.isFinite(distance) && distance + child.radius <= parent.radius + tolerance;
}

function validateNodeStructure(
  hierarchy: ClusterHierarchy,
  nodeIndex: number,
  node: ClusterHierarchyNode,
): void {
  if (!Object.isFrozen(node)) {
    throw new TypeError('hierarchy nodes must come from buildClusterHierarchy');
  }
  validateHierarchyBounds(node.bounds, `node ${nodeIndex}`);
  const range = node.leafRange;
  if (
    !range ||
    !Number.isSafeInteger(range.firstLeaf) ||
    !Number.isSafeInteger(range.leafCount) ||
    range.firstLeaf < 0 ||
    range.leafCount < 1
  ) {
    throw new RangeError(`node ${nodeIndex} has an invalid leaf range`);
  }

  if (node.kind === 'leaf') {
    if (node.leafRange.leafCount !== 1 || node.clusterIndex !== node.leafRange.firstLeaf) {
      throw new RangeError(`leaf node ${nodeIndex} has inconsistent cluster coverage`);
    }
    return;
  }
  if (node.kind !== 'internal') {
    throw new TypeError(`node ${nodeIndex} has an unknown kind`);
  }

  const leftIndex = node.leftChildIndex;
  const rightIndex = node.rightChildIndex;
  if (
    !Number.isSafeInteger(leftIndex) ||
    !Number.isSafeInteger(rightIndex) ||
    leftIndex < 0 ||
    rightIndex < 0 ||
    leftIndex >= nodeIndex ||
    rightIndex >= nodeIndex ||
    leftIndex === rightIndex
  ) {
    throw new RangeError(`internal node ${nodeIndex} has invalid child indices`);
  }
  const left = hierarchy.nodes[leftIndex]!;
  const right = hierarchy.nodes[rightIndex]!;
  if (!left || !right) {
    throw new RangeError(`internal node ${nodeIndex} references a missing child`);
  }
  if (
    left.leafRange.firstLeaf !== node.leafRange.firstLeaf ||
    left.leafRange.firstLeaf + left.leafRange.leafCount !== right.leafRange.firstLeaf ||
    right.leafRange.firstLeaf + right.leafRange.leafCount !== node.leafRange.firstLeaf + node.leafRange.leafCount
  ) {
    throw new RangeError(`internal node ${nodeIndex} has non-contiguous child leaf ranges`);
  }
  if (
    !aabbContains(node.bounds, left.bounds) ||
    !aabbContains(node.bounds, right.bounds) ||
    !sphereContains(node.bounds, left.bounds) ||
    !sphereContains(node.bounds, right.bounds)
  ) {
    throw new RangeError(`internal node ${nodeIndex} bounds do not conservatively contain its children`);
  }
}

interface ClusterRangeSnapshot extends VisibleClusterRange {}

interface PreparedHierarchyNode {
  readonly kind: 'leaf' | 'internal';
  readonly clusterIndex?: number;
  readonly leftChildIndex?: number;
  readonly rightChildIndex?: number;
  readonly firstLeaf: number;
  readonly leafCount: number;
  readonly min: readonly [number, number, number];
  readonly max: readonly [number, number, number];
}

function snapshotClusterRange(clusterIndex: number, cluster: MeshClusterResult['clusters'][number]): ClusterRangeSnapshot {
  return Object.freeze({
    clusterIndex,
    firstIndex: cluster.firstIndex,
    indexCount: cluster.indexCount,
    triangleCount: cluster.triangleCount,
  });
}

function snapshotPreparedNode(node: ClusterHierarchyNode): PreparedHierarchyNode {
  return Object.freeze({
    kind: node.kind,
    ...(node.kind === 'leaf' ? { clusterIndex: node.clusterIndex } : {
      leftChildIndex: node.leftChildIndex,
      rightChildIndex: node.rightChildIndex,
    }),
    firstLeaf: node.leafRange.firstLeaf,
    leafCount: node.leafRange.leafCount,
    min: Object.freeze([...node.bounds.min]) as unknown as readonly [number, number, number],
    max: Object.freeze([...node.bounds.max]) as unknown as readonly [number, number, number],
  });
}

function boundsEqual(a: ClusterHierarchyBounds, b: ClusterHierarchyBounds): boolean {
  return a.radius === b.radius &&
    a.center[0] === b.center[0] && a.center[1] === b.center[1] && a.center[2] === b.center[2] &&
    a.min[0] === b.min[0] && a.min[1] === b.min[1] && a.min[2] === b.min[2] &&
    a.max[0] === b.max[0] && a.max[1] === b.max[1] && a.max[2] === b.max[2];
}

function validateAndSnapshotHierarchy(
  clusters: MeshClusterResult,
  hierarchy: ClusterHierarchy,
): readonly PreparedHierarchyNode[] {
  const clusterCount = clusters.clusters.length;
  validateHierarchyHeader(hierarchy, clusterCount);
  const snapshots = new Array<PreparedHierarchyNode>(hierarchy.nodes.length);
  if (clusterCount === 0) return Object.freeze(snapshots);

  const visited = new Set<number>();
  const seenLeaves = new Set<number>();
  const visit = (nodeIndex: number): number => {
    if (!Number.isSafeInteger(nodeIndex) || nodeIndex < 0 || nodeIndex >= hierarchy.nodes.length) {
      throw new RangeError('hierarchy references an invalid node');
    }
    if (visited.has(nodeIndex)) {
      throw new RangeError('hierarchy contains a cycle or shared child node');
    }
    visited.add(nodeIndex);

    const node = hierarchy.nodes[nodeIndex];
    if (!node) throw new RangeError('hierarchy contains a missing node');
    validateNodeStructure(hierarchy, nodeIndex, node);
    const firstLeaf = node.leafRange.firstLeaf;
    const leafCount = node.leafRange.leafCount;
    if (firstLeaf + leafCount > clusterCount) {
      throw new RangeError('hierarchy leaf range exceeds source clusters');
    }

    let height = 1;
    if (node.kind === 'leaf') {
      if (node.clusterIndex >= clusterCount || seenLeaves.has(node.clusterIndex)) {
        throw new RangeError('hierarchy leaves must reference each cluster exactly once');
      }
      seenLeaves.add(node.clusterIndex);
      const descriptor = clusters.clusters[node.clusterIndex]!;
      if (!boundsEqual(node.bounds, descriptor.bounds)) {
        throw new RangeError('hierarchy leaf bounds do not match the source cluster bounds');
      }
    } else {
      const leftIndex = node.leftChildIndex;
      const rightIndex = node.rightChildIndex;
      const leftHeight = visit(leftIndex);
      const rightHeight = visit(rightIndex);
      const left = hierarchy.nodes[leftIndex]!;
      const right = hierarchy.nodes[rightIndex]!;
      if (
        left.leafRange.firstLeaf !== firstLeaf ||
        left.leafRange.firstLeaf + left.leafRange.leafCount !== right.leafRange.firstLeaf ||
        right.leafRange.firstLeaf + right.leafRange.leafCount !== firstLeaf + leafCount
      ) {
        throw new RangeError('hierarchy child ranges do not exactly cover their parent');
      }
      height = Math.max(leftHeight, rightHeight) + 1;
    }
    snapshots[nodeIndex] = snapshotPreparedNode(node);
    return height;
  };

  const rootHeight = visit(hierarchy.rootIndex!);
  if (
    visited.size !== hierarchy.nodes.length ||
    seenLeaves.size !== clusterCount ||
    rootHeight !== hierarchy.height
  ) {
    throw new RangeError('hierarchy must cover every node and source cluster exactly once');
  }
  return Object.freeze(snapshots);
}

/**
 * Prepare reusable hierarchical frustum queries.
 *
 * Preparation is O(cluster count): it validates all cluster ranges, verifies
 * every hierarchy leaf against its source descriptor, checks parent bounds,
 * and snapshots draw ranges, bounds, and triangle prefix counts. Queries then
 * traverse only classified nodes plus ranges returned for visible subtrees;
 * they do not rescan the mutable source descriptors.
 */
export function prepareClusterHierarchyVisibility(
  clusters: MeshClusterResult,
  hierarchy: ClusterHierarchy,
): PreparedClusterHierarchyVisibility {
  validateMeshClusters(clusters);
  const hierarchyNodes = validateAndSnapshotHierarchy(clusters, hierarchy);
  const clusterRanges = Object.freeze(clusters.clusters.map((cluster, index) =>
    snapshotClusterRange(index, cluster)));
  const trianglePrefix = new Array<number>(clusterRanges.length + 1).fill(0);
  for (let index = 0; index < clusterRanges.length; index += 1) {
    trianglePrefix[index + 1] = trianglePrefix[index]! + clusterRanges[index]!.triangleCount;
  }
  Object.freeze(trianglePrefix);
  const sourceIndexLength = clusters.indices.length;
  const rootIndex = hierarchy.rootIndex;

  const query = (worldMatrix: ArrayLike<number>, frustum: Frustum): ClusterHierarchyVisibilityResult => {
    validateAffineWorldMatrix(worldMatrix);
    if (clusters.indices.length !== sourceIndexLength) {
      throw new RangeError('source index buffer length changed after hierarchy query preparation');
    }
    if (clusterRanges.length === 0) {
      return Object.freeze({
        visibleRanges: Object.freeze([]),
        visibleTriangleCount: 0,
        culledTriangleCount: 0,
        totalTriangleCount: 0,
        nodesTested: 0,
        leafBoundsTested: 0,
      });
    }

    const visibleRanges: VisibleClusterRange[] = [];
    let visibleTriangleCount = 0;
    let culledTriangleCount = 0;
    let nodesTested = 0;
    let leafBoundsTested = 0;

    const appendRanges = (firstLeaf: number, leafCount: number): number => {
      let count = 0;
      for (let clusterIndex = firstLeaf; clusterIndex < firstLeaf + leafCount; clusterIndex += 1) {
        const range = clusterRanges[clusterIndex];
        if (!range) throw new RangeError('prepared hierarchy range is out of bounds');
        visibleRanges.push(range);
        count += range.triangleCount;
      }
      return count;
    };

    const traverse = (nodeIndex: number): void => {
      const node = hierarchyNodes[nodeIndex];
      if (!node) throw new RangeError('prepared hierarchy node is missing');
      const worldBounds = transformAabbToWorld(
        node.min,
        node.max,
        worldMatrix,
        'prepared hierarchy node ' + nodeIndex,
      );
      const relation: FrustumRelation = classifyWorldAabb(frustum, worldBounds.min, worldBounds.max);
      nodesTested += 1;
      if (node.kind === 'leaf') leafBoundsTested += 1;

      if (relation === 'outside') {
        culledTriangleCount += trianglePrefix[node.firstLeaf + node.leafCount]! - trianglePrefix[node.firstLeaf]!;
        return;
      }
      if (relation === 'inside') {
        visibleTriangleCount += appendRanges(node.firstLeaf, node.leafCount);
        return;
      }
      if (node.kind === 'leaf') {
        visibleTriangleCount += appendRanges(node.clusterIndex!, 1);
        return;
      }
      traverse(node.leftChildIndex!);
      traverse(node.rightChildIndex!);
    };

    traverse(rootIndex!);
    return Object.freeze({
      visibleRanges: Object.freeze(visibleRanges),
      visibleTriangleCount,
      culledTriangleCount,
      totalTriangleCount: visibleTriangleCount + culledTriangleCount,
      nodesTested,
      leafBoundsTested,
    });
  };

  return Object.freeze({ query });
}

/**
 * Convenience one-shot query. It prepares/validates the full tree on every call;
 * applications with repeated camera frames should prepare once and reuse query().
 */
export function selectVisibleClustersHierarchically(
  clusters: MeshClusterResult,
  hierarchy: ClusterHierarchy,
  worldMatrix: ArrayLike<number>,
  frustum: Frustum,
): ClusterHierarchyVisibilityResult {
  return prepareClusterHierarchyVisibility(clusters, hierarchy).query(worldMatrix, frustum);
}
