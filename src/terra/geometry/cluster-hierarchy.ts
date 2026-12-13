/**
 * Balanced CPU hierarchy over the existing Morton-ordered mesh clusters.
 *
 * Leaves reference cluster indices and retain the source index ranges; this
 * builds no geometry, LODs, GPU traversal, or draw commands.
 */

import type { MeshClusterBounds, MeshClusterResult } from './mesh-clusters.ts';

export interface ClusterHierarchyBounds extends MeshClusterBounds {}

export interface ClusterLeafRange {
  /** Inclusive position in the Morton-ordered leaf sequence. */
  readonly firstLeaf: number;
  /** Number of leaves in this subtree. */
  readonly leafCount: number;
}

interface ClusterHierarchyNodeBase {
  readonly bounds: ClusterHierarchyBounds;
  readonly leafRange: ClusterLeafRange;
}

export interface ClusterHierarchyLeaf extends ClusterHierarchyNodeBase {
  readonly kind: 'leaf';
  /** Index into the original MeshClusterResult.clusters array. */
  readonly clusterIndex: number;
}

export interface ClusterHierarchyInternalNode extends ClusterHierarchyNodeBase {
  readonly kind: 'internal';
  readonly leftChildIndex: number;
  readonly rightChildIndex: number;
}

export type ClusterHierarchyNode = ClusterHierarchyLeaf | ClusterHierarchyInternalNode;

export interface ClusterHierarchy {
  /** Nodes are stored in deterministic postorder; empty input has no root. */
  readonly nodes: readonly ClusterHierarchyNode[];
  readonly rootIndex: number | null;
  readonly leafCount: number;
  /** Root-to-leaf node count; zero for empty input. */
  readonly height: number;
}

function validateBounds(bounds: MeshClusterBounds, clusterIndex: number): void {
  if (bounds === null || typeof bounds !== 'object') {
    throw new TypeError(`cluster ${clusterIndex} must have bounds`);
  }
  if (bounds.min.length !== 3 || bounds.max.length !== 3 || bounds.center.length !== 3) {
    throw new RangeError(`cluster ${clusterIndex} bounds must use vec3 values`);
  }
  for (let axis = 0; axis < 3; axis += 1) {
    if (
      !Number.isFinite(bounds.min[axis]) ||
      !Number.isFinite(bounds.max[axis]) ||
      !Number.isFinite(bounds.center[axis])
    ) {
      throw new TypeError(`cluster ${clusterIndex} bounds must be finite`);
    }
    if (bounds.min[axis]! > bounds.max[axis]!) {
      throw new RangeError(`cluster ${clusterIndex} bounds minimum must not exceed maximum`);
    }
  }
  if (!Number.isFinite(bounds.radius) || bounds.radius < 0) {
    throw new RangeError(`cluster ${clusterIndex} sphere radius must be finite and nonnegative`);
  }
}

function validateInput(result: MeshClusterResult): void {
  if (result === null || typeof result !== 'object' || !(result.indices instanceof Uint32Array)) {
    throw new TypeError('mesh cluster result must contain a Uint32Array index buffer');
  }
  if (!Array.isArray(result.clusters)) {
    throw new TypeError('mesh cluster descriptors must be an array');
  }
  if (!Number.isSafeInteger(result.sourceTriangleCount) || result.sourceTriangleCount < 0) {
    throw new RangeError('sourceTriangleCount must be a nonnegative safe integer');
  }
  if (result.indices.length % 3 !== 0) {
    throw new RangeError('packed index count must be divisible by three');
  }
  if (result.sourceTriangleCount * 3 !== result.indices.length) {
    throw new RangeError('sourceTriangleCount * 3 must equal the packed index count');
  }

  let nextExpectedIndex = 0;
  let triangleCount = 0;
  for (let clusterIndex = 0; clusterIndex < result.clusters.length; clusterIndex += 1) {
    const cluster = result.clusters[clusterIndex];
    if (cluster === undefined) throw new TypeError(`cluster ${clusterIndex} is missing`);
    if (!Number.isSafeInteger(cluster.firstIndex) || cluster.firstIndex !== nextExpectedIndex) {
      throw new RangeError('cluster index ranges must be contiguous, ordered, and non-overlapping');
    }
    if (
      !Number.isSafeInteger(cluster.indexCount) ||
      cluster.indexCount <= 0 ||
      cluster.indexCount % 3 !== 0
    ) {
      throw new RangeError(`cluster ${clusterIndex} indexCount must be a positive multiple of three`);
    }
    if (!Number.isSafeInteger(cluster.triangleCount) || cluster.triangleCount <= 0) {
      throw new RangeError(`cluster ${clusterIndex} triangleCount must be a positive safe integer`);
    }
    if (cluster.indexCount !== cluster.triangleCount * 3) {
      throw new RangeError(`cluster ${clusterIndex} indexCount must equal triangleCount * 3`);
    }
    const endIndex = cluster.firstIndex + cluster.indexCount;
    if (endIndex > result.indices.length) {
      throw new RangeError(`cluster ${clusterIndex} index range exceeds packed indices`);
    }
    validateBounds(cluster.bounds, clusterIndex);
    nextExpectedIndex = endIndex;
    triangleCount += cluster.triangleCount;
  }

  if (nextExpectedIndex !== result.indices.length) {
    throw new RangeError('cluster ranges must cover the packed index buffer exactly');
  }
  if (triangleCount !== result.sourceTriangleCount) {
    throw new RangeError('cluster triangle counts must cover sourceTriangleCount exactly');
  }
}

function copyBounds(bounds: MeshClusterBounds): ClusterHierarchyBounds {
  return Object.freeze({
    center: Object.freeze([...bounds.center]) as unknown as readonly [number, number, number],
    radius: bounds.radius,
    min: Object.freeze([...bounds.min]) as unknown as readonly [number, number, number],
    max: Object.freeze([...bounds.max]) as unknown as readonly [number, number, number],
  });
}

function unionBounds(left: ClusterHierarchyBounds, right: ClusterHierarchyBounds): ClusterHierarchyBounds {
  const min: [number, number, number] = [
    Math.min(left.min[0], right.min[0]),
    Math.min(left.min[1], right.min[1]),
    Math.min(left.min[2], right.min[2]),
  ];
  const max: [number, number, number] = [
    Math.max(left.max[0], right.max[0]),
    Math.max(left.max[1], right.max[1]),
    Math.max(left.max[2], right.max[2]),
  ];

  const deltaX = right.center[0] - left.center[0];
  const deltaY = right.center[1] - left.center[1];
  const deltaZ = right.center[2] - left.center[2];
  const centerDistance = Math.hypot(deltaX, deltaY, deltaZ);
  if (!Number.isFinite(centerDistance)) {
    throw new RangeError('cannot build hierarchy sphere from non-finite center distance');
  }

  let center: [number, number, number];
  let radius: number;
  if (left.radius >= centerDistance + right.radius) {
    center = [...left.center];
    radius = left.radius;
  } else if (right.radius >= centerDistance + left.radius) {
    center = [...right.center];
    radius = right.radius;
  } else if (centerDistance === 0) {
    center = [...left.center];
    radius = Math.max(left.radius, right.radius);
  } else {
    radius = centerDistance / 2 + left.radius / 2 + right.radius / 2;
    const shift = (radius - left.radius) / centerDistance;
    center = [
      left.center[0] + deltaX * shift,
      left.center[1] + deltaY * shift,
      left.center[2] + deltaZ * shift,
    ];
    // Expand outward to absorb rounding in the newly positioned sphere.
    radius += Math.max(1, radius) * Number.EPSILON * 8;
  }

  if (
    !Number.isFinite(radius) ||
    !center.every(Number.isFinite) ||
    !min.every(Number.isFinite) ||
    !max.every(Number.isFinite)
  ) {
    throw new RangeError('hierarchy union bounds must remain finite');
  }

  return Object.freeze({
    center: Object.freeze(center) as readonly [number, number, number],
    radius,
    min: Object.freeze(min) as readonly [number, number, number],
    max: Object.freeze(max) as readonly [number, number, number],
  });
}

/**
 * Build a deterministic, height-balanced binary tree over the input cluster
 * order. Each recursive split divides the contiguous cluster interval in half.
 */
export function buildClusterHierarchy(result: MeshClusterResult): ClusterHierarchy {
  validateInput(result);
  if (result.clusters.length === 0) {
    return Object.freeze({
      nodes: Object.freeze([]),
      rootIndex: null,
      leafCount: 0,
      height: 0,
    });
  }

  const nodes: ClusterHierarchyNode[] = [];

  const buildRange = (firstCluster: number, endCluster: number): { nodeIndex: number; height: number } => {
    const count = endCluster - firstCluster;
    if (count === 1) {
      const cluster = result.clusters[firstCluster]!;
      const nodeIndex = nodes.length;
      nodes.push(Object.freeze({
        kind: 'leaf' as const,
        clusterIndex: firstCluster,
        leafRange: Object.freeze({ firstLeaf: firstCluster, leafCount: 1 }),
        bounds: copyBounds(cluster.bounds),
      }));
      return { nodeIndex, height: 1 };
    }

    const midpoint = firstCluster + Math.floor(count / 2);
    const left = buildRange(firstCluster, midpoint);
    const right = buildRange(midpoint, endCluster);
    const leftNode = nodes[left.nodeIndex]!;
    const rightNode = nodes[right.nodeIndex]!;
    const nodeIndex = nodes.length;
    nodes.push(Object.freeze({
      kind: 'internal' as const,
      leftChildIndex: left.nodeIndex,
      rightChildIndex: right.nodeIndex,
      leafRange: Object.freeze({ firstLeaf: firstCluster, leafCount: count }),
      bounds: unionBounds(leftNode.bounds, rightNode.bounds),
    }));
    return { nodeIndex, height: Math.max(left.height, right.height) + 1 };
  };

  const root = buildRange(0, result.clusters.length);
  return Object.freeze({
    nodes: Object.freeze(nodes),
    rootIndex: root.nodeIndex,
    leafCount: result.clusters.length,
    height: root.height,
  });
}
