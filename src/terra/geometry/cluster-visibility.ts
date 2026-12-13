/**
 * CPU visibility selection for mesh clusters.
 *
 * This transforms each cluster's local AABB to a conservative world-space AABB
 * and classifies it against a CPU frustum. It is not GPU-driven culling and does
 * not create indirect draw commands.
 */

import { classifyWorldAabb, type Frustum, type FrustumRelation } from './frustum.ts';
import type { MeshClusterResult } from './mesh-clusters.ts';

export interface WorldAabb {
  readonly min: readonly [number, number, number];
  readonly max: readonly [number, number, number];
}

export interface VisibleMeshCluster {
  /** Index in MeshClusterResult.clusters. */
  readonly clusterIndex: number;
  /** Original descriptor, suitable for mapping the draw back to its cluster. */
  readonly descriptor: MeshClusterResult['clusters'][number];
  readonly firstIndex: number;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly worldBounds: WorldAabb;
  /** Kept as diagnostic information; both inside and intersecting clusters draw. */
  readonly relation: Exclude<FrustumRelation, 'outside'>;
}

export interface ClusterVisibilityResult {
  readonly visibleClusters: readonly VisibleMeshCluster[];
  readonly visibleTriangleCount: number;
  readonly culledTriangleCount: number;
  readonly totalTriangleCount: number;
}

function validateWorldMatrix(worldMatrix: ArrayLike<number>): void {
  if (worldMatrix.length !== 16) {
    throw new RangeError('world matrix must contain exactly 16 values');
  }
  for (let i = 0; i < 16; i += 1) {
    if (!Number.isFinite(worldMatrix[i])) {
      throw new TypeError(`world matrix value ${i} must be finite`);
    }
  }
  if (
    worldMatrix[3] !== 0 ||
    worldMatrix[7] !== 0 ||
    worldMatrix[11] !== 0 ||
    worldMatrix[15] !== 1
  ) {
    throw new RangeError('world matrix must be affine (last row [0, 0, 0, 1])');
  }
}

function validateClusterResult(result: MeshClusterResult): void {
  if (result === null || typeof result !== 'object' || !(result.indices instanceof Uint32Array)) {
    throw new TypeError('cluster result must contain a Uint32Array indices buffer');
  }
  if (!Array.isArray(result.clusters)) {
    throw new TypeError('cluster result clusters must be an array');
  }
  if (!Number.isSafeInteger(result.sourceTriangleCount) || result.sourceTriangleCount < 0) {
    throw new RangeError('cluster result sourceTriangleCount must be a nonnegative safe integer');
  }
  if (result.indices.length % 3 !== 0) {
    throw new RangeError('cluster result index count must be divisible by three');
  }
  if (result.sourceTriangleCount * 3 !== result.indices.length) {
    throw new RangeError('sourceTriangleCount * 3 must equal the packed index count');
  }

  let totalTriangles = 0;
  let nextExpectedIndex = 0;
  for (let index = 0; index < result.clusters.length; index += 1) {
    const cluster = result.clusters[index];
    if (cluster === undefined) throw new TypeError(`cluster ${index} is missing`);
    if (!Number.isSafeInteger(cluster.firstIndex) || cluster.firstIndex < 0) {
      throw new RangeError(`cluster ${index} firstIndex must be a nonnegative safe integer`);
    }
    if (cluster.firstIndex !== nextExpectedIndex) {
      throw new RangeError(`cluster ${index} ranges must form contiguous packed coverage`);
    }
    if (!Number.isSafeInteger(cluster.indexCount) || cluster.indexCount <= 0 || cluster.indexCount % 3 !== 0) {
      throw new RangeError(`cluster ${index} indexCount must be a positive multiple of three`);
    }
    if (!Number.isSafeInteger(cluster.triangleCount) || cluster.triangleCount <= 0) {
      throw new RangeError(`cluster ${index} triangleCount must be a positive safe integer`);
    }
    if (cluster.indexCount !== cluster.triangleCount * 3) {
      throw new RangeError(`cluster ${index} indexCount must equal triangleCount * 3`);
    }
    if (cluster.firstIndex + cluster.indexCount > result.indices.length) {
      throw new RangeError(`cluster ${index} index range exceeds the packed index buffer`);
    }
    nextExpectedIndex = cluster.firstIndex + cluster.indexCount;
    if (cluster.bounds === null || typeof cluster.bounds !== 'object') {
      throw new TypeError(`cluster ${index} must contain bounds`);
    }
    const { min, max } = cluster.bounds;
    if (min.length !== 3 || max.length !== 3) {
      throw new RangeError(`cluster ${index} bounds must be vec3 values`);
    }
    for (let axis = 0; axis < 3; axis += 1) {
      if (!Number.isFinite(min[axis]) || !Number.isFinite(max[axis])) {
        throw new TypeError(`cluster ${index} bounds must be finite`);
      }
      if (min[axis]! > max[axis]!) {
        throw new RangeError(`cluster ${index} bounds minimum must not exceed maximum`);
      }
    }
    totalTriangles += cluster.triangleCount;
  }
  if (nextExpectedIndex !== result.indices.length) {
    throw new RangeError('cluster ranges must cover the packed index buffer exactly');
  }
  if (totalTriangles !== result.sourceTriangleCount) {
    throw new RangeError('cluster triangle counts must cover sourceTriangleCount exactly');
  }
}

/**
 * Transform all eight corners of a local AABB using a previously validated,
 * finite affine column-major matrix, then reduce them into a conservative world AABB.
 */
export function transformAabbToWorld(
  localMin: readonly [number, number, number],
  localMax: readonly [number, number, number],
  worldMatrix: ArrayLike<number>,
  context = 'AABB',
): WorldAabb {
  const worldMin: [number, number, number] = [Infinity, Infinity, Infinity];
  const worldMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];

  for (let mask = 0; mask < 8; mask += 1) {
    const x = (mask & 1) === 0 ? localMin[0] : localMax[0];
    const y = (mask & 2) === 0 ? localMin[1] : localMax[1];
    const z = (mask & 4) === 0 ? localMin[2] : localMax[2];
    const point: [number, number, number] = [
      worldMatrix[0]! * x + worldMatrix[4]! * y + worldMatrix[8]! * z + worldMatrix[12]!,
      worldMatrix[1]! * x + worldMatrix[5]! * y + worldMatrix[9]! * z + worldMatrix[13]!,
      worldMatrix[2]! * x + worldMatrix[6]! * y + worldMatrix[10]! * z + worldMatrix[14]!,
    ];
    for (let axis = 0; axis < 3; axis += 1) {
      if (!Number.isFinite(point[axis])) {
        throw new RangeError(`world transform of ${context} is non-finite`);
      }
      worldMin[axis] = Math.min(worldMin[axis]!, point[axis]!);
      worldMax[axis] = Math.max(worldMax[axis]!, point[axis]!);
    }
  }

  return Object.freeze({
    min: Object.freeze(worldMin) as readonly [number, number, number],
    max: Object.freeze(worldMax) as readonly [number, number, number],
  });
}

/**
 * Select clusters whose transformed world AABBs are not outside the frustum.
 * The world matrix is affine and column-major. Intersecting/touching clusters
 * remain visible to avoid dropping geometry on a frustum boundary.
 */
export function selectVisibleClusters(
  clusters: MeshClusterResult,
  worldMatrix: ArrayLike<number>,
  frustum: Frustum,
): ClusterVisibilityResult {
  validateClusterResult(clusters);
  validateWorldMatrix(worldMatrix);

  const visible: VisibleMeshCluster[] = [];
  let visibleTriangleCount = 0;
  let culledTriangleCount = 0;

  for (let clusterIndex = 0; clusterIndex < clusters.clusters.length; clusterIndex += 1) {
    const descriptor = clusters.clusters[clusterIndex]!;
    const localBounds = descriptor.bounds;
    const worldBounds = transformAabbToWorld(
      localBounds.min,
      localBounds.max,
      worldMatrix,
      `cluster ${clusterIndex} bounds`,
    );
    const relation = classifyWorldAabb(frustum, worldBounds.min, worldBounds.max);

    if (relation === 'outside') {
      culledTriangleCount += descriptor.triangleCount;
      continue;
    }

    visibleTriangleCount += descriptor.triangleCount;
    visible.push(Object.freeze({
      clusterIndex,
      descriptor,
      firstIndex: descriptor.firstIndex,
      indexCount: descriptor.indexCount,
      triangleCount: descriptor.triangleCount,
      worldBounds,
      relation,
    }));
  }

  return Object.freeze({
    visibleClusters: Object.freeze(visible),
    visibleTriangleCount,
    culledTriangleCount,
    totalTriangleCount: visibleTriangleCount + culledTriangleCount,
  });
}
