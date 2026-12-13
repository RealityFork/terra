/**
 * CPU coarse selection for an existing GPU cluster-culling command buffer.
 *
 * Build one hierarchy and prepared selector per primitive/material. Query one
 * instance transform at a time; do not share a local-space hierarchy across
 * instances unless each query supplies that instance's world matrix.
 * Deformed vertices must remain within the prepared local cluster bounds, or
 * the bounds and hierarchy must be rebuilt. The GPU fine-cull dispatch still
 * processes every cluster. Returned candidates let the CPU skip indirect draws
 * for branches that are definitely outside.
 *
 * Sphere tests deliberately use a larger relative margin than the GPU shader
 * (2e-5 vs 1e-6) and expand transformed radii for f32 conversion. This keeps
 * the CPU candidate list conservative relative to the existing GPU culler.
 * It can retain extra commands, especially near frustum planes.
 */

import { prepareClusterHierarchyVisibility } from './cluster-hierarchy-visibility.ts';
import type { ClusterHierarchy, ClusterHierarchyNode } from './cluster-hierarchy.ts';
import type { Frustum, FrustumPlane } from './frustum.ts';
import type { MeshClusterResult } from './mesh-clusters.ts';

const CONSERVATIVE_RELATIVE_MARGIN = 2e-5;
const TRANSFORM_ROUNDING_MARGIN = 32 * Number.EPSILON;

export interface HierarchicalDrawRange {
  readonly clusterIndex: number;
  readonly firstIndex: number;
  readonly indexCount: number;
  readonly triangleCount: number;
}

export interface HierarchicalDrawSelection {
  /** Candidate GPU indirect commands; every GPU-visible cluster must be included. */
  readonly visibleRanges: readonly HierarchicalDrawRange[];
  readonly visibleTriangleCount: number;
  readonly culledTriangleCount: number;
  readonly totalTriangleCount: number;
  readonly nodesTested: number;
  readonly leafBoundsTested: number;
}

export interface PreparedHierarchicalDrawSelection {
  readonly clusterCount: number;
  /** Query one instance world transform and a world-space inward frustum. */
  query(worldMatrix: ArrayLike<number>, frustum: Frustum): HierarchicalDrawSelection;
}

interface NodeSnapshot {
  readonly kind: 'leaf' | 'internal';
  readonly clusterIndex?: number;
  readonly leftChildIndex?: number;
  readonly rightChildIndex?: number;
  readonly firstLeaf: number;
  readonly leafCount: number;
  readonly center: readonly [number, number, number];
  readonly radius: number;
}

function finite(value: number, label: string): void {
  if (!Number.isFinite(value)) throw new TypeError(label + ' must be finite');
}

function validateWorldMatrix(matrix: ArrayLike<number>): void {
  if (matrix.length !== 16) throw new RangeError('world matrix must contain exactly 16 values');
  for (let index = 0; index < 16; index += 1) finite(matrix[index]!, 'world matrix[' + index + ']');
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new RangeError('world matrix must be affine and column-major');
  }
}

function validateFrustum(frustum: Frustum): void {
  if (!frustum || !Array.isArray(frustum.planes) || frustum.planes.length !== 6) {
    throw new TypeError('frustum must contain six inward-facing planes');
  }
  for (let index = 0; index < 6; index += 1) {
    const plane = frustum.planes[index] as FrustumPlane | undefined;
    if (!plane || !plane.normal || plane.normal.length !== 3) {
      throw new TypeError('frustum plane ' + index + ' must have a vec3 normal');
    }
    for (let axis = 0; axis < 3; axis += 1) finite(plane.normal[axis]!, 'frustum normal');
    finite(plane.distance, 'frustum distance');
    if (Math.hypot(plane.normal[0], plane.normal[1], plane.normal[2]) <= 0) {
      throw new RangeError('frustum plane normal must be nonzero');
    }
  }
}

function maxAffineStretch(matrix: ArrayLike<number>): number {
  // Upper bounds on the spectral norm: Frobenius and sqrt(norm1 * normInf).
  let frobeniusSquared = 0;
  let norm1 = 0;
  let normInfinity = 0;
  for (let column = 0; column < 3; column += 1) {
    let columnSum = 0;
    for (let row = 0; row < 3; row += 1) {
      const value = Math.abs(matrix[column * 4 + row]!);
      frobeniusSquared += value * value;
      columnSum += value;
    }
    norm1 = Math.max(norm1, columnSum);
  }
  for (let row = 0; row < 3; row += 1) {
    normInfinity = Math.max(
      normInfinity,
      Math.abs(matrix[row]!) + Math.abs(matrix[4 + row]!) + Math.abs(matrix[8 + row]!),
    );
  }
  const frobenius = Math.sqrt(frobeniusSquared);
  const induced = Math.sqrt(norm1 * normInfinity);
  const stretch = Math.min(frobenius, induced);
  if (!Number.isFinite(stretch)) throw new RangeError('world transform stretch is non-finite');
  return stretch + Math.max(1, stretch) * TRANSFORM_ROUNDING_MARGIN;
}

function transformSphere(
  center: readonly [number, number, number],
  radius: number,
  matrix: ArrayLike<number>,
  stretch: number,
): { center: readonly [number, number, number]; radius: number } {
  const x = center[0];
  const y = center[1];
  const z = center[2];
  const worldCenter: [number, number, number] = [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
  if (!worldCenter.every(Number.isFinite)) throw new RangeError('transformed sphere center is non-finite');

  // Account for rounding the center to f32 and round the radius outward.
  const packedCenter = worldCenter.map(Math.fround) as [number, number, number];
  if (!packedCenter.every(Number.isFinite)) throw new RangeError('transformed sphere center is not representable as f32');
  const centerShift = Math.hypot(
    packedCenter[0] - worldCenter[0],
    packedCenter[1] - worldCenter[1],
    packedCenter[2] - worldCenter[2],
  );
  const rawRadius = radius * stretch + centerShift;
  if (!Number.isFinite(rawRadius)) throw new RangeError('transformed sphere radius is non-finite');
  let packedRadius = Math.fround(rawRadius);
  if (!Number.isFinite(packedRadius)) throw new RangeError('transformed sphere radius is not representable as f32');
  if (packedRadius < rawRadius) {
    const bits = new Uint32Array(new Float32Array([packedRadius]).buffer);
    bits[0] = bits[0]! + 1;
    packedRadius = new Float32Array(bits.buffer)[0]!;
  }
  const expanded = packedRadius + Math.max(1, packedRadius) * TRANSFORM_ROUNDING_MARGIN;
  return { center: packedCenter, radius: expanded };
}

function classifyGpuConservativeSphere(
  frustum: Frustum,
  center: readonly [number, number, number],
  radius: number,
): 'outside' | 'intersect' | 'inside' {
  let inside = true;
  for (const plane of frustum.planes) {
    const [nx, ny, nz] = plane.normal;
    const normalLength = Math.hypot(nx, ny, nz);
    const distance = nx * center[0] + ny * center[1] + nz * center[2] + plane.distance;
    const supportRadius = radius * normalLength;
    const magnitude =
      Math.abs(nx * center[0]) + Math.abs(ny * center[1]) + Math.abs(nz * center[2]) +
      Math.abs(plane.distance) + supportRadius + 1;
    const margin = magnitude * CONSERVATIVE_RELATIVE_MARGIN;
    if (distance < -supportRadius - margin) return 'outside';
    if (distance <= supportRadius + margin) inside = false;
  }
  return inside ? 'inside' : 'intersect';
}

function snapshotNode(node: ClusterHierarchyNode): NodeSnapshot {
  return Object.freeze({
    kind: node.kind,
    ...(node.kind === 'leaf' ? { clusterIndex: node.clusterIndex } : {
      leftChildIndex: node.leftChildIndex,
      rightChildIndex: node.rightChildIndex,
    }),
    firstLeaf: node.leafRange.firstLeaf,
    leafCount: node.leafRange.leafCount,
    center: Object.freeze([...node.bounds.center]) as unknown as readonly [number, number, number],
    radius: node.bounds.radius,
  });
}

/**
 * Validate and snapshot a hierarchy once for repeated frame queries.
 * Preparation is O(number of clusters); query cost is proportional to visited
 * nodes plus returned ranges. A query transforms bounds for just the one
 * instance passed to it.
 */
export function prepareHierarchicalDrawSelection(
  clusters: MeshClusterResult,
  hierarchy: ClusterHierarchy,
): PreparedHierarchicalDrawSelection {
  // Existing prepared visibility validates index coverage and all tree/leaf
  // bounds before this module snapshots the spheres used by conservative tests.
  prepareClusterHierarchyVisibility(clusters, hierarchy);
  const nodes = Object.freeze(hierarchy.nodes.map(snapshotNode));
  const ranges = Object.freeze(clusters.clusters.map((cluster, clusterIndex) => Object.freeze({
    clusterIndex,
    firstIndex: cluster.firstIndex,
    indexCount: cluster.indexCount,
    triangleCount: cluster.triangleCount,
  })));
  const trianglePrefix = new Array<number>(ranges.length + 1).fill(0);
  for (let index = 0; index < ranges.length; index += 1) {
    trianglePrefix[index + 1] = trianglePrefix[index]! + ranges[index]!.triangleCount;
  }
  Object.freeze(trianglePrefix);
  const rootIndex = hierarchy.rootIndex;

  const query = (worldMatrix: ArrayLike<number>, frustum: Frustum): HierarchicalDrawSelection => {
    validateWorldMatrix(worldMatrix);
    validateFrustum(frustum);
    if (ranges.length === 0) {
      return Object.freeze({
        visibleRanges: Object.freeze([]),
        visibleTriangleCount: 0,
        culledTriangleCount: 0,
        totalTriangleCount: 0,
        nodesTested: 0,
        leafBoundsTested: 0,
      });
    }
    const stretch = maxAffineStretch(worldMatrix);
    const visibleRanges: HierarchicalDrawRange[] = [];
    let visibleTriangleCount = 0;
    let culledTriangleCount = 0;
    let nodesTested = 0;
    let leafBoundsTested = 0;

    const appendRange = (index: number): void => {
      const range = ranges[index];
      if (!range) throw new RangeError('hierarchy leaf maps outside the cluster list');
      visibleRanges.push(range);
      visibleTriangleCount += range.triangleCount;
    };
    const appendSubtree = (firstLeaf: number, leafCount: number): void => {
      for (let index = firstLeaf; index < firstLeaf + leafCount; index += 1) appendRange(index);
    };

    const traverse = (nodeIndex: number): void => {
      const node = nodes[nodeIndex];
      if (!node) throw new RangeError('hierarchy node is missing');
      const worldSphere = transformSphere(node.center, node.radius, worldMatrix, stretch);
      const relation = classifyGpuConservativeSphere(frustum, worldSphere.center, worldSphere.radius);
      nodesTested += 1;
      if (node.kind === 'leaf') leafBoundsTested += 1;

      if (relation === 'outside') {
        culledTriangleCount += trianglePrefix[node.firstLeaf + node.leafCount]! - trianglePrefix[node.firstLeaf]!;
        return;
      }
      if (relation === 'inside') {
        appendSubtree(node.firstLeaf, node.leafCount);
        return;
      }
      if (node.kind === 'leaf') {
        appendRange(node.clusterIndex!);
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
  return Object.freeze({ clusterCount: ranges.length, query });
}
