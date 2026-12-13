export class MeshBvhError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'MeshBvhError';
  }
}

export interface MeshBvhBuildOptions {
  /** Maximum number of triangles in a leaf; defaults to 8. */
  readonly leafTriangleLimit?: number;
}

export interface IndexedMeshBvh {
  readonly triangleCount: number;
  readonly leafTriangleLimit: number;
}

export interface MeshBvhRayOptions {
  /** Limit the query to a finite segment in local mesh units. */
  readonly maxDistance?: number;
  /** Cull back-facing triangles. Defaults to false (two-sided). */
  readonly backfaceCulling?: boolean;
  /** Local-space rasterizer front-face winding when culling; defaults to "ccw". */
  readonly frontFace?: 'ccw' | 'cw';
  /**
   * Optional candidate filter. Returning false rejects this geometric hit and
   * continues traversal, allowing alpha-aware picking to search behind holes.
   */
  readonly acceptHit?: (hit: MeshBvhHit) => boolean;
}

export interface MeshBvhHit {
  /** Distance in local mesh units along the normalized local ray direction. */
  readonly distance: number;
  /** Local-space point on the hit triangle. */
  readonly point: readonly [number, number, number];
  /** Weights for the triangle's first, second, and third indexed vertices. */
  readonly barycentric: readonly [number, number, number];
  /** Zero-based triangle ordinal in the source index stream. */
  readonly triangleIndex: number;
}

interface Bounds {
  readonly minX: number;
  readonly minY: number;
  readonly minZ: number;
  readonly maxX: number;
  readonly maxY: number;
  readonly maxZ: number;
}

interface BvhNode extends Bounds {
  readonly left?: BvhNode;
  readonly right?: BvhNode;
  readonly start?: number;
  readonly count?: number;
}

interface BvhData {
  readonly positions: Float64Array;
  readonly indices: Uint32Array;
  readonly centroids: Float64Array;
  readonly order: Uint32Array;
  readonly root: BvhNode | undefined;
}

const privateData = new WeakMap<IndexedMeshBvh, BvhData>();

/**
 * Build a local-space binary BVH for immutable indexed triangle geometry.
 *
 * The builder copies input positions and indices, so later caller mutations do
 * not affect queries. Nodes use triangle AABBs and split the longest centroid
 * axis at the median; identical centroids form a larger leaf instead of
 * recursing without progress. Empty geometry produces an empty queryable tree.
 * This is a CPU static-mesh prototype, not a renderer or a Nanite-style system.
 */
export function buildIndexedMeshBvh(
  positions: ArrayLike<number>,
  indices: ArrayLike<number>,
  options: MeshBvhBuildOptions = {},
): IndexedMeshBvh {
  validateArray(positions, 'positions');
  validateArray(indices, 'indices');
  if (positions.length % 3 !== 0) {
    throw new MeshBvhError('positions length must be divisible by three');
  }
  if (indices.length % 3 !== 0) {
    throw new MeshBvhError('indices length must be divisible by three');
  }
  if (options === null || typeof options !== 'object') {
    throw new MeshBvhError('options must be an object');
  }
  const leafLimit = options.leafTriangleLimit ?? 8;
  if (!Number.isSafeInteger(leafLimit) || leafLimit < 1 || leafLimit > 65536) {
    throw new MeshBvhError('leafTriangleLimit must be an integer in [1, 65536]');
  }

  const vertexCount = positions.length / 3;
  const triangleCount = indices.length / 3;
  const copiedPositions = new Float64Array(positions.length);
  for (let i = 0; i < positions.length; i += 1) {
    copiedPositions[i] = finiteFloat32(positions[i], `positions component ${i}`);
  }
  const copiedIndices = new Uint32Array(indices.length);
  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    for (let corner = 0; corner < 3; corner += 1) {
      const offset = triangle * 3 + corner;
      const index = indices[offset];
      if (!Number.isSafeInteger(index) || index! < 0 || index! >= vertexCount) {
        throw new MeshBvhError(`triangle ${triangle} contains an index outside the vertex array`);
      }
      copiedIndices[offset] = index!;
    }
  }

  const centroids = new Float64Array(triangleCount * 3);
  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    const indexOffset = triangle * 3;
    for (let axis = 0; axis < 3; axis += 1) {
      const a = copiedPositions[copiedIndices[indexOffset]! * 3 + axis]!;
      const b = copiedPositions[copiedIndices[indexOffset + 1]! * 3 + axis]!;
      const c = copiedPositions[copiedIndices[indexOffset + 2]! * 3 + axis]!;
      centroids[triangle * 3 + axis] = a / 3 + b / 3 + c / 3;
    }
  }

  const order = Uint32Array.from({ length: triangleCount }, (_, index) => index);
  const root = triangleCount === 0
    ? undefined
    : buildNode(copiedPositions, copiedIndices, centroids, order, 0, triangleCount, leafLimit);
  const handle: IndexedMeshBvh = Object.freeze({ triangleCount, leafTriangleLimit: leafLimit });
  privateData.set(handle, { positions: copiedPositions, indices: copiedIndices, centroids, order, root });
  return handle;
}

/**
 * Query the nearest local-space hit. The ray direction is normalized internally
 * so distance is in mesh-local units. For comparisons across differently
 * transformed objects, transform geometry/rays into one common space first.
 */
export function intersectIndexedMeshBvh(
  bvh: IndexedMeshBvh,
  origin: ArrayLike<number>,
  direction: ArrayLike<number>,
  options: MeshBvhRayOptions = {},
): MeshBvhHit | undefined {
  if (options === null || typeof options !== 'object') {
    throw new MeshBvhError('query options must be an object');
  }
  const data = bvh === null || typeof bvh !== 'object' ? undefined : privateData.get(bvh);
  if (data === undefined) throw new MeshBvhError('bvh was not created by buildIndexedMeshBvh');
  validateVector(origin, 'origin');
  validateVector(direction, 'direction');
  if (options.maxDistance !== undefined && (!Number.isFinite(options.maxDistance) || options.maxDistance < 0)) {
    throw new MeshBvhError('maxDistance must be finite and nonnegative');
  }
  if (options.backfaceCulling !== undefined && typeof options.backfaceCulling !== 'boolean') {
    throw new MeshBvhError('backfaceCulling must be a boolean');
  }
  if (options.acceptHit !== undefined && typeof options.acceptHit !== 'function') {
    throw new MeshBvhError('acceptHit must be a function');
  }
  const frontFace = options.frontFace ?? 'ccw';
  if (frontFace !== 'ccw' && frontFace !== 'cw') {
    throw new MeshBvhError('frontFace must be "ccw" or "cw"');
  }
  const directionLength = Math.hypot(direction[0]!, direction[1]!, direction[2]!);
  if (!(directionLength > 0) || !Number.isFinite(directionLength)) {
    throw new MeshBvhError('direction must have non-zero finite length');
  }
  const rayOrigin: [number, number, number] = [origin[0]!, origin[1]!, origin[2]!];
  const rayDirection: [number, number, number] = [
    direction[0]! / directionLength,
    direction[1]! / directionLength,
    direction[2]! / directionLength,
  ];
  if (data.root === undefined) return undefined;

  let nearest: MeshBvhHit | undefined;
  const stack: BvhNode[] = [data.root];
  while (stack.length > 0) {
    const node = stack.pop()!;
    const limit = nearest?.distance ?? options.maxDistance;
    if (intersectBounds(node, rayOrigin, rayDirection, limit) === undefined) continue;
    if (node.count !== undefined && node.start !== undefined) {
      const end = node.start + node.count;
      for (let orderIndex = node.start; orderIndex < end; orderIndex += 1) {
        const triangle = data.order[orderIndex]!;
        const hit = intersectTriangle(data, triangle, rayOrigin, rayDirection, options.backfaceCulling === true, frontFace);
        if (hit !== undefined && (limit === undefined || hit.distance <= limit) &&
            (options.acceptHit === undefined || options.acceptHit(hit)) &&
            (nearest === undefined || hit.distance < nearest.distance ||
            (hit.distance === nearest.distance && hit.triangleIndex < nearest.triangleIndex))) nearest = hit;
      }
      continue;
    }

    const left = node.left;
    const right = node.right;
    if (left === undefined) {
      if (right !== undefined) stack.push(right);
      continue;
    }
    if (right === undefined) {
      stack.push(left);
      continue;
    }
    const leftEnter = intersectBounds(left, rayOrigin, rayDirection, limit);
    const rightEnter = intersectBounds(right, rayOrigin, rayDirection, limit);
    if (leftEnter === undefined && rightEnter === undefined) continue;
    if (rightEnter === undefined || (leftEnter !== undefined && leftEnter <= rightEnter)) {
      if (rightEnter !== undefined) stack.push(right);
      stack.push(left);
    } else {
      if (leftEnter !== undefined) stack.push(left);
      stack.push(right);
    }
  }
  return nearest;
}

/** Visit local-space triangle candidates in overlapping BVH leaves. */
export function visitIndexedMeshBvhTriangles(
  bvh: IndexedMeshBvh,
  min: readonly [number, number, number], max: readonly [number, number, number],
  visit: (index: number, a: readonly [number, number, number], b: readonly [number, number, number],
    c: readonly [number, number, number]) => void,
): void {
  const data = privateData.get(bvh);
  if (!data) throw new MeshBvhError('bvh was not created by buildIndexedMeshBvh');
  if (!data.root) return;
  const stack = [data.root];
  const readVertex = (index: number): readonly [number, number, number] => {
    const offset = data.indices[index]! * 3;
    return [data.positions[offset]!, data.positions[offset + 1]!, data.positions[offset + 2]!];
  };
  while (stack.length) {
    const node = stack.pop()!;
    if (node.minX > max[0] || node.maxX < min[0] || node.minY > max[1] ||
        node.maxY < min[1] || node.minZ > max[2] || node.maxZ < min[2]) continue;
    if (node.start !== undefined && node.count !== undefined) {
      for (let cursor = node.start; cursor < node.start + node.count; cursor++) {
        const triangle = data.order[cursor]!;
        const offset = triangle * 3;
        visit(triangle, readVertex(offset), readVertex(offset + 1), readVertex(offset + 2));
      }
    }
    if (node.right) stack.push(node.right);
    if (node.left) stack.push(node.left);
  }
}

/** Read the source triangle's geometric normal without keeping a second mesh copy. */
export function indexedMeshBvhTriangleNormal(bvh: IndexedMeshBvh, triangle: number): readonly [number, number, number] {
  const data = privateData.get(bvh);
  if (!data || !Number.isSafeInteger(triangle) || triangle < 0 || triangle >= bvh.triangleCount) {
    throw new MeshBvhError('triangle is outside the indexed BVH');
  }
  const { positions, indices } = data;
  const a = indices[triangle * 3]! * 3, b = indices[triangle * 3 + 1]! * 3, c = indices[triangle * 3 + 2]! * 3;
  const ux = positions[b]! - positions[a]!, uy = positions[b + 1]! - positions[a + 1]!, uz = positions[b + 2]! - positions[a + 2]!;
  const vx = positions[c]! - positions[a]!, vy = positions[c + 1]! - positions[a + 1]!, vz = positions[c + 2]! - positions[a + 2]!;
  const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
  const length = Math.hypot(x, y, z);
  if (!(length > 0)) throw new MeshBvhError('triangle is degenerate');
  return [x / length, y / length, z / length];
}

function buildNode(
  positions: Float64Array,
  indices: Uint32Array,
  centroids: Float64Array,
  order: Uint32Array,
  start: number,
  end: number,
  leafLimit: number,
): BvhNode {
  const bounds = triangleBounds(positions, indices, order, start, end);
  const count = end - start;
  if (count <= leafLimit) return { ...bounds, start, count };

  let centroidMinX = Infinity, centroidMinY = Infinity, centroidMinZ = Infinity;
  let centroidMaxX = -Infinity, centroidMaxY = -Infinity, centroidMaxZ = -Infinity;
  for (let i = start; i < end; i += 1) {
    const triangle = order[i]! * 3;
    const x = centroids[triangle]!, y = centroids[triangle + 1]!, z = centroids[triangle + 2]!;
    centroidMinX = Math.min(centroidMinX, x); centroidMaxX = Math.max(centroidMaxX, x);
    centroidMinY = Math.min(centroidMinY, y); centroidMaxY = Math.max(centroidMaxY, y);
    centroidMinZ = Math.min(centroidMinZ, z); centroidMaxZ = Math.max(centroidMaxZ, z);
  }
  const extentX = centroidMaxX - centroidMinX;
  const extentY = centroidMaxY - centroidMinY;
  const extentZ = centroidMaxZ - centroidMinZ;
  const axis = extentX >= extentY && extentX >= extentZ ? 0 : extentY >= extentZ ? 1 : 2;
  const min = axis === 0 ? centroidMinX : axis === 1 ? centroidMinY : centroidMinZ;
  const max = axis === 0 ? centroidMaxX : axis === 1 ? centroidMaxY : centroidMaxZ;
  if (!(max > min)) return { ...bounds, start, count };

  const sorted = Array.from(order.subarray(start, end));
  sorted.sort((a, b) => centroids[a * 3 + axis]! - centroids[b * 3 + axis]! || a - b);
  order.set(sorted, start);
  const middle = start + Math.floor(count / 2);
  if (middle <= start || middle >= end) return { ...bounds, start, count };
  return {
    ...bounds,
    left: buildNode(positions, indices, centroids, order, start, middle, leafLimit),
    right: buildNode(positions, indices, centroids, order, middle, end, leafLimit),
  };
}

function triangleBounds(
  positions: Float64Array,
  indices: Uint32Array,
  order: Uint32Array,
  start: number,
  end: number,
): Bounds {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let orderIndex = start; orderIndex < end; orderIndex += 1) {
    const triangle = order[orderIndex]! * 3;
    for (let corner = 0; corner < 3; corner += 1) {
      const vertex = indices[triangle + corner]! * 3;
      const x = positions[vertex]!, y = positions[vertex + 1]!, z = positions[vertex + 2]!;
      minX = Math.min(minX, x); minY = Math.min(minY, y); minZ = Math.min(minZ, z);
      maxX = Math.max(maxX, x); maxY = Math.max(maxY, y); maxZ = Math.max(maxZ, z);
    }
  }
  const padX = 16 * Number.EPSILON * Math.max(1, Math.abs(minX), Math.abs(maxX));
  const padY = 16 * Number.EPSILON * Math.max(1, Math.abs(minY), Math.abs(maxY));
  const padZ = 16 * Number.EPSILON * Math.max(1, Math.abs(minZ), Math.abs(maxZ));
  return {
    minX: minX - padX, minY: minY - padY, minZ: minZ - padZ,
    maxX: maxX + padX, maxY: maxY + padY, maxZ: maxZ + padZ,
  };
}

function intersectBounds(
  bounds: Bounds,
  origin: readonly [number, number, number],
  direction: readonly [number, number, number],
  maxDistance: number | undefined,
): number | undefined {
  let enter = 0;
  let exit = maxDistance ?? Infinity;
  const mins = [bounds.minX, bounds.minY, bounds.minZ];
  const maxs = [bounds.maxX, bounds.maxY, bounds.maxZ];
  for (let axis = 0; axis < 3; axis += 1) {
    const d = direction[axis]!;
    const o = origin[axis]!;
    const min = mins[axis]!;
    const max = maxs[axis]!;
    if (d === 0) {
      if (o < min || o > max) return undefined;
      continue;
    }
    let near = (min - o) / d;
    let far = (max - o) / d;
    if (near > far) [near, far] = [far, near];
    enter = Math.max(enter, near);
    exit = Math.min(exit, far);
    if (exit < enter) return undefined;
  }
  return enter;
}

function intersectTriangle(
  data: BvhData,
  triangle: number,
  origin: readonly [number, number, number],
  direction: readonly [number, number, number],
  backfaceCulling: boolean,
  frontFace: 'ccw' | 'cw',
): MeshBvhHit | undefined {
  const offset = triangle * 3;
  const aIndex = data.indices[offset]! * 3;
  const bIndex = data.indices[offset + 1]! * 3;
  const cIndex = data.indices[offset + 2]! * 3;
  const ax = data.positions[aIndex]!, ay = data.positions[aIndex + 1]!, az = data.positions[aIndex + 2]!;
  const e1x = data.positions[bIndex]! - ax, e1y = data.positions[bIndex + 1]! - ay, e1z = data.positions[bIndex + 2]! - az;
  const e2x = data.positions[cIndex]! - ax, e2y = data.positions[cIndex + 1]! - ay, e2z = data.positions[cIndex + 2]! - az;
  const px = direction[1] * e2z - direction[2] * e2y;
  const py = direction[2] * e2x - direction[0] * e2z;
  const pz = direction[0] * e2y - direction[1] * e2x;
  const determinant = e1x * px + e1y * py + e1z * pz;
  const edgeScale = Math.hypot(e1x, e1y, e1z) * Math.hypot(e2x, e2y, e2z);
  if (!(edgeScale > 0) || !Number.isFinite(edgeScale)) return undefined;
  const tolerance = 32 * Number.EPSILON * edgeScale;
  if (backfaceCulling) {
    const isFrontFacing = frontFace === 'ccw'
      ? determinant > tolerance
      : determinant < -tolerance;
    if (!isFrontFacing) return undefined;
  } else if (Math.abs(determinant) <= tolerance) {
    return undefined;
  }

  const inverseDeterminant = 1 / determinant;
  const tx = origin[0] - ax, ty = origin[1] - ay, tz = origin[2] - az;
  const u = (tx * px + ty * py + tz * pz) * inverseDeterminant;
  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;
  const v = (direction[0] * qx + direction[1] * qy + direction[2] * qz) * inverseDeterminant;
  const baryTolerance = 1e-12;
  if (u < -baryTolerance || v < -baryTolerance || u + v > 1 + baryTolerance) return undefined;
  const distance = (e2x * qx + e2y * qy + e2z * qz) * inverseDeterminant;
  if (!Number.isFinite(distance) || distance < 0) return undefined;

  const barycentric = normalizeBarycentric(1 - u - v, u, v);
  return {
    distance,
    point: [
      finiteResult(origin[0] + direction[0] * distance, 'hit x'),
      finiteResult(origin[1] + direction[1] * distance, 'hit y'),
      finiteResult(origin[2] + direction[2] * distance, 'hit z'),
    ],
    barycentric,
    triangleIndex: triangle,
  };
}

function normalizeBarycentric(a: number, b: number, c: number): readonly [number, number, number] {
  const wa = Math.max(0, Math.min(1, a));
  const wb = Math.max(0, Math.min(1, b));
  const wc = Math.max(0, Math.min(1, c));
  const sum = wa + wb + wc;
  return [wa / sum, wb / sum, wc / sum];
}

function validateArray(values: ArrayLike<number>, label: string): void {
  if (values === null || typeof values !== 'object' || !Number.isSafeInteger(values.length) || values.length < 0) {
    throw new MeshBvhError(`${label} must be an array-like value`);
  }
}

function validateVector(values: ArrayLike<number>, label: string): void {
  validateArray(values, label);
  if (values.length !== 3) throw new MeshBvhError(`${label} must contain exactly three components`);
  for (let i = 0; i < 3; i += 1) {
    if (!Number.isFinite(values[i])) throw new MeshBvhError(`${label} component ${i} must be finite`);
  }
}

function finiteFloat32(value: number | undefined, label: string): number {
  if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
    throw new MeshBvhError(`${label} must be a finite Float32 value`);
  }
  return value;
}

function finiteResult(value: number, label: string): number {
  if (!Number.isFinite(value)) throw new MeshBvhError(`BVH ${label} is non-finite`);
  return value;
}
