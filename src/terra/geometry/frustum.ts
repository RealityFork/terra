/**
 * CPU frustum extraction and conservative bounding-volume classification.
 *
 * Matrices are column-major view-projection matrices using WebGPU clip space:
 * -w <= x <= w, -w <= y <= w, and 0 <= z <= w.
 * This module only classifies bounds on the CPU; it does not perform GPU culling.
 */

export type FrustumRelation = 'outside' | 'intersect' | 'inside';

export interface FrustumPlane {
  /** Unit-length inward-facing plane normal. Interior points have nonnegative signed distance. */
  readonly normal: readonly [number, number, number];
  /** Plane equation is dot(normal, point) + distance = 0. */
  readonly distance: number;
}

export interface Frustum {
  /** Plane order: left, right, bottom, top, near, far. */
  readonly planes: readonly [
    FrustumPlane,
    FrustumPlane,
    FrustumPlane,
    FrustumPlane,
    FrustumPlane,
    FrustumPlane,
  ];
}

const RELATIVE_EPSILON = 1e-7;

type PlaneCoefficients = readonly [number, number, number, number];

function validateMatrix(matrix: ArrayLike<number>): void {
  if (matrix.length !== 16) {
    throw new RangeError('viewProjection matrix must contain exactly 16 values');
  }
  for (let i = 0; i < 16; i += 1) {
    if (!Number.isFinite(matrix[i])) {
      throw new TypeError(`viewProjection matrix value ${i} must be finite`);
    }
  }
}

function normalizePlane(coefficients: PlaneCoefficients, label: string): FrustumPlane {
  const [x, y, z, distance] = coefficients;
  const length = Math.hypot(x, y, z);
  if (!Number.isFinite(length) || length <= Number.MIN_VALUE) {
    throw new RangeError(`Cannot extract frustum: ${label} plane is degenerate`);
  }

  return Object.freeze({
    normal: Object.freeze([x / length, y / length, z / length]) as readonly [number, number, number],
    distance: distance / length,
  });
}

/**
 * Extracts and normalizes the six inward-facing world-space planes from a
 * column-major view-projection matrix.
 */
export function extractFrustumPlanes(viewProjection: ArrayLike<number>): Frustum {
  validateMatrix(viewProjection);

  // Rows of the column-major matrix, used directly in clip inequalities.
  const rowX: PlaneCoefficients = [viewProjection[0]!, viewProjection[4]!, viewProjection[8]!, viewProjection[12]!];
  const rowY: PlaneCoefficients = [viewProjection[1]!, viewProjection[5]!, viewProjection[9]!, viewProjection[13]!];
  const rowZ: PlaneCoefficients = [viewProjection[2]!, viewProjection[6]!, viewProjection[10]!, viewProjection[14]!];
  const rowW: PlaneCoefficients = [viewProjection[3]!, viewProjection[7]!, viewProjection[11]!, viewProjection[15]!];

  const combine = (a: PlaneCoefficients, b: PlaneCoefficients, sign: 1 | -1): PlaneCoefficients => [
    a[0] + sign * b[0],
    a[1] + sign * b[1],
    a[2] + sign * b[2],
    a[3] + sign * b[3],
  ];

  const planes = [
    normalizePlane(combine(rowW, rowX, 1), 'left'),
    normalizePlane(combine(rowW, rowX, -1), 'right'),
    normalizePlane(combine(rowW, rowY, 1), 'bottom'),
    normalizePlane(combine(rowW, rowY, -1), 'top'),
    normalizePlane(rowZ, 'near'),
    normalizePlane(combine(rowW, rowZ, -1), 'far'),
  ] as const;

  return Object.freeze({ planes: Object.freeze(planes) });
}

function readVector3(vector: ArrayLike<number>, label: string): readonly [number, number, number] {
  if (vector.length !== 3) {
    throw new RangeError(`${label} must contain exactly 3 values`);
  }
  const values: [number, number, number] = [vector[0]!, vector[1]!, vector[2]!];
  for (let i = 0; i < 3; i += 1) {
    if (!Number.isFinite(values[i])) {
      throw new TypeError(`${label} value ${i} must be finite`);
    }
  }
  return values;
}

function distanceTolerance(
  plane: FrustumPlane,
  point: readonly [number, number, number],
  extent: number,
): number {
  const [nx, ny, nz] = plane.normal;
  const scale =
    Math.abs(nx * point[0]) +
    Math.abs(ny * point[1]) +
    Math.abs(nz * point[2]) +
    Math.abs(plane.distance) +
    Math.abs(extent);
  return RELATIVE_EPSILON * Math.max(1, scale);
}

function signedDistance(plane: FrustumPlane, point: readonly [number, number, number]): number {
  return plane.normal[0] * point[0] +
    plane.normal[1] * point[1] +
    plane.normal[2] * point[2] +
    plane.distance;
}

/** Classifies a world-space sphere. Tangency is reported as intersect. */
export function classifySphere(
  frustum: Frustum,
  center: ArrayLike<number>,
  radius: number,
): FrustumRelation {
  const point = readVector3(center, 'sphere center');
  if (!Number.isFinite(radius) || radius < 0) {
    throw new RangeError('sphere radius must be finite and nonnegative');
  }

  let intersects = false;
  for (const plane of frustum.planes) {
    const distance = signedDistance(plane, point);
    const tolerance = distanceTolerance(plane, point, radius);
    if (distance < -radius - tolerance) return 'outside';
    if (distance <= radius + tolerance) intersects = true;
  }
  return intersects ? 'intersect' : 'inside';
}

/**
 * Classifies a world-space axis-aligned bounding box. The min/max values must
 * already be in world coordinates; local-space bounds need transforming first.
 * A box touching a frustum plane is conservatively classified as intersecting.
 */
export function classifyWorldAabb(
  frustum: Frustum,
  worldMin: ArrayLike<number>,
  worldMax: ArrayLike<number>,
): FrustumRelation {
  const min = readVector3(worldMin, 'world AABB minimum');
  const max = readVector3(worldMax, 'world AABB maximum');
  for (let axis = 0; axis < 3; axis += 1) {
    if (min[axis]! > max[axis]!) {
      throw new RangeError('world AABB minimum must not exceed maximum');
    }
  }

  let intersects = false;
  for (const plane of frustum.planes) {
    const positive: [number, number, number] = [
      plane.normal[0] >= 0 ? max[0] : min[0],
      plane.normal[1] >= 0 ? max[1] : min[1],
      plane.normal[2] >= 0 ? max[2] : min[2],
    ];
    const negative: [number, number, number] = [
      plane.normal[0] >= 0 ? min[0] : max[0],
      plane.normal[1] >= 0 ? min[1] : max[1],
      plane.normal[2] >= 0 ? min[2] : max[2],
    ];
    const tolerance = distanceTolerance(
      plane,
      positive,
      Math.max(
        max[0] - min[0],
        max[1] - min[1],
        max[2] - min[2],
      ),
    );

    if (signedDistance(plane, positive) < -tolerance) return 'outside';
    if (signedDistance(plane, negative) <= tolerance) intersects = true;
  }
  return intersects ? 'intersect' : 'inside';
}
