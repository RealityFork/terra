export class RayPickingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RayPickingError';
  }
}

export interface RayPickIndexedMeshInput {
  /** Object-space packed xyz coordinates. */
  readonly positions: ArrayLike<number>;
  /** Primitive-local triangle indices, in groups of three. */
  readonly indices: ArrayLike<number>;
  /** Column-major affine object-to-world matrix. */
  readonly worldMatrix: ArrayLike<number>;
  /** World-space ray origin. */
  readonly origin: ArrayLike<number>;
  /** World-space ray direction; normalized by this function. */
  readonly direction: ArrayLike<number>;
  /** Cull world-space back-facing triangles. Defaults to false (two-sided). */
  readonly backfaceCulling?: boolean;
  /** Rasterizer front-face convention. Use "cw" for reflected viewer instances. Defaults to "ccw". */
  readonly frontFace?: 'ccw' | 'cw';
}

export interface RayPickHit {
  /** Distance from origin in world units along the normalized ray direction. */
  readonly distance: number;
  /** World-space point on the hit triangle. */
  readonly point: readonly [number, number, number];
  /** Weights for the triangle's first, second, and third indexed vertices. */
  readonly barycentric: readonly [number, number, number];
  /** Zero-based triangle ordinal in the supplied index array. */
  readonly triangleIndex: number;
}

/**
 * Return the nearest ray/triangle hit in one indexed mesh, or undefined.
 *
 * Vertices are transformed to world space before intersection. The direction
 * is normalized, so hit distances are comparable across objects queried with
 * the same world-space ray, including under nonuniform or negative object
 * scales. Matrices are column-major affine 4x4 transforms. Triangles are
 * two-sided unless backfaceCulling is enabled; culling follows transformed
 * world-space winding. Degenerate and near-parallel triangles do not hit.
 *
 * This CPU reference checks every triangle (O(triangle count)). It does not
 * account for alpha transparency, scene animation/deformation, or acceleration
 * structures such as a BVH.
 */
export function rayPickIndexedMesh(input: RayPickIndexedMeshInput): RayPickHit | undefined {
  if (input === null || typeof input !== 'object') {
    throw new RayPickingError('input must be an object');
  }
  validateVector(input.origin, 'origin');
  validateVector(input.direction, 'direction');
  const directionLength = Math.hypot(input.direction[0]!, input.direction[1]!, input.direction[2]!);
  if (!(directionLength > 0) || !Number.isFinite(directionLength)) {
    throw new RayPickingError('direction must have non-zero finite length');
  }
  const origin: [number, number, number] = [input.origin[0]!, input.origin[1]!, input.origin[2]!];
  const direction: [number, number, number] = [
    input.direction[0]! / directionLength,
    input.direction[1]! / directionLength,
    input.direction[2]! / directionLength,
  ];
  if (input.backfaceCulling !== undefined && typeof input.backfaceCulling !== 'boolean') {
    throw new RayPickingError('backfaceCulling must be a boolean');
  }
  const frontFace = input.frontFace ?? 'ccw';
  if (frontFace !== 'ccw' && frontFace !== 'cw') {
    throw new RayPickingError('frontFace must be "ccw" or "cw"');
  }
  validateArrayLength(input.positions, 'positions', 0);
  if (input.positions.length % 3 !== 0) {
    throw new RayPickingError('positions length must be divisible by three');
  }
  validateArrayLength(input.indices, 'indices', 0);
  if (input.indices.length % 3 !== 0) {
    throw new RayPickingError('indices length must be divisible by three');
  }
  validateArrayLength(input.worldMatrix, 'worldMatrix', 16);
  if (input.worldMatrix.length !== 16) {
    throw new RayPickingError('worldMatrix must contain exactly 16 elements');
  }
  validateAffineMatrix(input.worldMatrix);

  const vertexCount = input.positions.length / 3;
  const worldPositions = new Float64Array(input.positions.length);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const offset = vertex * 3;
    const x = finiteSource(input.positions[offset], `positions vertex ${vertex} x`);
    const y = finiteSource(input.positions[offset + 1], `positions vertex ${vertex} y`);
    const z = finiteSource(input.positions[offset + 2], `positions vertex ${vertex} z`);
    const m = input.worldMatrix;
    const wx = m[0]! * x + m[4]! * y + m[8]! * z + m[12]!;
    const wy = m[1]! * x + m[5]! * y + m[9]! * z + m[13]!;
    const wz = m[2]! * x + m[6]! * y + m[10]! * z + m[14]!;
    worldPositions[offset] = finiteWorld(wx, `transformed vertex ${vertex} x`);
    worldPositions[offset + 1] = finiteWorld(wy, `transformed vertex ${vertex} y`);
    worldPositions[offset + 2] = finiteWorld(wz, `transformed vertex ${vertex} z`);
  }

  let nearest: RayPickHit | undefined;
  for (let triangle = 0; triangle < input.indices.length / 3; triangle += 1) {
    const indexOffset = triangle * 3;
    const i0 = validateIndex(input.indices[indexOffset], vertexCount, triangle);
    const i1 = validateIndex(input.indices[indexOffset + 1], vertexCount, triangle);
    const i2 = validateIndex(input.indices[indexOffset + 2], vertexCount, triangle);
    const aOffset = i0 * 3, bOffset = i1 * 3, cOffset = i2 * 3;
    const ax = worldPositions[aOffset]!, ay = worldPositions[aOffset + 1]!, az = worldPositions[aOffset + 2]!;
    const e1x = worldPositions[bOffset]! - ax;
    const e1y = worldPositions[bOffset + 1]! - ay;
    const e1z = worldPositions[bOffset + 2]! - az;
    const e2x = worldPositions[cOffset]! - ax;
    const e2y = worldPositions[cOffset + 1]! - ay;
    const e2z = worldPositions[cOffset + 2]! - az;

    const px = direction[1] * e2z - direction[2] * e2y;
    const py = direction[2] * e2x - direction[0] * e2z;
    const pz = direction[0] * e2y - direction[1] * e2x;
    const determinant = e1x * px + e1y * py + e1z * pz;
    const edgeScale = Math.hypot(e1x, e1y, e1z) * Math.hypot(e2x, e2y, e2z);
    if (!(edgeScale > 0) || !Number.isFinite(edgeScale)) continue;
    const determinantTolerance = 32 * Number.EPSILON * edgeScale;
    if (input.backfaceCulling) {
      const isFrontFacing = frontFace === 'ccw'
        ? determinant > determinantTolerance
        : determinant < -determinantTolerance;
      if (!isFrontFacing) continue;
    } else if (Math.abs(determinant) <= determinantTolerance) {
      continue;
    }

    const inverseDeterminant = 1 / determinant;
    const tx = origin[0] - ax, ty = origin[1] - ay, tz = origin[2] - az;
    const u = (tx * px + ty * py + tz * pz) * inverseDeterminant;
    const qx = ty * e1z - tz * e1y;
    const qy = tz * e1x - tx * e1z;
    const qz = tx * e1y - ty * e1x;
    const v = (direction[0] * qx + direction[1] * qy + direction[2] * qz) * inverseDeterminant;
    const barycentricTolerance = 1e-12;
    if (u < -barycentricTolerance || v < -barycentricTolerance || u + v > 1 + barycentricTolerance) continue;
    const distance = (e2x * qx + e2y * qy + e2z * qz) * inverseDeterminant;
    if (!Number.isFinite(distance) || distance < 0 || (nearest !== undefined && distance >= nearest.distance)) continue;

    const barycentric = normalizeBarycentric(1 - u - v, u, v);
    nearest = {
      distance,
      point: [
        finiteWorld(origin[0] + direction[0] * distance, 'hit point x'),
        finiteWorld(origin[1] + direction[1] * distance, 'hit point y'),
        finiteWorld(origin[2] + direction[2] * distance, 'hit point z'),
      ],
      barycentric,
      triangleIndex: triangle,
    };
  }
  return nearest;
}

function validateVector(values: ArrayLike<number>, label: string): void {
  validateArrayLength(values, label, 3);
  if (values.length !== 3) {
    throw new RayPickingError(`${label} must contain exactly three components`);
  }
  for (let i = 0; i < 3; i += 1) finiteSource(values[i], `${label} component ${i}`);
}

function validateArrayLength(values: ArrayLike<number>, label: string, minimum: number): void {
  if (values === null || typeof values !== 'object' || !Number.isSafeInteger(values.length) || values.length < minimum) {
    throw new RayPickingError(`${label} must be an array-like value with at least ${minimum} elements`);
  }
}

function validateAffineMatrix(matrix: ArrayLike<number>): void {
  for (let i = 0; i < 16; i += 1) finiteSource(matrix[i], `worldMatrix component ${i}`);
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new RayPickingError('worldMatrix must be affine (last row [0, 0, 0, 1])');
  }
}

function validateIndex(value: number | undefined, vertexCount: number, triangle: number): number {
  if (!Number.isSafeInteger(value) || value! < 0 || value! >= vertexCount) {
    throw new RayPickingError(`triangle ${triangle} contains an index outside the vertex array`);
  }
  return value!;
}

function finiteSource(value: number | undefined, label: string): number {
  if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
    throw new RayPickingError(`${label} must be a finite Float32 value`);
  }
  return value;
}

function finiteWorld(value: number, label: string): number {
  if (!Number.isFinite(value)) {
    throw new RayPickingError(`${label} is non-finite after world transformation`);
  }
  return value;
}

function normalizeBarycentric(a: number, b: number, c: number): readonly [number, number, number] {
  const clamped: [number, number, number] = [
    Math.max(0, Math.min(1, a)),
    Math.max(0, Math.min(1, b)),
    Math.max(0, Math.min(1, c)),
  ];
  const sum = clamped[0] + clamped[1] + clamped[2];
  return [clamped[0] / sum, clamped[1] / sum, clamped[2] / sum];
}
