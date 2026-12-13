import { intersectIndexedMeshBvh, MeshBvhError, type IndexedMeshBvh, type MeshBvhHit } from './mesh-bvh.ts';

export class MeshBvhInstanceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'MeshBvhInstanceError';
  }
}

export interface MeshBvhInstanceRayOptions {
  /** Cull world-space back-facing triangles. Defaults to false (two-sided). */
  readonly backfaceCulling?: boolean;
  /** World-space rasterizer front-face winding when culling; defaults to "ccw". */
  readonly frontFace?: 'ccw' | 'cw';
  /** Return false to reject this world-space candidate and continue BVH traversal. */
  readonly acceptHit?: (hit: MeshBvhInstanceHit) => boolean;
}

export interface MeshBvhInstanceHit {
  /** Distance from the world ray origin in world units. */
  readonly distance: number;
  /** World-space point on the transformed triangle. */
  readonly point: readonly [number, number, number];
  /** Weights for the triangle's first, second, and third indexed vertices. */
  readonly barycentric: readonly [number, number, number];
  /** Zero-based triangle ordinal in the BVH's source index stream. */
  readonly triangleIndex: number;
}

/**
 * Query a local-space static-mesh BVH through one affine object transform.
 *
 * The world ray direction is normalized, transformed into local space, and
 * renormalized for the BVH query. The returned local distance is converted
 * back to world units using the length of the inverse-transformed direction.
 * Thus distances from multiple instances are directly comparable even under
 * nonuniform or negative scale. The reported point is transformed back to
 * world space. Surfaces are two-sided unless backfaceCulling is enabled.
 * frontFace is interpreted in world space, matching the rasterizer; reflected
 * transforms invert the local winding used by the BVH query.
 *
 * Singular and numerically near-singular transforms are rejected; the
 * normalized 3x3 determinant is considered near-singular at or below
 * 64 * Number.EPSILON in absolute value. This prototype does not perform
 * one-sided/transparent picking, skinning, morphing, animation evaluation, or
 * BVH rebuilding after geometry changes.
 */
export function rayPickBvhInstance(
  bvh: IndexedMeshBvh,
  worldMatrix: ArrayLike<number>,
  worldOrigin: ArrayLike<number>,
  worldDirection: ArrayLike<number>,
  options: MeshBvhInstanceRayOptions = {},
): MeshBvhInstanceHit | undefined {
  if (options === null || typeof options !== 'object') {
    throw new MeshBvhInstanceError('options must be an object');
  }
  if (options.backfaceCulling !== undefined && typeof options.backfaceCulling !== 'boolean') {
    throw new MeshBvhInstanceError('backfaceCulling must be a boolean');
  }
  if (options.acceptHit !== undefined && typeof options.acceptHit !== 'function') {
    throw new MeshBvhInstanceError('acceptHit must be a function');
  }
  const frontFace = options.frontFace ?? 'ccw';
  if (frontFace !== 'ccw' && frontFace !== 'cw') {
    throw new MeshBvhInstanceError('frontFace must be "ccw" or "cw"');
  }
  validateMatrix(worldMatrix);
  validateVector(worldOrigin, 'worldOrigin');
  validateVector(worldDirection, 'worldDirection');

  const directionLength = Math.hypot(worldDirection[0]!, worldDirection[1]!, worldDirection[2]!);
  if (!(directionLength > 0) || !Number.isFinite(directionLength)) {
    throw new MeshBvhInstanceError('worldDirection must have non-zero finite length');
  }
  const direction: [number, number, number] = [
    worldDirection[0]! / directionLength,
    worldDirection[1]! / directionLength,
    worldDirection[2]! / directionLength,
  ];

  const inverseLinear = invertAffineLinearPart(worldMatrix);
  const inverse = inverseLinear.matrix;
  const localFrontFace = inverseLinear.determinantSign < 0
    ? (frontFace === 'ccw' ? 'cw' : 'ccw')
    : frontFace;
  const translatedOrigin: [number, number, number] = [
    worldOrigin[0]! - worldMatrix[12]!,
    worldOrigin[1]! - worldMatrix[13]!,
    worldOrigin[2]! - worldMatrix[14]!,
  ];
  const localOrigin = transformDirection(inverse, translatedOrigin);
  const localDirectionUnnormalized = transformDirection(inverse, direction);
  const localDirectionLength = Math.hypot(
    localDirectionUnnormalized[0],
    localDirectionUnnormalized[1],
    localDirectionUnnormalized[2],
  );
  if (!(localDirectionLength > 0) || !Number.isFinite(localDirectionLength)) {
    throw new MeshBvhInstanceError('worldMatrix produces a degenerate local ray');
  }
  const localDirection: [number, number, number] = [
    localDirectionUnnormalized[0] / localDirectionLength,
    localDirectionUnnormalized[1] / localDirectionLength,
    localDirectionUnnormalized[2] / localDirectionLength,
  ];

  let localHit: MeshBvhHit | undefined;
  try {
    localHit = intersectIndexedMeshBvh(bvh, localOrigin, localDirection, {
      backfaceCulling: options.backfaceCulling,
      frontFace: localFrontFace,
      acceptHit: options.acceptHit === undefined
        ? undefined
        : (candidate) => options.acceptHit!(toWorldHit(worldMatrix, candidate, localDirectionLength)),
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (error instanceof MeshBvhError) throw new MeshBvhInstanceError(message);
    throw error;
  }
  if (localHit === undefined) return undefined;

  return toWorldHit(worldMatrix, localHit, localDirectionLength);
}

function toWorldHit(
  worldMatrix: ArrayLike<number>,
  localHit: MeshBvhHit,
  localDirectionLength: number,
): MeshBvhInstanceHit {
  const localPoint = localHit.point;
  const worldPoint: [number, number, number] = [
    transformPointComponent(worldMatrix, 0, localPoint),
    transformPointComponent(worldMatrix, 1, localPoint),
    transformPointComponent(worldMatrix, 2, localPoint),
  ];
  const distance = localHit.distance / localDirectionLength;
  if (!Number.isFinite(distance) || distance < 0) {
    throw new MeshBvhInstanceError('world hit distance is non-finite or behind the ray');
  }
  return { distance, point: worldPoint, barycentric: localHit.barycentric, triangleIndex: localHit.triangleIndex };
}

type Matrix3Rows = readonly [
  number, number, number,
  number, number, number,
  number, number, number,
];

interface InverseLinearTransform {
  readonly matrix: Matrix3Rows;
  readonly determinantSign: -1 | 1;
}

function invertAffineLinearPart(matrix: ArrayLike<number>): InverseLinearTransform {
  const a00 = matrix[0]!, a01 = matrix[4]!, a02 = matrix[8]!;
  const a10 = matrix[1]!, a11 = matrix[5]!, a12 = matrix[9]!;
  const a20 = matrix[2]!, a21 = matrix[6]!, a22 = matrix[10]!;
  const scale = Math.max(
    Math.abs(a00), Math.abs(a01), Math.abs(a02),
    Math.abs(a10), Math.abs(a11), Math.abs(a12),
    Math.abs(a20), Math.abs(a21), Math.abs(a22),
  );
  if (!(scale > 0) || !Number.isFinite(scale)) {
    throw new MeshBvhInstanceError('worldMatrix linear transform is singular');
  }

  const b00 = a00 / scale, b01 = a01 / scale, b02 = a02 / scale;
  const b10 = a10 / scale, b11 = a11 / scale, b12 = a12 / scale;
  const b20 = a20 / scale, b21 = a21 / scale, b22 = a22 / scale;
  const c00 = b11 * b22 - b12 * b21;
  const c01 = b12 * b20 - b10 * b22;
  const c02 = b10 * b21 - b11 * b20;
  const c10 = b02 * b21 - b01 * b22;
  const c11 = b00 * b22 - b02 * b20;
  const c12 = b01 * b20 - b00 * b21;
  const c20 = b01 * b12 - b02 * b11;
  const c21 = b02 * b10 - b00 * b12;
  const c22 = b00 * b11 - b01 * b10;
  const determinant = b00 * c00 + b01 * c01 + b02 * c02;
  if (!Number.isFinite(determinant) || Math.abs(determinant) <= 64 * Number.EPSILON) {
    throw new MeshBvhInstanceError('worldMatrix linear transform is singular or numerically near-singular');
  }

  const factor = 1 / (determinant * scale);
  const inverse: Matrix3Rows = [
    c00 * factor, c10 * factor, c20 * factor,
    c01 * factor, c11 * factor, c21 * factor,
    c02 * factor, c12 * factor, c22 * factor,
  ];
  if (inverse.some((value) => !Number.isFinite(value))) {
    throw new MeshBvhInstanceError('inverse worldMatrix linear transform is non-finite');
  }
  return { matrix: inverse, determinantSign: determinant < 0 ? -1 : 1 };
}

function transformDirection(matrix: Matrix3Rows, vector: readonly [number, number, number]): [number, number, number] {
  const x = matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2];
  const y = matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2];
  const z = matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2];
  if (![x, y, z].every(Number.isFinite)) {
    throw new MeshBvhInstanceError('world ray is non-finite after inverse transformation');
  }
  return [x, y, z];
}

function transformPointComponent(
  matrix: ArrayLike<number>,
  row: number,
  point: readonly [number, number, number],
): number {
  const result = matrix[row]! * point[0]!
    + matrix[4 + row]! * point[1]!
    + matrix[8 + row]! * point[2]!
    + matrix[12 + row]!;
  if (!Number.isFinite(result)) {
    throw new MeshBvhInstanceError('world hit point is non-finite after transformation');
  }
  return result;
}

function validateMatrix(matrix: ArrayLike<number>): void {
  validateArray(matrix, 'worldMatrix');
  if (matrix.length !== 16) {
    throw new MeshBvhInstanceError('worldMatrix must contain exactly 16 elements');
  }
  for (let i = 0; i < 16; i += 1) {
    if (!Number.isFinite(matrix[i]) || !Number.isFinite(Math.fround(matrix[i]!))) {
      throw new MeshBvhInstanceError(`worldMatrix component ${i} must be a finite Float32 value`);
    }
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new MeshBvhInstanceError('worldMatrix must be affine');
  }
}

function validateVector(vector: ArrayLike<number>, label: string): void {
  validateArray(vector, label);
  if (vector.length !== 3) throw new MeshBvhInstanceError(`${label} must contain exactly three components`);
  for (let i = 0; i < 3; i += 1) {
    if (!Number.isFinite(vector[i])) throw new MeshBvhInstanceError(`${label} component ${i} must be finite`);
  }
}

function validateArray(value: ArrayLike<number>, label: string): void {
  if (value === null || typeof value !== 'object' ||
      !Number.isSafeInteger(value.length) || value.length < 0) {
    throw new MeshBvhInstanceError(`${label} must be an array-like value`);
  }
}
