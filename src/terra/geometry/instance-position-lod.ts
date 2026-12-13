import {
  selectPreparedPositionLod,
  type PreparedPositionLodSet,
  type SelectedPositionLod,
} from './mesh-lod-preparation.ts';
import type { LodBoundingSphere, MeshLodSelectionOptions, PerspectiveLodCamera } from './lod.ts';
import { tryBoundNearOrthonormalStretch3x3 } from './orthonormal-stretch-bound.ts';

export interface LocalBoundingSphere {
  readonly center: readonly [number, number, number];
  readonly radius: number;
}

export interface CameraSpaceSphereTransform {
  readonly sphere: LodBoundingSphere;
  /** Upper bound for the largest singular value of the affine 3×3 linear part. */
  readonly conservativeMaxStretch: number;
}

export class InstanceLodSelectionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InstanceLodSelectionError';
  }
}

function validateSphere(sphere: LocalBoundingSphere): void {
  if (sphere === null || typeof sphere !== 'object' || !Array.isArray(sphere.center) ||
      sphere.center.length !== 3 || !sphere.center.every(Number.isFinite) ||
      !Number.isFinite(sphere.radius) || sphere.radius < 0) {
    throw new InstanceLodSelectionError('local bounding sphere must have a finite XYZ center and nonnegative finite radius');
  }
}

function snapshotAffineMatrix(value: ArrayLike<number>): number[] {
  if (value === null || value === undefined || value.length !== 16) {
    throw new InstanceLodSelectionError('modelViewMatrix must contain 16 column-major values');
  }
  const matrix = new Array<number>(16);
  for (let index = 0; index < 16; index += 1) {
    const component = value[index]!;
    if (!Number.isFinite(component)) {
      throw new InstanceLodSelectionError('modelViewMatrix must contain only finite values');
    }
    matrix[index] = component;
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new InstanceLodSelectionError('modelViewMatrix must be affine');
  }
  return matrix;
}

function affineStretchBound(matrix: readonly number[]): number {
  // Normalize first so the induced norm product cannot underflow or overflow
  // before taking its square root, even for finite snapshot entries.
  let magnitude = 0;
  for (const index of [0, 1, 2, 4, 5, 6, 8, 9, 10]) {
    magnitude = Math.max(magnitude, Math.abs(matrix[index]!));
  }
  if (magnitude === 0) return 0;

  const columnNorm = Math.max(
    Math.abs(matrix[0]! / magnitude) + Math.abs(matrix[1]! / magnitude) + Math.abs(matrix[2]! / magnitude),
    Math.abs(matrix[4]! / magnitude) + Math.abs(matrix[5]! / magnitude) + Math.abs(matrix[6]! / magnitude),
    Math.abs(matrix[8]! / magnitude) + Math.abs(matrix[9]! / magnitude) + Math.abs(matrix[10]! / magnitude),
  );
  const rowNorm = Math.max(
    Math.abs(matrix[0]! / magnitude) + Math.abs(matrix[4]! / magnitude) + Math.abs(matrix[8]! / magnitude),
    Math.abs(matrix[1]! / magnitude) + Math.abs(matrix[5]! / magnitude) + Math.abs(matrix[9]! / magnitude),
    Math.abs(matrix[2]! / magnitude) + Math.abs(matrix[6]! / magnitude) + Math.abs(matrix[10]! / magnitude),
  );
  const inducedNormBound = magnitude * Math.sqrt(columnNorm * rowNorm) * (1 + Number.EPSILON * 32);
  if (!Number.isFinite(inducedNormBound)) {
    throw new InstanceLodSelectionError('modelViewMatrix stretch is outside the numeric range');
  }
  const gramBound = tryBoundNearOrthonormalStretch3x3([
    matrix[0]!, matrix[1]!, matrix[2]!,
    matrix[4]!, matrix[5]!, matrix[6]!,
    matrix[8]!, matrix[9]!, matrix[10]!,
  ]);
  // Both are conservative upper bounds on the same snapshot, so their minimum
  // remains conservative while choosing whichever is tighter for this matrix.
  return gramBound === null ? inducedNormBound : Math.min(inducedNormBound, gramBound);
}

/**
 * Transform a local sphere into camera coordinates. modelViewMatrix must be
 * column-major object/local-to-camera affine (camera forward is -Z); projective
 * transforms are rejected. The smaller of the proven induced-norm bound and,
 * when available, the outward-bounded Gram residual is used for stretch. The
 * matrix is snapshotted once; center arithmetic roundoff is included too.
 */
export function transformLocalSphereToCamera(
  localSphere: LocalBoundingSphere,
  modelViewMatrix: ArrayLike<number>,
): CameraSpaceSphereTransform {
  validateSphere(localSphere);
  const matrix = snapshotAffineMatrix(modelViewMatrix);
  const stretch = affineStretchBound(matrix);
  const [x, y, z] = localSphere.center;
  const x0 = matrix[0]! * x, x1 = matrix[4]! * y;
  const x2 = matrix[8]! * z, x3 = matrix[12]!;
  const y0 = matrix[1]! * x, y1 = matrix[5]! * y;
  const y2 = matrix[9]! * z, y3 = matrix[13]!;
  const z0 = matrix[2]! * x, z1 = matrix[6]! * y;
  const z2 = matrix[10]! * z, z3 = matrix[14]!;
  const cameraX = x0 + x1 + x2 + x3;
  const cameraY = y0 + y1 + y2 + y3;
  const cameraZ = z0 + z1 + z2 + z3;
  const centerMagnitude = Math.max(
    Math.abs(x0) + Math.abs(x1) + Math.abs(x2) + Math.abs(x3),
    Math.abs(y0) + Math.abs(y1) + Math.abs(y2) + Math.abs(y3),
    Math.abs(z0) + Math.abs(z1) + Math.abs(z2) + Math.abs(z3),
  );
  const centerRoundingRadius =
    Math.sqrt(3) * centerMagnitude * Number.EPSILON * 32 + Number.MIN_VALUE * 16;
  const radius =
    localSphere.radius * stretch * (1 + Number.EPSILON * 32) +
    centerRoundingRadius;
  if (![cameraX, cameraY, cameraZ, centerMagnitude, radius].every(Number.isFinite)) {
    throw new InstanceLodSelectionError('transformed sphere is outside the numeric range');
  }
  return {
    sphere: {
      centerX: cameraX,
      centerY: cameraY,
      centerDepth: cameraZ === 0 ? 0 : -cameraZ,
      radius,
    },
    conservativeMaxStretch: stretch,
  };
}

export interface PerInstancePositionLodResult extends SelectedPositionLod {
  readonly resetPreviousLevel: boolean;
}

/**
 * Stateful selector intended to be owned by one primitive instance. A changed
 * prepared-set identity resets hysteresis history before selecting the level.
 */
export class PerInstancePositionLodSelector {
  private previousPrepared: PreparedPositionLodSet | undefined;
  private previousLevelIndex: number | undefined;

  select(
    prepared: PreparedPositionLodSet,
    localSphere: LocalBoundingSphere,
    modelViewMatrix: ArrayLike<number>,
    camera: Omit<PerspectiveLodCamera, 'conservativeMaxStretch'>,
    options: Omit<MeshLodSelectionOptions, 'previousLevelIndex'>,
  ): PerInstancePositionLodResult {
    const resetPreviousLevel = this.previousPrepared !== undefined && this.previousPrepared !== prepared;
    const transformed = transformLocalSphereToCamera(localSphere, modelViewMatrix);
    const selectionOptions: MeshLodSelectionOptions = {
      ...options,
      ...(resetPreviousLevel || this.previousPrepared === undefined || this.previousPrepared !== prepared ||
          this.previousLevelIndex === undefined
        ? {}
        : { previousLevelIndex: this.previousLevelIndex }),
    };
    const result = selectPreparedPositionLod(
      prepared,
      transformed.sphere,
      { ...camera, conservativeMaxStretch: transformed.conservativeMaxStretch },
      selectionOptions,
    );
    this.previousPrepared = prepared;
    this.previousLevelIndex = result.selection.levelIndex;
    return Object.freeze({ ...result, resetPreviousLevel });
  }

  reset(): void {
    this.previousPrepared = undefined;
    this.previousLevelIndex = undefined;
  }
}
