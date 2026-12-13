export class CursorRayError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CursorRayError';
  }
}

export interface CursorRayViewport {
  /** CSS-pixel x offset of the viewport in the cursor's coordinate space. */
  readonly x: number;
  /** CSS-pixel y offset of the viewport in the cursor's coordinate space. */
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface CursorRayInput {
  /** Cursor position in CSS pixels, with y increasing down from the top. */
  readonly cursor: ArrayLike<number>;
  readonly viewport: CursorRayViewport;
  /** Column-major inverse of projection * view using WebGPU NDC depth [0, 1]. */
  readonly inverseViewProjection: ArrayLike<number>;
}

export interface WorldRay {
  /** Unprojected near-plane point in world space. */
  readonly origin: readonly [number, number, number];
  /** Unit world-space direction from the unprojected near point toward far. */
  readonly direction: readonly [number, number, number];
}

/**
 * Build a normalized world-space ray from a CSS cursor coordinate.
 *
 * Cursor coordinates and viewport rectangle must use the same CSS-pixel space.
 * The viewport includes its left/top edges and excludes right/bottom. NDC x/y
 * are mapped from [-1, 1], with y inverted for top-origin screen coordinates;
 * WebGPU depth is unprojected from 0 (near) to 1 (far). The returned origin is
 * always the near-plane point, including perspective projections, so ray-pick
 * distances are measured from that point rather than from the camera eye.
 */
export function createCursorWorldRay(input: CursorRayInput): WorldRay {
  if (input === null || typeof input !== 'object') {
    throw new CursorRayError('input must be an object');
  }
  const { cursor, viewport, inverseViewProjection } = input;
  validateArray(cursor, 'cursor', 2);
  if (cursor.length !== 2) throw new CursorRayError('cursor must contain exactly two components');
  const cursorX = finite(cursor[0], 'cursor x');
  const cursorY = finite(cursor[1], 'cursor y');

  if (viewport === null || typeof viewport !== 'object') {
    throw new CursorRayError('viewport must be an object');
  }
  const x = finite(viewport.x, 'viewport x');
  const y = finite(viewport.y, 'viewport y');
  const width = finite(viewport.width, 'viewport width');
  const height = finite(viewport.height, 'viewport height');
  if (!(width > 0) || !(height > 0)) throw new CursorRayError('viewport width and height must be positive');
  const right = x + width;
  const bottom = y + height;
  if (!Number.isFinite(right) || !Number.isFinite(bottom)) {
    throw new CursorRayError('viewport bounds must be finite');
  }
  if (cursorX < x || cursorY < y || cursorX >= right || cursorY >= bottom) {
    throw new CursorRayError('cursor must lie inside the viewport');
  }

  validateArray(inverseViewProjection, 'inverseViewProjection', 16);
  if (inverseViewProjection.length !== 16) {
    throw new CursorRayError('inverseViewProjection must contain exactly 16 elements');
  }
  for (let i = 0; i < 16; i += 1) finite(inverseViewProjection[i], `inverseViewProjection component ${i}`);

  const ndcX = 2 * (cursorX - x) / width - 1;
  const ndcY = 1 - 2 * (cursorY - y) / height;
  const origin = unproject(inverseViewProjection, ndcX, ndcY, 0, 'near');
  const far = unproject(inverseViewProjection, ndcX, ndcY, 1, 'far');
  const dx = far[0] - origin[0];
  const dy = far[1] - origin[1];
  const dz = far[2] - origin[2];
  const length = Math.hypot(dx, dy, dz);
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new CursorRayError('unprojected near and far points produce a degenerate ray');
  }

  return {
    origin,
    direction: [dx / length, dy / length, dz / length],
  };
}

function unproject(
  matrix: ArrayLike<number>,
  x: number,
  y: number,
  z: number,
  label: string,
): readonly [number, number, number] {
  const hx = matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!;
  const hy = matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!;
  const hz = matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!;
  const hw = matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]!;
  const scale = Math.max(Math.abs(hx), Math.abs(hy), Math.abs(hz), Math.abs(hw));
  if (!Number.isFinite(hw) || scale === 0 || Math.abs(hw) <= 32 * Number.EPSILON * scale) {
    throw new CursorRayError(`unprojected ${label} point has zero or unstable homogeneous w`);
  }
  const point: [number, number, number] = [hx / hw, hy / hw, hz / hw];
  if (point.some((value) => !Number.isFinite(value))) {
    throw new CursorRayError(`unprojected ${label} point is non-finite`);
  }
  return point;
}

function validateArray(values: ArrayLike<number>, label: string, minimumLength: number): void {
  if (values === null || typeof values !== 'object' ||
      !Number.isSafeInteger(values.length) || values.length < minimumLength) {
    throw new CursorRayError(`${label} must be an array-like value with at least ${minimumLength} elements`);
  }
}

function finite(value: number | undefined, label: string): number {
  if (value === undefined || !Number.isFinite(value)) {
    throw new CursorRayError(`${label} must be finite`);
  }
  return value;
}

/**
 * Invert a column-major view-projection matrix for WebGPU NDC depth [0, 1].
 * Partial-pivot Gauss-Jordan elimination avoids a projection-specific shortcut
 * and rejects singular or non-finite inputs instead of producing a bad ray.
 */
export function invertWebGpuViewProjection(matrix: ArrayLike<number>): Float32Array {
  validateArray(matrix, 'viewProjection', 16);
  if (matrix.length !== 16) throw new CursorRayError('viewProjection must contain exactly 16 elements');
  const augmented = Array.from({ length: 4 }, (_, row) => {
    const values = new Float64Array(8);
    for (let column = 0; column < 4; column += 1) {
      values[column] = finite(matrix[column * 4 + row], `viewProjection component ${column * 4 + row}`);
    }
    values[4 + row] = 1;
    return values;
  });
  let matrixScale = 0;
  for (let index = 0; index < 16; index += 1) {
    matrixScale = Math.max(matrixScale, Math.abs(finite(matrix[index], `viewProjection component ${index}`)));
  }
  if (matrixScale === 0) throw new CursorRayError('viewProjection matrix is singular');

  for (let column = 0; column < 4; column += 1) {
    let pivotRow = column;
    let pivotMagnitude = Math.abs(augmented[column]![column]!);
    for (let row = column + 1; row < 4; row += 1) {
      const candidate = Math.abs(augmented[row]![column]!);
      if (candidate > pivotMagnitude) {
        pivotMagnitude = candidate;
        pivotRow = row;
      }
    }
    if (!Number.isFinite(pivotMagnitude) || pivotMagnitude <= 32 * Number.EPSILON * matrixScale) {
      throw new CursorRayError('viewProjection matrix is singular or numerically unstable');
    }
    if (pivotRow !== column) {
      const temporary = augmented[column]!;
      augmented[column] = augmented[pivotRow]!;
      augmented[pivotRow] = temporary;
    }
    const pivot = augmented[column]![column]!;
    for (let entry = 0; entry < 8; entry += 1) {
      augmented[column]![entry] = augmented[column]![entry]! / pivot;
    }
    for (let row = 0; row < 4; row += 1) {
      if (row === column) continue;
      const factor = augmented[row]![column]!;
      for (let entry = 0; entry < 8; entry += 1) {
        augmented[row]![entry] = augmented[row]![entry]! - factor * augmented[column]![entry]!;
      }
    }
  }

  const inverse = new Float32Array(16);
  for (let row = 0; row < 4; row += 1) {
    for (let column = 0; column < 4; column += 1) {
      const value = augmented[row]![4 + column]!;
      if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new CursorRayError(`inverse viewProjection component ${column * 4 + row} is not a finite Float32`);
      }
      inverse[column * 4 + row] = value;
    }
  }
  return inverse;
}
