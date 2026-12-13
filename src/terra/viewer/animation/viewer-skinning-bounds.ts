const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_JOINTS = 1024;
const FLOAT32_UNIT_ROUNDOFF = 2 ** -24;
const DOT_PRODUCT_ROUNDOFF = (32 * FLOAT32_UNIT_ROUNDOFF) / (1 - 32 * FLOAT32_UNIT_ROUNDOFF);

export class ViewerSkinningBoundsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerSkinningBoundsError';
  }
}

export interface ViewerSkinningBoundsSource {
  readonly positions: Float32Array;
  readonly jointIndices0: Uint32Array;
  readonly weights0: Float32Array;
  readonly jointCount: number;
}

export interface ViewerSkinningBoundsOptions {
  /** Bounded source scan. Defaults to 1,000,000 vertices. */
  readonly maxVertices?: number;
  /** Bounded joint-bound storage. Defaults to 1024 joints. */
  readonly maxJoints?: number;
}

export interface ViewerSkinningAabb {
  /** Borrowed Float64 XYZ minimum; overwritten by the next update call. */
  readonly min: Float64Array;
  /** Borrowed Float64 XYZ maximum; overwritten by the next update call. */
  readonly max: Float64Array;
}

export interface ViewerSkinningBoundsUpdater {
  readonly vertexCount: number;
  readonly jointCount: number;
  /** Retained typed-array payload bytes for joint boxes, source magnitude, output, and scratch. */
  readonly persistentCpuBytes: number;
  /** Conservative world-space bounds for the last update; overwritten in place. */
  readonly bounds: ViewerSkinningAabb;
  /**
   * Update conservative world-space AABB from mesh-local joint matrices and the
   * current mesh world transform. No GPU readback and no per-update allocation.
   * Treat a thrown error as unbounded: the caller must fail open for culling or
   * reject the scene, never interpret it as an empty box.
   */
  update(jointMatrices: ArrayLike<number>, meshWorldMatrix: ArrayLike<number>): ViewerSkinningAabb;
}

interface JointBox {
  readonly min: Float64Array;
  readonly max: Float64Array;
}

function validatePositiveLimit(value: number | undefined, fallback: number, label: string): number {
  const limit = value ?? fallback;
  if (!Number.isSafeInteger(limit) || limit <= 0) {
    throw new ViewerSkinningBoundsError(`${label} must be a positive safe integer`);
  }
  return limit;
}

function validateAffineMatrices(matrices: ArrayLike<number>, expectedLength: number, label: string): void {
  if (matrices.length !== expectedLength) {
    throw new ViewerSkinningBoundsError(`${label} must contain exactly ${expectedLength} values`);
  }
  const matrixCount = expectedLength / 16;
  for (let matrix = 0; matrix < matrixCount; matrix += 1) {
    const offset = matrix * 16;
    for (let component = 0; component < 16; component += 1) {
      const value = matrices[offset + component];
      if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new ViewerSkinningBoundsError(`${label} matrix ${matrix} contains a non-finite Float32 value`);
      }
    }
    if (matrices[offset + 3] !== 0 || matrices[offset + 7] !== 0 ||
        matrices[offset + 11] !== 0 || matrices[offset + 15] !== 1) {
      throw new ViewerSkinningBoundsError(`${label} matrix ${matrix} must be affine`);
    }
  }
}

function includePoint(box: JointBox, x: number, y: number, z: number): void {
  if (x < box.min[0]!) box.min[0] = x;
  if (y < box.min[1]!) box.min[1] = y;
  if (z < box.min[2]!) box.min[2] = z;
  if (x > box.max[0]!) box.max[0] = x;
  if (y > box.max[1]!) box.max[1] = y;
  if (z > box.max[2]!) box.max[2] = z;
}

/**
 * Prepare bounded joint-local source AABBs for a mesh's four-influence skin.
 *
 * For every nonzero influence, the source position is inserted into that
 * joint's AABB. At update time each box is transformed by its mesh-local
 * palette matrix and then the mesh world matrix. A skinned vertex is a
 * non-negative normalized weighted sum of those transformed points, so it
 * lies inside their union AABB. The result includes an outward Float32
 * roundoff margin for the matrix blend and the two affine point transforms.
 *
 * This is conservative for glTF-style non-negative normalized WEIGHTS_0,
 * affine matrices and unmodified source skin streams. It may be loose when a
 * joint's AABB contains vertices that are never blended together. It does not
 * calculate normals, modify the pose, allocate GPU buffers, or read GPU output.
 */
export function createViewerSkinningBoundsUpdater(
  source: ViewerSkinningBoundsSource,
  options: ViewerSkinningBoundsOptions = {},
): ViewerSkinningBoundsUpdater {
  if (source === null || typeof source !== 'object') {
    throw new ViewerSkinningBoundsError('source must be an object');
  }
  const maxVertices = validatePositiveLimit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxJoints = validatePositiveLimit(options.maxJoints, DEFAULT_MAX_JOINTS, 'maxJoints');
  if (!Number.isSafeInteger(source.jointCount) || source.jointCount < 1 || source.jointCount > maxJoints) {
    throw new ViewerSkinningBoundsError(`jointCount must be in [1, ${maxJoints}]`);
  }
  if (!(source.positions instanceof Float32Array) || source.positions.length === 0 || source.positions.length % 3 !== 0) {
    throw new ViewerSkinningBoundsError('positions must be a non-empty Float32 XYZ stream');
  }
  const vertexCount = source.positions.length / 3;
  if (vertexCount > maxVertices) {
    throw new ViewerSkinningBoundsError(`vertexCount ${vertexCount} exceeds limit ${maxVertices}`);
  }
  if (!(source.jointIndices0 instanceof Uint32Array) || source.jointIndices0.length !== vertexCount * 4) {
    throw new ViewerSkinningBoundsError('jointIndices0 must contain four Uint32 indices per vertex');
  }
  if (!(source.weights0 instanceof Float32Array) || source.weights0.length !== vertexCount * 4) {
    throw new ViewerSkinningBoundsError('weights0 must contain four Float32 weights per vertex');
  }

  const jointBoxes: Array<JointBox | undefined> = new Array(source.jointCount);
  const sourceMaxAbs = new Float64Array(3);
  const weightSumTolerance = 2e-7;
  let usedJointCount = 0;
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const positionOffset = vertex * 3;
    const x = source.positions[positionOffset]!;
    const y = source.positions[positionOffset + 1]!;
    const z = source.positions[positionOffset + 2]!;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new ViewerSkinningBoundsError(`positions vertex ${vertex} contains a non-finite value`);
    }
    sourceMaxAbs[0] = Math.max(sourceMaxAbs[0]!, Math.abs(x));
    sourceMaxAbs[1] = Math.max(sourceMaxAbs[1]!, Math.abs(y));
    sourceMaxAbs[2] = Math.max(sourceMaxAbs[2]!, Math.abs(z));

    const attributeOffset = vertex * 4;
    let sum = 0;
    let nonzero = 0;
    for (let influence = 0; influence < 4; influence += 1) {
      const slot = attributeOffset + influence;
      const joint = source.jointIndices0[slot]!;
      const weight = source.weights0[slot]!;
      if (joint >= source.jointCount) {
        throw new ViewerSkinningBoundsError(`jointIndices0 vertex ${vertex} index ${joint} is outside [0, ${source.jointCount})`);
      }
      if (!Number.isFinite(weight) || weight < 0) {
        throw new ViewerSkinningBoundsError(`weights0 vertex ${vertex} contains an invalid weight`);
      }
      if (weight === 0) continue;
      sum += weight;
      nonzero += 1;
      let box = jointBoxes[joint];
      if (box === undefined) {
        box = { min: new Float64Array([Infinity, Infinity, Infinity]), max: new Float64Array([-Infinity, -Infinity, -Infinity]) };
        jointBoxes[joint] = box;
        usedJointCount += 1;
      }
      includePoint(box, x, y, z);
    }
    if (nonzero === 0 || !Number.isFinite(sum) ||
        Math.abs(sum - 1) > weightSumTolerance * nonzero) {
      throw new ViewerSkinningBoundsError(`weights0 vertex ${vertex} must have non-negative weights summing to 1`);
    }
  }

  const bounds: ViewerSkinningAabb = Object.freeze({
    min: new Float64Array([Infinity, Infinity, Infinity]),
    max: new Float64Array([-Infinity, -Infinity, -Infinity]),
  });
  const persistentCpuBytes = usedJointCount * 6 * Float64Array.BYTES_PER_ELEMENT +
    (3 + 6 + 9) * Float64Array.BYTES_PER_ELEMENT;
  const skinAbsBound = new Float64Array(3);
  const skinPad = new Float64Array(3);
  const roundoffPad = new Float64Array(3);

  const update = (jointMatrices: ArrayLike<number>, meshWorldMatrix: ArrayLike<number>): ViewerSkinningAabb => {
    validateAffineMatrices(jointMatrices, source.jointCount * 16, 'jointMatrices');
    validateAffineMatrices(meshWorldMatrix, 16, 'meshWorldMatrix');
    const min = bounds.min;
    const max = bounds.max;
    min.fill(Infinity);
    max.fill(-Infinity);

    skinAbsBound.fill(0);
    for (let joint = 0; joint < source.jointCount; joint += 1) {
      const box = jointBoxes[joint];
      if (box === undefined) continue;
      const jointOffset = joint * 16;
      for (let axis = 0; axis < 3; axis += 1) {
        const sum = Math.abs(jointMatrices[jointOffset + axis]!) * sourceMaxAbs[0]! +
          Math.abs(jointMatrices[jointOffset + 4 + axis]!) * sourceMaxAbs[1]! +
          Math.abs(jointMatrices[jointOffset + 8 + axis]!) * sourceMaxAbs[2]! +
          Math.abs(jointMatrices[jointOffset + 12 + axis]!);
        skinAbsBound[axis] = Math.max(skinAbsBound[axis]!, sum);
      }
      for (let corner = 0; corner < 8; corner += 1) {
        const x = (corner & 1) === 0 ? box.min[0]! : box.max[0]!;
        const y = (corner & 2) === 0 ? box.min[1]! : box.max[1]!;
        const z = (corner & 4) === 0 ? box.min[2]! : box.max[2]!;
        const skinX = jointMatrices[jointOffset]! * x + jointMatrices[jointOffset + 4]! * y +
          jointMatrices[jointOffset + 8]! * z + jointMatrices[jointOffset + 12]!;
        const skinY = jointMatrices[jointOffset + 1]! * x + jointMatrices[jointOffset + 5]! * y +
          jointMatrices[jointOffset + 9]! * z + jointMatrices[jointOffset + 13]!;
        const skinZ = jointMatrices[jointOffset + 2]! * x + jointMatrices[jointOffset + 6]! * y +
          jointMatrices[jointOffset + 10]! * z + jointMatrices[jointOffset + 14]!;
        const worldX = meshWorldMatrix[0]! * skinX + meshWorldMatrix[4]! * skinY +
          meshWorldMatrix[8]! * skinZ + meshWorldMatrix[12]!;
        const worldY = meshWorldMatrix[1]! * skinX + meshWorldMatrix[5]! * skinY +
          meshWorldMatrix[9]! * skinZ + meshWorldMatrix[13]!;
        const worldZ = meshWorldMatrix[2]! * skinX + meshWorldMatrix[6]! * skinY +
          meshWorldMatrix[10]! * skinZ + meshWorldMatrix[14]!;
        if (!Number.isFinite(worldX) || !Number.isFinite(worldY) || !Number.isFinite(worldZ) ||
            !Number.isFinite(Math.fround(worldX)) || !Number.isFinite(Math.fround(worldY)) ||
            !Number.isFinite(Math.fround(worldZ))) {
          throw new ViewerSkinningBoundsError('transformed joint bounds exceed finite Float32 world coordinates');
        }
        if (worldX < min[0]!) min[0] = worldX;
        if (worldY < min[1]!) min[1] = worldY;
        if (worldZ < min[2]!) min[2] = worldZ;
        if (worldX > max[0]!) max[0] = worldX;
        if (worldY > max[1]!) max[1] = worldY;
        if (worldZ > max[2]!) max[2] = worldZ;
      }
    }

    skinPad[0] = DOT_PRODUCT_ROUNDOFF * Math.max(1, skinAbsBound[0]!);
    skinPad[1] = DOT_PRODUCT_ROUNDOFF * Math.max(1, skinAbsBound[1]!);
    skinPad[2] = DOT_PRODUCT_ROUNDOFF * Math.max(1, skinAbsBound[2]!);
    for (let axis = 0; axis < 3; axis += 1) {
      const worldAbs = Math.abs(meshWorldMatrix[axis]!) * (skinAbsBound[0]! + skinPad[0]!) +
        Math.abs(meshWorldMatrix[4 + axis]!) * (skinAbsBound[1]! + skinPad[1]!) +
        Math.abs(meshWorldMatrix[8 + axis]!) * (skinAbsBound[2]! + skinPad[2]!) +
        Math.abs(meshWorldMatrix[12 + axis]!);
      roundoffPad[axis] = DOT_PRODUCT_ROUNDOFF * Math.max(1, worldAbs) +
        Math.abs(meshWorldMatrix[axis]!) * skinPad[0]! +
        Math.abs(meshWorldMatrix[4 + axis]!) * skinPad[1]! +
        Math.abs(meshWorldMatrix[8 + axis]!) * skinPad[2]!;
      min[axis] -= roundoffPad[axis]!;
      max[axis] += roundoffPad[axis]!;
      if (!Number.isFinite(min[axis]) || !Number.isFinite(max[axis]) ||
          !Number.isFinite(Math.fround(min[axis]!)) || !Number.isFinite(Math.fround(max[axis]!))) {
        throw new ViewerSkinningBoundsError('expanded world bounds exceed finite Float32 coordinates');
      }
    }
    return bounds;
  };

  return Object.freeze({
    vertexCount,
    jointCount: source.jointCount,
    persistentCpuBytes,
    bounds,
    update,
  });
}
