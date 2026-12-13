const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;
const DEFAULT_MAX_ABS_POSITION = 1_000_000;
const DEFAULT_MAX_ABS_DELTA = 1_000_000;
const DEFAULT_MAX_ABS_WEIGHT = 16;
const FLOAT32_UNIT_ROUNDOFF = 2 ** -24;
const WORLD_DOT_ROUNDOFF = (8 * FLOAT32_UNIT_ROUNDOFF) / (1 - 8 * FLOAT32_UNIT_ROUNDOFF);

export class ViewerMorphBoundsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerMorphBoundsError';
  }
}

export interface ViewerMorphBoundsSource {
  readonly positions: Float32Array;
  /** POSITION deltas, one XYZ Float32 stream per target; undefined means zero delta. */
  readonly targets: readonly (Float32Array | undefined)[];
}

export interface ViewerMorphBoundsOptions {
  readonly maxVertices?: number;
  readonly maxTargets?: number;
  readonly maxAbsPosition?: number;
  readonly maxAbsDelta?: number;
  readonly maxAbsWeight?: number;
}

export interface ViewerMorphAabb {
  readonly min: Float64Array;
  readonly max: Float64Array;
}

export interface ViewerMorphBoundsUpdater {
  readonly vertexCount: number;
  readonly targetCount: number;
  /** Retained typed-array payload bytes for summaries, workspaces and both boxes. */
  readonly persistentCpuBytes: number;
  /** Reused output object; both local/world boxes are overwritten by update(). */
  readonly bounds: { readonly local: ViewerMorphAabb; readonly world: ViewerMorphAabb };
  /**
   * Recompute conservative AABBs for the signed morph weights and mesh transform.
   * No per-update allocations or GPU readback. Inputs outside configured caps,
   * overflow, or a projective matrix throw; callers must fail open for culling.
   */
  update(weights: Float32Array, meshWorldMatrix: ArrayLike<number>): ViewerMorphBoundsUpdater['bounds'];
}

function positiveInteger(value: number | undefined, fallback: number, label: string): number {
  const resolved = value ?? fallback;
  if (!Number.isSafeInteger(resolved) || resolved <= 0) {
    throw new ViewerMorphBoundsError(label + ' must be a positive safe integer');
  }
  return resolved;
}

function positiveFinite(value: number | undefined, fallback: number, label: string): number {
  const resolved = value ?? fallback;
  if (!Number.isFinite(resolved) || resolved <= 0 || !Number.isFinite(Math.fround(resolved))) {
    throw new ViewerMorphBoundsError(label + ' must be positive and finite Float32');
  }
  return resolved;
}

function gamma(operations: number): number {
  const unit = FLOAT32_UNIT_ROUNDOFF;
  const product = operations * unit;
  if (!Number.isFinite(product) || product >= 1) {
    throw new ViewerMorphBoundsError('target count is too large for a finite Float32 roundoff bound');
  }
  return product / (1 - product);
}

function validateWorldMatrix(matrix: ArrayLike<number>): void {
  if (matrix.length !== 16) throw new ViewerMorphBoundsError('meshWorldMatrix must contain 16 values');
  for (let index = 0; index < 16; index += 1) {
    const value = matrix[index];
    if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new ViewerMorphBoundsError('meshWorldMatrix must contain finite Float32 values');
    }
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new ViewerMorphBoundsError('meshWorldMatrix must be affine');
  }
}

function validBox(box: ViewerMorphAabb): boolean {
  for (let axis = 0; axis < 3; axis += 1) {
    if (!Number.isFinite(box.min[axis]) || !Number.isFinite(box.max[axis]) ||
        box.min[axis]! > box.max[axis]! ||
        !Number.isFinite(Math.fround(box.min[axis]!)) ||
        !Number.isFinite(Math.fround(box.max[axis]!))) return false;
  }
  return true;
}

/**
 * Prepare morph-target position bounds without retaining source streams.
 *
 * For each target it stores componentwise delta extrema. At update, a signed
 * weight swaps min/max contribution when negative; summing those intervals
 * yields a conservative local box for base POSITION + Σ(weight × POSITION delta).
 * The local box is transformed through all eight corners for a world box. Both
 * boxes include explicit Float32 roundoff expansion. Targets are applied before
 * skinning in glTF; this helper covers morph-only geometry. Combining morphs
 * and skinning requires per-joint target bounds and is outside this contract.
 */
export function createViewerMorphBoundsUpdater(
  source: ViewerMorphBoundsSource,
  options: ViewerMorphBoundsOptions = {},
): ViewerMorphBoundsUpdater {
  if (source === null || typeof source !== 'object') throw new ViewerMorphBoundsError('source must be an object');
  const maxVertices = positiveInteger(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxTargets = positiveInteger(options.maxTargets, DEFAULT_MAX_TARGETS, 'maxTargets');
  const maxAbsPosition = positiveFinite(options.maxAbsPosition, DEFAULT_MAX_ABS_POSITION, 'maxAbsPosition');
  const maxAbsDelta = positiveFinite(options.maxAbsDelta, DEFAULT_MAX_ABS_DELTA, 'maxAbsDelta');
  const maxAbsWeight = positiveFinite(options.maxAbsWeight, DEFAULT_MAX_ABS_WEIGHT, 'maxAbsWeight');
  if (!(source.positions instanceof Float32Array) || source.positions.length === 0 || source.positions.length % 3 !== 0) {
    throw new ViewerMorphBoundsError('positions must be a non-empty Float32 XYZ stream');
  }
  const vertexCount = source.positions.length / 3;
  if (vertexCount > maxVertices) {
    throw new ViewerMorphBoundsError('vertexCount exceeds configured maximum');
  }
  if (!Array.isArray(source.targets) || source.targets.length > maxTargets) {
    throw new ViewerMorphBoundsError('targets must be an array within the configured target cap');
  }

  const targetCount = source.targets.length;
  const baseBounds = new Float64Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
  for (let valueIndex = 0; valueIndex < source.positions.length; valueIndex += 1) {
    const value = source.positions[valueIndex]!;
    if (!Number.isFinite(value) || Math.abs(value) > maxAbsPosition) {
      throw new ViewerMorphBoundsError('POSITION exceeds finite position cap or contains a non-finite value');
    }
    const axis = valueIndex % 3;
    baseBounds[axis] = Math.min(baseBounds[axis]!, value);
    baseBounds[axis + 3] = Math.max(baseBounds[axis + 3]!, value);
  }

  const targetBounds = new Float64Array(targetCount * 6);
  for (let target = 0; target < targetCount; target += 1) {
    const delta = source.targets[target];
    if (delta === undefined) continue;
    if (!(delta instanceof Float32Array) || delta.length !== source.positions.length) {
      throw new ViewerMorphBoundsError('each morph target must be a matching Float32 XYZ delta stream or undefined');
    }
    const offset = target * 6;
    targetBounds[offset] = Infinity;
    targetBounds[offset + 1] = Infinity;
    targetBounds[offset + 2] = Infinity;
    targetBounds[offset + 3] = -Infinity;
    targetBounds[offset + 4] = -Infinity;
    targetBounds[offset + 5] = -Infinity;
    for (let valueIndex = 0; valueIndex < delta.length; valueIndex += 1) {
      const value = delta[valueIndex]!;
      if (!Number.isFinite(value) || Math.abs(value) > maxAbsDelta) {
        throw new ViewerMorphBoundsError('morph POSITION delta exceeds finite delta cap or contains a non-finite value');
      }
      const axis = valueIndex % 3;
      targetBounds[offset + axis] = Math.min(targetBounds[offset + axis]!, value);
      targetBounds[offset + axis + 3] = Math.max(targetBounds[offset + axis + 3]!, value);
    }
  }

  const localBox: ViewerMorphAabb = Object.freeze({
    min: new Float64Array([Infinity, Infinity, Infinity]),
    max: new Float64Array([-Infinity, -Infinity, -Infinity]),
  });
  const worldBox: ViewerMorphAabb = Object.freeze({
    min: new Float64Array([Infinity, Infinity, Infinity]),
    max: new Float64Array([-Infinity, -Infinity, -Infinity]),
  });
  const localMagnitude = new Float64Array(3);
  const localPad = new Float64Array(3);
  const worldPad = new Float64Array(3);
  const morphGamma = gamma(2 * targetCount + 2);
  const persistentCpuBytes = baseBounds.byteLength + targetBounds.byteLength +
    localBox.min.byteLength + localBox.max.byteLength +
    worldBox.min.byteLength + worldBox.max.byteLength +
    localMagnitude.byteLength + localPad.byteLength + worldPad.byteLength;

  const update = (weights: Float32Array, meshWorldMatrix: ArrayLike<number>) => {
    if (!(weights instanceof Float32Array) || weights.length !== targetCount) {
      throw new ViewerMorphBoundsError('weights must be a matching Float32 value per morph target');
    }
    validateWorldMatrix(meshWorldMatrix);

    const localMin = localBox.min;
    const localMax = localBox.max;
    for (let axis = 0; axis < 3; axis += 1) {
      localMin[axis] = baseBounds[axis]!;
      localMax[axis] = baseBounds[axis + 3]!;
      localMagnitude[axis] = Math.max(Math.abs(localMin[axis]!), Math.abs(localMax[axis]!));
    }
    for (let target = 0; target < targetCount; target += 1) {
      const weight = weights[target]!;
      if (!Number.isFinite(weight) || Math.abs(weight) > maxAbsWeight ||
          !Number.isFinite(Math.fround(weight))) {
        throw new ViewerMorphBoundsError('morph weight exceeds finite configured cap or is non-finite');
      }
      const offset = target * 6;
      for (let axis = 0; axis < 3; axis += 1) {
        const deltaMin = targetBounds[offset + axis]!;
        const deltaMax = targetBounds[offset + axis + 3]!;
        const minimumContribution = weight >= 0 ? weight * deltaMin : weight * deltaMax;
        const maximumContribution = weight >= 0 ? weight * deltaMax : weight * deltaMin;
        localMin[axis] += minimumContribution;
        localMax[axis] += maximumContribution;
        localMagnitude[axis] += Math.abs(weight) * Math.max(Math.abs(deltaMin), Math.abs(deltaMax));
      }
    }

    for (let axis = 0; axis < 3; axis += 1) {
      localPad[axis] = morphGamma * Math.max(1, localMagnitude[axis]!);
      localMin[axis] -= localPad[axis]!;
      localMax[axis] += localPad[axis]!;
    }

    const worldMin = worldBox.min;
    const worldMax = worldBox.max;
    worldMin.fill(Infinity);
    worldMax.fill(-Infinity);
    for (let corner = 0; corner < 8; corner += 1) {
      const x = (corner & 1) === 0 ? localMin[0]! : localMax[0]!;
      const y = (corner & 2) === 0 ? localMin[1]! : localMax[1]!;
      const z = (corner & 4) === 0 ? localMin[2]! : localMax[2]!;
      const worldX = meshWorldMatrix[0]! * x + meshWorldMatrix[4]! * y + meshWorldMatrix[8]! * z + meshWorldMatrix[12]!;
      const worldY = meshWorldMatrix[1]! * x + meshWorldMatrix[5]! * y + meshWorldMatrix[9]! * z + meshWorldMatrix[13]!;
      const worldZ = meshWorldMatrix[2]! * x + meshWorldMatrix[6]! * y + meshWorldMatrix[10]! * z + meshWorldMatrix[14]!;
      if (!Number.isFinite(worldX) || !Number.isFinite(worldY) || !Number.isFinite(worldZ)) {
        throw new ViewerMorphBoundsError('transformed morph bounds are non-finite');
      }
      if (worldX < worldMin[0]!) worldMin[0] = worldX;
      if (worldY < worldMin[1]!) worldMin[1] = worldY;
      if (worldZ < worldMin[2]!) worldMin[2] = worldZ;
      if (worldX > worldMax[0]!) worldMax[0] = worldX;
      if (worldY > worldMax[1]!) worldMax[1] = worldY;
      if (worldZ > worldMax[2]!) worldMax[2] = worldZ;
    }

    for (let axis = 0; axis < 3; axis += 1) {
      const worldMagnitude =
        Math.abs(meshWorldMatrix[axis]!) * (localMagnitude[0]! + localPad[0]!) +
        Math.abs(meshWorldMatrix[4 + axis]!) * (localMagnitude[1]! + localPad[1]!) +
        Math.abs(meshWorldMatrix[8 + axis]!) * (localMagnitude[2]! + localPad[2]!) +
        Math.abs(meshWorldMatrix[12 + axis]!);
      worldPad[axis] = WORLD_DOT_ROUNDOFF * Math.max(1, worldMagnitude) +
        Math.abs(meshWorldMatrix[axis]!) * localPad[0]! +
        Math.abs(meshWorldMatrix[4 + axis]!) * localPad[1]! +
        Math.abs(meshWorldMatrix[8 + axis]!) * localPad[2]!;
      worldMin[axis] -= worldPad[axis]!;
      worldMax[axis] += worldPad[axis]!;
    }

    if (!validBox(localBox) || !validBox(worldBox)) {
      throw new ViewerMorphBoundsError('expanded morph bounds exceed finite Float32 coordinates');
    }
    return state.bounds;
  };

  const state = Object.freeze({
    vertexCount,
    targetCount,
    persistentCpuBytes,
    bounds: Object.freeze({ local: localBox, world: worldBox }),
    update,
  });
  return state;
}
