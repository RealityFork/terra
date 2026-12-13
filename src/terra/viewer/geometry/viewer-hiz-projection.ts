import type { ViewerHiZScreenBounds } from './viewer-hiz-occlusion.ts';

export interface ViewerHiZWorldAabb {
  readonly min: ArrayLike<number>;
  readonly max: ArrayLike<number>;
}

export interface ViewerHiZProjectionOptions {
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  /** Maximum per-axis pixel displacement of the projection due to jitter. */
  readonly jitterMarginPixels?: number;
}

export type ViewerHiZProjectionFailReason =
  | 'invalid-input'
  | 'invalid-viewport'
  | 'clip-w'
  | 'near-plane'
  | 'far-plane'
  | 'outside-viewport'
  | 'numeric-overflow';

export type ViewerHiZProjectedBounds =
  | { readonly state: 'projected'; readonly bounds: ViewerHiZScreenBounds }
  | { readonly state: 'fail-open'; readonly visible: true; readonly reason: ViewerHiZProjectionFailReason };

export interface ViewerHiZProjectionWorkspace {
  readonly matrix: Float32Array;
  readonly min: Float32Array;
  readonly max: Float32Array;
  /** Reused clip intervals [xlo,xhi,ylo,yhi,zlo,zhi,wlo,whi]. */
  readonly clipRanges: Float64Array;
  /** Reused ratio intervals [xlo,xhi,ylo,yhi,zlo,zhi]. */
  readonly ratioRanges: Float64Array;
  readonly bounds: { minX: number; minY: number; maxX: number; maxY: number; nearestDepth: number; crossesNearPlane: false };
}

interface PreparedProjectionContext {
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  readonly jitterMarginPixels: number;
}

const preparedContexts = new WeakMap<ViewerHiZProjectionWorkspace, PreparedProjectionContext>();

const MAX_VIEWPORT_DIMENSION = 32_768;
const ROUNDING_GUARD_PIXELS = 1e-4;
const F32_UNIT_ROUNDOFF = 2 ** -24;
const F32_GAMMA_16 = (16 * F32_UNIT_ROUNDOFF) / (1 - 16 * F32_UNIT_ROUNDOFF);
const F32_MIN_NORMAL = 1.1754943508222875e-38;
const NEAR_DEPTH_GUARD = 1e-6;
const floatBits = new DataView(new ArrayBuffer(4));

function fail(reason: ViewerHiZProjectionFailReason): ViewerHiZProjectedBounds {
  return Object.freeze({ state: 'fail-open', visible: true, reason });
}

function nextFloat32(value: number, direction: 'down' | 'up'): number {
  let rounded = Math.fround(value);
  if (!Number.isFinite(rounded) || rounded === value) return rounded;
  if (direction === 'down' ? rounded < value : rounded > value) return rounded;
  floatBits.setFloat32(0, rounded, true);
  const bits = floatBits.getUint32(0, true);
  const next = direction === 'down'
    ? (rounded > 0 ? bits - 1 : bits + 1)
    : (rounded < 0 ? bits - 1 : bits + 1);
  floatBits.setUint32(0, next, true);
  return floatBits.getFloat32(0, true);
}

function finiteVector3(value: ArrayLike<number> | undefined): value is ArrayLike<number> {
  if (value === null || value === undefined || typeof value.length !== 'number' || value.length < 3) return false;
  for (let index = 0; index < 3; index += 1) {
    const component = value[index];
    if (typeof component !== 'number' || !Number.isFinite(component) ||
        !Number.isFinite(Math.fround(component))) return false;
  }
  return true;
}

export function createViewerHiZProjectionWorkspace(): ViewerHiZProjectionWorkspace {
  return Object.freeze({
    matrix: new Float32Array(16),
    min: new Float32Array(3),
    max: new Float32Array(3),
    clipRanges: new Float64Array(8),
    ratioRanges: new Float64Array(6),
    bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0, nearestDepth: 0, crossesNearPlane: false as const },
  });
}

function validateOptions(options: ViewerHiZProjectionOptions): ViewerHiZProjectionFailReason | null {
  if (!options || typeof options !== 'object') return 'invalid-input';
  const { viewportWidth, viewportHeight } = options;
  if (!Number.isSafeInteger(viewportWidth) || viewportWidth <= 0 ||
      !Number.isSafeInteger(viewportHeight) || viewportHeight <= 0 ||
      viewportWidth > MAX_VIEWPORT_DIMENSION || viewportHeight > MAX_VIEWPORT_DIMENSION) return 'invalid-viewport';
  const jitter = options.jitterMarginPixels ?? 0;
  if (typeof jitter !== 'number' || !Number.isFinite(jitter) || jitter < 0 || jitter > MAX_VIEWPORT_DIMENSION) {
    return 'invalid-input';
  }
  return null;
}

function copyMatrix(matrix: ArrayLike<number>, output: Float32Array): ViewerHiZProjectionFailReason | null {
  if (matrix === null || matrix === undefined || typeof matrix.length !== 'number' || matrix.length !== 16) {
    return 'invalid-input';
  }
  for (let i = 0; i < 16; i += 1) {
    const value = matrix[i];
    if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      return 'invalid-input';
    }
    output[i] = Math.fround(value);
  }
  return null;
}

function clipInterval(
  m: Float32Array,
  row: number,
  x: number,
  y: number,
  z: number,
  output: Float64Array,
  offset: number,
): boolean {
  const a = m[row]! * x;
  const b = m[4 + row]! * y;
  const c = m[8 + row]! * z;
  const d = m[12 + row]!;
  const value = ((a + b) + c) + d;
  const absoluteSum = Math.abs(a) + Math.abs(b) + Math.abs(c) + Math.abs(d);
  const error = absoluteSum * F32_GAMMA_16 + 8 * F32_MIN_NORMAL;
  const low = value - error;
  const high = value + error;
  if (!Number.isFinite(low) || !Number.isFinite(high)) return false;
  output[offset] = low;
  output[offset + 1] = high;
  return true;
}

function ratioRange(
  numeratorLow: number,
  numeratorHigh: number,
  denominatorLow: number,
  denominatorHigh: number,
  output: Float64Array,
  offset: number,
): boolean {
  if (!(denominatorLow > 0) || !Number.isFinite(denominatorHigh)) return false;
  const a = numeratorLow / denominatorLow;
  const b = numeratorLow / denominatorHigh;
  const c = numeratorHigh / denominatorLow;
  const d = numeratorHigh / denominatorHigh;
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c) || !Number.isFinite(d)) return false;
  output[offset] = Math.min(a, b, c, d);
  output[offset + 1] = Math.max(a, b, c, d);
  return true;
}

/** Copy/validate one frame's clip matrix once before projecting many boxes. */
export function prepareViewerHiZProjection(
  clipFromWorld: ArrayLike<number>,
  options: ViewerHiZProjectionOptions,
  workspace: ViewerHiZProjectionWorkspace,
): ViewerHiZProjectionFailReason | null {
  if (!workspace || !(workspace.matrix instanceof Float32Array) || workspace.matrix.length !== 16 ||
      !(workspace.min instanceof Float32Array) || workspace.min.length !== 3 ||
      !(workspace.max instanceof Float32Array) || workspace.max.length !== 3 ||
      !(workspace.clipRanges instanceof Float64Array) || workspace.clipRanges.length !== 8 ||
      !(workspace.ratioRanges instanceof Float64Array) || workspace.ratioRanges.length !== 6 || !workspace.bounds) {
    return 'invalid-input';
  }
  const optionError = validateOptions(options);
  if (optionError) {
    preparedContexts.delete(workspace);
    return optionError;
  }
  const matrixError = copyMatrix(clipFromWorld, workspace.matrix);
  if (matrixError) {
    preparedContexts.delete(workspace);
    return matrixError;
  }
  preparedContexts.set(workspace, {
    viewportWidth: options.viewportWidth,
    viewportHeight: options.viewportHeight,
    jitterMarginPixels: options.jitterMarginPixels ?? 0,
  });
  return null;
}

/**
 * Allocation-light projection with a matrix prepared once for this frame.
 * Returns null when projected; otherwise returns a fail-open reason. The
 * mutable workspace.bounds is overwritten on success.
 */
export function projectViewerHiZAabbIntoPrepared(
  aabb: ViewerHiZWorldAabb,
  workspace: ViewerHiZProjectionWorkspace,
): ViewerHiZProjectionFailReason | null {
  if (aabb === null || typeof aabb !== 'object' || !finiteVector3(aabb.min) || !finiteVector3(aabb.max)) {
    return 'invalid-input';
  }
  const context = preparedContexts.get(workspace);
  if (!context) return 'invalid-input';

  for (let axis = 0; axis < 3; axis += 1) {
    const minimum = aabb.min[axis]!;
    const maximum = aabb.max[axis]!;
    if (minimum > maximum) return 'invalid-input';
    workspace.min[axis] = nextFloat32(minimum, 'down');
    workspace.max[axis] = nextFloat32(maximum, 'up');
  }

  let minNdcX = Number.POSITIVE_INFINITY;
  let maxNdcX = Number.NEGATIVE_INFINITY;
  let minNdcY = Number.POSITIVE_INFINITY;
  let maxNdcY = Number.NEGATIVE_INFINITY;
  let nearestDepth = Number.POSITIVE_INFINITY;
  const m = workspace.matrix;
  const c = workspace.clipRanges;
  const r = workspace.ratioRanges;
  for (let corner = 0; corner < 8; corner += 1) {
    const x = corner & 1 ? workspace.max[0]! : workspace.min[0]!;
    const y = corner & 2 ? workspace.max[1]! : workspace.min[1]!;
    const z = corner & 4 ? workspace.max[2]! : workspace.min[2]!;
    if (!clipInterval(m, 0, x, y, z, c, 0) ||
        !clipInterval(m, 1, x, y, z, c, 2) ||
        !clipInterval(m, 2, x, y, z, c, 4) ||
        !clipInterval(m, 3, x, y, z, c, 6)) return 'numeric-overflow';
    if (!(c[6]! > 0)) return 'clip-w';
    if (c[4]! <= Math.max(NEAR_DEPTH_GUARD * c[7]!, 0)) return 'near-plane';
    if (c[5]! >= c[6]!) return 'far-plane';

    if (!ratioRange(c[0]!, c[1]!, c[6]!, c[7]!, r, 0) ||
        !ratioRange(c[2]!, c[3]!, c[6]!, c[7]!, r, 2) ||
        !ratioRange(c[4]!, c[5]!, c[6]!, c[7]!, r, 4)) return 'clip-w';
    minNdcX = Math.min(minNdcX, r[0]!);
    maxNdcX = Math.max(maxNdcX, r[1]!);
    minNdcY = Math.min(minNdcY, r[2]!);
    maxNdcY = Math.max(maxNdcY, r[3]!);
    nearestDepth = Math.min(nearestDepth, r[4]!);
  }

  if (!Number.isFinite(minNdcX) || !Number.isFinite(maxNdcX) ||
      !Number.isFinite(minNdcY) || !Number.isFinite(maxNdcY) ||
      !Number.isFinite(nearestDepth)) return 'numeric-overflow';
  if (minNdcX < -1 || maxNdcX > 1 || minNdcY < -1 || maxNdcY > 1) return 'outside-viewport';
  if (nearestDepth < 0 || nearestDepth >= 1) return nearestDepth < 0 ? 'near-plane' : 'far-plane';

  const viewportWidth = context.viewportWidth;
  const viewportHeight = context.viewportHeight;
  let minX = (minNdcX * 0.5 + 0.5) * viewportWidth;
  let maxX = (maxNdcX * 0.5 + 0.5) * viewportWidth;
  let minY = (0.5 - maxNdcY * 0.5) * viewportHeight;
  let maxY = (0.5 - minNdcY * 0.5) * viewportHeight;
  const guard = ROUNDING_GUARD_PIXELS + context.jitterMarginPixels;
  minX -= guard;
  minY -= guard;
  maxX += guard;
  maxY += guard;
  if (!Number.isFinite(minX) || !Number.isFinite(minY) || !Number.isFinite(maxX) || !Number.isFinite(maxY)) {
    return 'numeric-overflow';
  }
  if (minX < 0 || minY < 0 || maxX > viewportWidth || maxY > viewportHeight) return 'outside-viewport';
  const result = workspace.bounds;
  result.minX = minX;
  result.minY = minY;
  result.maxX = maxX;
  result.maxY = maxY;
  result.nearestDepth = nextFloat32(nearestDepth, 'down');
  return null;
}

/** Convenience one-box entrypoint; batch callers should prepare once per frame. */
export function projectViewerHiZAabbInto(
  aabb: ViewerHiZWorldAabb,
  clipFromWorld: ArrayLike<number>,
  options: ViewerHiZProjectionOptions,
  workspace: ViewerHiZProjectionWorkspace,
): ViewerHiZProjectionFailReason | null {
  const prepareFailure = prepareViewerHiZProjection(clipFromWorld, options, workspace);
  return prepareFailure ?? projectViewerHiZAabbIntoPrepared(aabb, workspace);
}

/**
 * Project a world-space AABB using a column-major world-to-clip matrix with
 * WebGPU clip depth [0,1]. The returned pixel rectangle conservatively encloses
 * all eight corners when every corner is safely beyond the near plane and in
 * front of the far plane. Ambiguous cases fail open.
 */
export function projectViewerHiZAabb(
  aabb: ViewerHiZWorldAabb,
  clipFromWorld: ArrayLike<number>,
  options: ViewerHiZProjectionOptions,
): ViewerHiZProjectedBounds {
  const workspace = createViewerHiZProjectionWorkspace();
  const reason = projectViewerHiZAabbInto(aabb, clipFromWorld, options, workspace);
  if (reason) return fail(reason);
  const bounds = workspace.bounds;
  return Object.freeze({
    state: 'projected',
    bounds: Object.freeze({
      minX: bounds.minX,
      minY: bounds.minY,
      maxX: bounds.maxX,
      maxY: bounds.maxY,
      nearestDepth: bounds.nearestDepth,
      crossesNearPlane: false,
    }),
  });
}

/** Conveniently converts fail-open projection results to the predicate's visible sentinel. */
export function projectedViewerHiZCandidate(result: ViewerHiZProjectedBounds): ViewerHiZScreenBounds | null {
  return result.state === 'projected' ? result.bounds : null;
}
