import type {
  CascadedShadowBounds,
  CascadedShadowFit,
  CascadedShadowVec3,
} from './cascaded-shadow.ts';

/** The helper examines at most this many known scene caster AABBs per call. */
export const TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION = 4096;

export interface CascadedShadowWorldAabb {
  readonly min: CascadedShadowVec3;
  readonly max: CascadedShadowVec3;
}

export interface CascadedShadowCasterExpansion {
  readonly fit: CascadedShadowFit;
  /** Input indexes whose projected ray bundle may reach the camera slice. */
  readonly includedCasterIndices: readonly number[];
  readonly testedCasterCount: number;
  readonly expanded: boolean;
}

interface LightAabb {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minDepth: number;
  maxDepth: number;
}

type Point2 = readonly [number, number];
type LightPoint = readonly [number, number, number];

function finiteVec3(value: CascadedShadowVec3, name: string): void {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(Number.isFinite)) {
    throw new RangeError(name + ' must contain exactly three finite values');
  }
}

function dot(a: CascadedShadowVec3, b: CascadedShadowVec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function project(point: CascadedShadowVec3, fit: CascadedShadowFit): LightPoint {
  const x = dot(fit.lightRight, point);
  const y = dot(fit.lightUp, point);
  const depth = dot(fit.lightDirection, point);
  if (![x, y, depth].every(Number.isFinite)) {
    throw new RangeError('caster AABB light-space projection overflowed');
  }
  return [x, y, depth];
}

function cross2(a: Point2, b: Point2, c: Point2): number {
  const abx = b[0] - a[0], aby = b[1] - a[1];
  const acx = c[0] - a[0], acy = c[1] - a[1];
  const scale = Math.max(Math.abs(abx), Math.abs(aby), Math.abs(acx), Math.abs(acy));
  if (!Number.isFinite(scale)) throw new RangeError('caster projection span overflowed');
  if (scale === 0) return 0;
  return (abx / scale) * (acy / scale) - (aby / scale) * (acx / scale);
}

function convexHull(points: readonly Point2[]): Point2[] {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const unique: Point2[] = [];
  for (const point of sorted) {
    const previous = unique[unique.length - 1];
    if (!previous || point[0] !== previous[0] || point[1] !== previous[1]) unique.push(point);
  }
  if (unique.length <= 2) return unique;
  const lower: Point2[] = [];
  for (const point of unique) {
    while (lower.length >= 2 && cross2(lower[lower.length - 2]!, lower[lower.length - 1]!, point) <= 0) lower.pop();
    lower.push(point);
  }
  const upper: Point2[] = [];
  for (let index = unique.length - 1; index >= 0; index -= 1) {
    const point = unique[index]!;
    while (upper.length >= 2 && cross2(upper[upper.length - 2]!, upper[upper.length - 1]!, point) <= 0) upper.pop();
    upper.push(point);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function projectInterval(points: readonly Point2[], axis: Point2): readonly [number, number] {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    const value = point[0] * axis[0] + point[1] * axis[1];
    if (!Number.isFinite(value)) throw new RangeError('caster projection interval overflowed');
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
  }
  return [minimum, maximum];
}

function separatedOnAxis(a: readonly Point2[], b: readonly Point2[], axis: Point2): boolean {
  const [minA, maxA] = projectInterval(a, axis);
  const [minB, maxB] = projectInterval(b, axis);
  const tolerance = 1e-10 * Math.max(1, Math.abs(minA), Math.abs(maxA), Math.abs(minB), Math.abs(maxB));
  return maxA < minB - tolerance || maxB < minA - tolerance;
}

/**
 * Convex SAT over all polygon edge normals and tangents, plus world axes.
 * The extra tangent axes make point/line projected AABBs conservative too.
 */
function projectedRegionsOverlap(a: readonly Point2[], b: readonly Point2[]): boolean {
  if (a.length === 0 || b.length === 0) return false;
  const axes: Point2[] = [[1, 0], [0, 1]];
  for (const polygon of [a, b]) {
    for (let index = 0; index < polygon.length; index += 1) {
      const current = polygon[index]!;
      const next = polygon[(index + 1) % polygon.length]!;
      const dx = next[0] - current[0], dy = next[1] - current[1];
      const scale = Math.max(Math.abs(dx), Math.abs(dy));
      if (!Number.isFinite(scale)) throw new RangeError('caster projection edge overflowed');
      if (scale === 0) continue;
      const x = dx / scale, y = dy / scale;
      axes.push([x, y], [-y, x]);
    }
  }
  return !axes.some(axis => separatedOnAxis(a, b, axis));
}

function validateFit(fit: CascadedShadowFit): void {
  if (!fit || !Array.isArray(fit.frustumCorners) || fit.frustumCorners.length !== 8) {
    throw new RangeError('cascade fit must contain eight receiver frustum corners');
  }
  finiteVec3(fit.lightRight, 'lightRight');
  finiteVec3(fit.lightUp, 'lightUp');
  finiteVec3(fit.lightDirection, 'lightDirection');
  const bounds = fit.lightSpaceBounds;
  if (!bounds || !Object.values(bounds).every(Number.isFinite) ||
      !(bounds.maxX > bounds.minX) || !(bounds.maxY > bounds.minY) ||
      !(bounds.maxDepth > bounds.minDepth)) {
    throw new RangeError('cascade fit has invalid light-space bounds');
  }
  if (!Number.isSafeInteger(fit.shadowWidth) || fit.shadowWidth < 2 ||
      !Number.isSafeInteger(fit.shadowHeight) || fit.shadowHeight < 2 ||
      !Number.isFinite(fit.texelWorldSizeX) || fit.texelWorldSizeX <= 0 ||
      !Number.isFinite(fit.texelWorldSizeY) || fit.texelWorldSizeY <= 0) {
    throw new RangeError('cascade fit has invalid shadow dimensions or texel sizes');
  }
  for (const corner of fit.frustumCorners) finiteVec3(corner, 'frustum corner');
}

function projectedAabb(aabb: CascadedShadowWorldAabb, fit: CascadedShadowFit): LightAabb {
  finiteVec3(aabb.min, 'caster AABB min');
  finiteVec3(aabb.max, 'caster AABB max');
  for (let axis = 0; axis < 3; axis += 1) {
    if (aabb.min[axis]! > aabb.max[axis]!) throw new RangeError('caster AABB min must not exceed max');
  }
  const points: Point2[] = [];
  const depths: number[] = [];
  for (let corner = 0; corner < 8; corner += 1) {
    const point: CascadedShadowVec3 = [
      corner & 1 ? aabb.max[0] : aabb.min[0],
      corner & 2 ? aabb.max[1] : aabb.min[1],
      corner & 4 ? aabb.max[2] : aabb.min[2],
    ];
    const light = project(point, fit);
    points.push([light[0], light[1]]);
    depths.push(light[2]);
  }
  return {
    minX: Math.min(...points.map(point => point[0])),
    maxX: Math.max(...points.map(point => point[0])),
    minY: Math.min(...points.map(point => point[1])),
    maxY: Math.max(...points.map(point => point[1])),
    minDepth: Math.min(...depths),
    maxDepth: Math.max(...depths),
  };
}

function makeWorldToClip(fit: CascadedShadowFit, bounds: CascadedShadowBounds): Float32Array {
  const width = bounds.maxX - bounds.minX;
  const height = bounds.maxY - bounds.minY;
  const depth = bounds.maxDepth - bounds.minDepth;
  const sx = 2 / width, sy = 2 / height, sz = 1 / depth;
  const cx = (bounds.minX + bounds.maxX) * 0.5;
  const cy = (bounds.minY + bounds.maxY) * 0.5;
  const values = [
    sx * fit.lightRight[0], sy * fit.lightUp[0], sz * fit.lightDirection[0], 0,
    sx * fit.lightRight[1], sy * fit.lightUp[1], sz * fit.lightDirection[1], 0,
    sx * fit.lightRight[2], sy * fit.lightUp[2], sz * fit.lightDirection[2], 0,
    -sx * cx, -sy * cy, -sz * bounds.minDepth, 1,
  ];
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const rounded = Math.fround(values[index]!);
    if (!Number.isFinite(values[index]) || !Number.isFinite(rounded) ||
        (values[index] !== 0 && rounded === 0)) {
      throw new RangeError('expanded cascade matrix is not representable as Float32');
    }
    result[index] = rounded;
  }
  return result;
}

function validateFloat32ClipCoverage(
  matrix: Float32Array,
  points: readonly CascadedShadowVec3[],
): void {
  const epsilon = 1.1920928955078125e-7;
  const tolerance = 1e-5;
  for (const point of points) {
    const terms = [
      matrix[0]! * point[0], matrix[4]! * point[1], matrix[8]! * point[2], matrix[12]!,
      matrix[1]! * point[0], matrix[5]! * point[1], matrix[9]! * point[2], matrix[13]!,
      matrix[2]! * point[0], matrix[6]! * point[1], matrix[10]! * point[2], matrix[14]!,
    ];
    if (!terms.every(Number.isFinite)) {
      throw new RangeError('expanded cascade Float32 clip transform overflowed');
    }
    const clipX = terms[0]! + terms[1]! + terms[2]! + terms[3]!;
    const clipY = terms[4]! + terms[5]! + terms[6]! + terms[7]!;
    const clipZ = terms[8]! + terms[9]! + terms[10]! + terms[11]!;
    const errorX = 8 * epsilon * (Math.abs(terms[0]!) + Math.abs(terms[1]!) + Math.abs(terms[2]!) + Math.abs(terms[3]!));
    const errorY = 8 * epsilon * (Math.abs(terms[4]!) + Math.abs(terms[5]!) + Math.abs(terms[6]!) + Math.abs(terms[7]!));
    const errorZ = 8 * epsilon * (Math.abs(terms[8]!) + Math.abs(terms[9]!) + Math.abs(terms[10]!) + Math.abs(terms[11]!));
    if (![clipX, clipY, clipZ, errorX, errorY, errorZ].every(Number.isFinite) ||
        clipX - errorX < -1 - tolerance || clipX + errorX > 1 + tolerance ||
        clipY - errorY < -1 - tolerance || clipY + errorY > 1 + tolerance ||
        clipZ - errorZ < -tolerance || clipZ + errorZ > 1 + tolerance) {
      throw new RangeError('expanded cascade Float32 matrix cannot conservatively represent receiver/caster clip bounds');
    }
  }
}

function snapCenteredBounds(
  min: number,
  max: number,
  quantum: number,
): readonly [number, number, number, number] {
  const center = (min + max) * 0.5;
  const grid = center / quantum;
  if (!Number.isFinite(center) || !Number.isFinite(grid)) {
    throw new RangeError('expanded cascade center cannot be snapped');
  }
  const snapped = Math.round(grid) * quantum;
  const halfExtent = Math.max(snapped - min, max - snapped, 0) + quantum;
  const low = snapped - halfExtent;
  const high = snapped + halfExtent;
  if (![snapped, halfExtent, low, high].every(Number.isFinite) || !(high > low)) {
    throw new RangeError('expanded cascade XY bounds overflowed');
  }
  return [low, high, snapped, (high - low)];
}

/**
 * Expands one camera slice only for scene AABBs whose projected shadow-ray
 * bundle overlaps the projected receiver frustum and can travel forward in
 * light depth. This test is conservative: depth uses the global farthest
 * receiver depth, so some non-hitting casters may be retained, but separated
 * projected AABBs and casters wholly downstream are rejected. It does not
 * prove per-pixel occlusion or add bias/filtering. The generated Float32
 * matrix is checked against every receiver and included caster AABB corner;
 * coordinate ranges whose cancellation cannot be conservatively represented
 * are rejected rather than returning a fit that clips submitted geometry.
 *
 * Up to 4096 AABBs are inspected (eight corners each). The helper allocates
 * bounded scratch only and never copies the input list or mesh geometry.
 */
export function expandCascadeForCasterAabbs(
  fit: CascadedShadowFit,
  casters: readonly CascadedShadowWorldAabb[],
): CascadedShadowCasterExpansion {
  validateFit(fit);
  if (!Array.isArray(casters) || casters.length > TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION) {
    throw new RangeError('caster AABB list exceeds the 4096-item expansion limit');
  }
  const receiverProjected = convexHull(fit.frustumCorners.map(corner => {
    const point = project(corner, fit);
    return [point[0], point[1]] as const;
  }));
  const receiverMaxDepth = Math.max(...fit.frustumCorners.map(corner => dot(fit.lightDirection, corner)));
  if (!Number.isFinite(receiverMaxDepth)) throw new RangeError('receiver depth projection overflowed');

  const includedCasterIndices: number[] = [];
  let minX = fit.lightSpaceBounds.minX;
  let maxX = fit.lightSpaceBounds.maxX;
  let minY = fit.lightSpaceBounds.minY;
  let maxY = fit.lightSpaceBounds.maxY;
  let minDepth = fit.lightSpaceBounds.minDepth;
  let maxDepth = fit.lightSpaceBounds.maxDepth;

  for (let index = 0; index < casters.length; index += 1) {
    const lightBounds = projectedAabb(casters[index]!, fit);
    if (lightBounds.minDepth > receiverMaxDepth) continue;
    const projected = convexHull(projectedAabbCorners(casters[index]!, fit));
    if (!projectedRegionsOverlap(receiverProjected, projected)) continue;
    includedCasterIndices.push(index);
    minX = Math.min(minX, lightBounds.minX);
    maxX = Math.max(maxX, lightBounds.maxX);
    minY = Math.min(minY, lightBounds.minY);
    maxY = Math.max(maxY, lightBounds.maxY);
    minDepth = Math.min(minDepth, lightBounds.minDepth);
    maxDepth = Math.max(maxDepth, lightBounds.maxDepth);
  }

  if (includedCasterIndices.length === 0) {
    return { fit, includedCasterIndices, testedCasterCount: casters.length, expanded: false };
  }

  const [expandedMinX, expandedMaxX, snappedCenterX, xSpan] =
    snapCenteredBounds(minX, maxX, fit.texelWorldSizeX);
  const [expandedMinY, expandedMaxY, snappedCenterY, ySpan] =
    snapCenteredBounds(minY, maxY, fit.texelWorldSizeY);
  const bounds: CascadedShadowBounds = {
    minX: expandedMinX, maxX: expandedMaxX,
    minY: expandedMinY, maxY: expandedMaxY,
    minDepth, maxDepth,
  };
  if (!Object.values(bounds).every(Number.isFinite)) throw new RangeError('expanded cascade bounds are not finite');
  const lightViewProjection = makeWorldToClip(fit, bounds);
  const coveragePoints: CascadedShadowVec3[] = [...fit.frustumCorners];
  for (const index of includedCasterIndices) {
    const aabb = casters[index]!;
    for (let corner = 0; corner < 8; corner += 1) {
      coveragePoints.push([
        corner & 1 ? aabb.max[0] : aabb.min[0],
        corner & 2 ? aabb.max[1] : aabb.min[1],
        corner & 4 ? aabb.max[2] : aabb.min[2],
      ]);
    }
  }
  validateFloat32ClipCoverage(lightViewProjection, coveragePoints);
  const expandedFit: CascadedShadowFit = {
    ...fit,
    snappedCenterX,
    snappedCenterY,
    texelWorldSizeX: xSpan / fit.shadowWidth,
    texelWorldSizeY: ySpan / fit.shadowHeight,
    lightSpaceBounds: bounds,
    lightViewProjection,
  };
  return { fit: expandedFit, includedCasterIndices, testedCasterCount: casters.length, expanded: true };
}

function projectedAabbCorners(aabb: CascadedShadowWorldAabb, fit: CascadedShadowFit): Point2[] {
  const points: Point2[] = [];
  for (let corner = 0; corner < 8; corner += 1) {
    const point: CascadedShadowVec3 = [
      corner & 1 ? aabb.max[0] : aabb.min[0],
      corner & 2 ? aabb.max[1] : aabb.min[1],
      corner & 4 ? aabb.max[2] : aabb.min[2],
    ];
    const light = project(point, fit);
    points.push([light[0], light[1]]);
  }
  return points;
}
