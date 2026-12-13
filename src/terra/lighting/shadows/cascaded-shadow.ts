/**
 * CPU preparation for a small cascaded directional-shadow prototype.
 *
 * Split generation uses the practical uniform/logarithmic blend. Cascade fitting
 * encloses the perspective slice in an orientation-independent sphere, snaps its
 * light-space XY center to shadow texels, and fits Z to the slice plus explicit
 * light-direction padding. Padding does not discover off-camera casters; callers
 * must choose enough depth padding for their scene. This module only prepares
 * split distances and matrices: it is not a shadow renderer or viewer integration.
 */
export const TERRA_CSM_MAX_CASCADES = 8;
export const TERRA_CSM_MAX_SHADOW_DIMENSION = 8192;
const RADIUS_QUANTIZATION = 4096;
const BASIS_EPSILON = 1e-10;

export type CascadedShadowVec3 = readonly [number, number, number];

export class CascadedShadowError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CascadedShadowError';
  }
}

export interface PerspectiveShadowCamera {
  readonly position: CascadedShadowVec3;
  readonly forward: CascadedShadowVec3;
  readonly up: CascadedShadowVec3;
  readonly verticalFovRadians: number;
  readonly aspect: number;
  readonly nearDistance: number;
  readonly farDistance: number;
}
export interface CascadedShadowSplitConfig {
  readonly nearDistance: number;
  readonly farDistance: number;
  readonly cascadeCount: number;
  /** 0 gives uniform splits, 1 logarithmic splits. */
  readonly logarithmicBlend: number;
}
export interface CascadedShadowSplitRange {
  readonly index: number;
  readonly nearDistance: number;
  readonly farDistance: number;
}
export interface CascadedShadowSplits {
  readonly boundaries: readonly number[];
  readonly ranges: readonly CascadedShadowSplitRange[];
}
export interface CascadedShadowFitConfig {
  readonly width: number;
  readonly height: number;
  readonly nearDistance: number;
  readonly farDistance: number;
  /** Extends fitted depth along light rays to include off-slice casters. */
  readonly lightDepthPadding?: number;
}
export interface CascadedShadowBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly minDepth: number;
  readonly maxDepth: number;
}
export interface CascadedShadowFit {
  readonly nearDistance: number;
  readonly farDistance: number;
  readonly shadowWidth: number;
  readonly shadowHeight: number;
  readonly radius: number;
  readonly snappedCenterX: number;
  readonly snappedCenterY: number;
  readonly texelWorldSizeX: number;
  readonly texelWorldSizeY: number;
  readonly lightRight: CascadedShadowVec3;
  readonly lightUp: CascadedShadowVec3;
  /** Unit ray-travel direction used as the light-space depth axis. */
  readonly lightDirection: CascadedShadowVec3;
  /** Eight world-space corners, ordered near plane then far plane. */
  readonly frustumCorners: readonly CascadedShadowVec3[];
  readonly lightSpaceBounds: CascadedShadowBounds;
  /** Column-major matrix mapping world positions to WebGPU clip coordinates. */
  readonly lightViewProjection: Float32Array;
}

function fail(message: string): never {
  throw new CascadedShadowError(message);
}
function finiteVec3(value: CascadedShadowVec3, label: string): void {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(Number.isFinite)) {
    fail(label + ' must contain exactly three finite components');
  }
}
function normalize(value: CascadedShadowVec3, label: string): [number, number, number] {
  finiteVec3(value, label);
  const scale = Math.max(Math.abs(value[0]), Math.abs(value[1]), Math.abs(value[2]));
  if (!(scale > 0)) fail(label + ' must be nonzero');
  const x = value[0] / scale, y = value[1] / scale, z = value[2] / scale;
  const length = Math.hypot(x, y, z);
  if (!(length > 0) || !Number.isFinite(length)) fail(label + ' cannot be normalized');
  return [x / length, y / length, z / length];
}
function cross(a: CascadedShadowVec3, b: CascadedShadowVec3): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function dot(a: CascadedShadowVec3, b: CascadedShadowVec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function addScaled(a: CascadedShadowVec3, b: CascadedShadowVec3, scale: number): [number, number, number] {
  const value: [number, number, number] = [
    a[0] + b[0] * scale,
    a[1] + b[1] * scale,
    a[2] + b[2] * scale,
  ];
  if (!value.every(Number.isFinite)) fail('perspective slice corner overflowed');
  return value;
}
function requirePositiveFinite(value: number, label: string): void {
  if (!Number.isFinite(value) || value <= 0) fail(label + ' must be finite and positive');
}
function validateDistances(nearDistance: number, farDistance: number): void {
  requirePositiveFinite(nearDistance, 'nearDistance');
  requirePositiveFinite(farDistance, 'farDistance');
  if (!(farDistance > nearDistance)) fail('farDistance must be greater than nearDistance');
}
function validateMapSize(width: number, height: number): void {
  if (!Number.isSafeInteger(width) || width < 2 || width > TERRA_CSM_MAX_SHADOW_DIMENSION ||
      !Number.isSafeInteger(height) || height < 2 || height > TERRA_CSM_MAX_SHADOW_DIMENSION) {
    fail('shadow dimensions must be integers in [2, ' + TERRA_CSM_MAX_SHADOW_DIMENSION + ']');
  }
}

/** Calculates strictly increasing perspective cascade boundaries and ranges. */
export function computeCascadedShadowSplits(config: CascadedShadowSplitConfig): CascadedShadowSplits {
  const { nearDistance, farDistance, cascadeCount, logarithmicBlend } = config;
  validateDistances(nearDistance, farDistance);
  if (!Number.isSafeInteger(cascadeCount) || cascadeCount < 1 || cascadeCount > TERRA_CSM_MAX_CASCADES) {
    fail('cascadeCount must be an integer in [1, ' + TERRA_CSM_MAX_CASCADES + ']');
  }
  if (!Number.isFinite(logarithmicBlend) || logarithmicBlend < 0 || logarithmicBlend > 1) {
    fail('logarithmicBlend must be in [0, 1]');
  }

  const boundaries = [nearDistance];
  const logNear = Math.log(nearDistance);
  const logSpan = Math.log(farDistance) - logNear;
  for (let index = 1; index < cascadeCount; index += 1) {
    const fraction = index / cascadeCount;
    const uniform = nearDistance + (farDistance - nearDistance) * fraction;
    const logarithmic = Math.exp(logNear + logSpan * fraction);
    const split = uniform * (1 - logarithmicBlend) + logarithmic * logarithmicBlend;
    if (!Number.isFinite(split) || !(split > boundaries[boundaries.length - 1]!) || !(split < farDistance)) {
      fail('requested cascade count cannot be represented as strictly increasing split distances');
    }
    boundaries.push(split);
  }
  boundaries.push(farDistance);
  const ranges = boundaries.slice(0, -1).map((near, index) => ({
    index,
    nearDistance: near,
    farDistance: boundaries[index + 1]!,
  }));
  return { boundaries, ranges };
}

function normalizeCamera(camera: PerspectiveShadowCamera): {
  position: CascadedShadowVec3;
  forward: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
  tanHalfFov: number;
} {
  finiteVec3(camera.position, 'camera position');
  const forward = normalize(camera.forward, 'camera forward');
  const upHint = normalize(camera.up, 'camera up');
  const rightRaw = cross(forward, upHint);
  const rightLength = Math.hypot(rightRaw[0], rightRaw[1], rightRaw[2]);
  if (!(rightLength > BASIS_EPSILON) || !Number.isFinite(rightLength)) {
    fail('camera forward and up must not be parallel');
  }
  const right = normalize(rightRaw, 'camera right');
  const up = normalize(cross(right, forward), 'orthogonal camera up');
  if (!Number.isFinite(camera.verticalFovRadians) ||
      camera.verticalFovRadians <= 0 || camera.verticalFovRadians >= Math.PI) {
    fail('verticalFovRadians must be in (0, pi)');
  }
  requirePositiveFinite(camera.aspect, 'aspect');
  validateDistances(camera.nearDistance, camera.farDistance);
  const tanHalfFov = Math.tan(camera.verticalFovRadians * 0.5);
  requirePositiveFinite(tanHalfFov, 'vertical field-of-view tangent');
  return { position: camera.position, forward, right, up, tanHalfFov };
}

function perspectiveSliceCorners(
  camera: PerspectiveShadowCamera,
  basis: ReturnType<typeof normalizeCamera>,
  nearDistance: number,
  farDistance: number,
): [number, number, number][] {
  const result: [number, number, number][] = [];
  for (const distance of [nearDistance, farDistance]) {
    const center = addScaled(basis.position, basis.forward, distance);
    const halfHeight = distance * basis.tanHalfFov;
    const halfWidth = halfHeight * camera.aspect;
    if (!Number.isFinite(halfHeight) || !Number.isFinite(halfWidth)) fail('perspective frustum slice extents overflowed');
    for (const verticalSign of [-1, 1]) {
      for (const horizontalSign of [-1, 1]) {
        const corner = addScaled(addScaled(center, basis.right, horizontalSign * halfWidth), basis.up, verticalSign * halfHeight);
        result.push(corner);
      }
    }
  }
  return result;
}
function snap(value: number, quantum: number): number {
  const units = value / quantum;
  if (!Number.isFinite(units)) fail('light-space center cannot be represented for texel snapping');
  const result = Math.round(units) * quantum;
  if (!Number.isFinite(result)) fail('snapped light-space center overflowed');
  return result;
}
function makeWorldToClip(
  right: CascadedShadowVec3,
  up: CascadedShadowVec3,
  direction: CascadedShadowVec3,
  bounds: CascadedShadowBounds,
): Float32Array {
  const width = bounds.maxX - bounds.minX;
  const height = bounds.maxY - bounds.minY;
  const depth = bounds.maxDepth - bounds.minDepth;
  const sx = 2 / width, sy = 2 / height, sz = 1 / depth;
  const cx = (bounds.minX + bounds.maxX) * 0.5;
  const cy = (bounds.minY + bounds.maxY) * 0.5;
  const matrix = new Float64Array([
    sx * right[0], sy * up[0], sz * direction[0], 0,
    sx * right[1], sy * up[1], sz * direction[1], 0,
    sx * right[2], sy * up[2], sz * direction[2], 0,
    -sx * cx, -sy * cy, -sz * bounds.minDepth, 1,
  ]);
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = matrix[index]!;
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded) || (value !== 0 && rounded === 0)) {
      fail('world-to-clip matrix is not representable as Float32');
    }
    result[index] = rounded;
  }
  return result;
}

/**
 * Fits one perspective-frustum slice to a stable directional-light projection.
 *
 * lightDirection is the direction shadow rays travel, from the light into the
 * scene. XY uses a square-enclosing sphere and texel-snapped center; Z covers
 * only slice corners plus lightDepthPadding. The returned matrix maps depth to
 * WebGPU [0,1] with smaller values closer to the light.
 */
export function fitPerspectiveCascadeToDirectionalLight(
  camera: PerspectiveShadowCamera,
  lightDirection: CascadedShadowVec3,
  config: CascadedShadowFitConfig,
): CascadedShadowFit {
  validateMapSize(config.width, config.height);
  validateDistances(config.nearDistance, config.farDistance);
  if (config.nearDistance < camera.nearDistance || config.farDistance > camera.farDistance) {
    fail('cascade distances must lie within the camera near/far range');
  }
  const depthPadding = config.lightDepthPadding ?? 0;
  if (!Number.isFinite(depthPadding) || depthPadding < 0) fail('lightDepthPadding must be finite and non-negative');

  const cameraBasis = normalizeCamera(camera);
  const direction = normalize(lightDirection, 'lightDirection');
  const referenceUp: CascadedShadowVec3 = Math.abs(direction[1]) > 0.95 ? [1, 0, 0] : [0, 1, 0];
  const lightRight = normalize(cross(direction, referenceUp), 'light-space right');
  const lightUp = normalize(cross(lightRight, direction), 'light-space up');
  const frustumCorners = perspectiveSliceCorners(camera, cameraBasis, config.nearDistance, config.farDistance);

  const halfDepth = (config.farDistance - config.nearDistance) * 0.5;
  const middle = config.nearDistance + halfDepth;
  const radialScale = cameraBasis.tanHalfFov * Math.hypot(1, camera.aspect);
  const rawRadius = Math.max(
    Math.hypot(halfDepth, config.nearDistance * radialScale),
    Math.hypot(halfDepth, config.farDistance * radialScale),
  );
  if (!Number.isFinite(middle) || !Number.isFinite(rawRadius) || !(rawRadius > 0)) fail('perspective slice radius is invalid');
  const radius = Math.ceil(rawRadius * RADIUS_QUANTIZATION) / RADIUS_QUANTIZATION;
  if (!Number.isFinite(radius) || !(radius >= rawRadius)) fail('quantized perspective slice radius overflowed');

  const halfX = radius / (1 - 1 / config.width);
  const halfY = radius / (1 - 1 / config.height);
  const texelWorldSizeX = (2 * halfX) / config.width;
  const texelWorldSizeY = (2 * halfY) / config.height;
  requirePositiveFinite(texelWorldSizeX, 'horizontal shadow texel size');
  requirePositiveFinite(texelWorldSizeY, 'vertical shadow texel size');

  const frustumCenter = addScaled(cameraBasis.position, cameraBasis.forward, middle);
  const centerLightX = dot(lightRight, frustumCenter);
  const centerLightY = dot(lightUp, frustumCenter);
  const snappedCenterX = snap(centerLightX, texelWorldSizeX);
  const snappedCenterY = snap(centerLightY, texelWorldSizeY);

  let minDepth = Number.POSITIVE_INFINITY;
  let maxDepth = Number.NEGATIVE_INFINITY;
  for (const corner of frustumCorners) {
    const depth = dot(direction, corner);
    if (!Number.isFinite(depth)) fail('light-space depth coordinate overflowed');
    minDepth = Math.min(minDepth, depth);
    maxDepth = Math.max(maxDepth, depth);
  }
  minDepth -= depthPadding;
  maxDepth += depthPadding;
  if (!Number.isFinite(minDepth) || !Number.isFinite(maxDepth) || !(maxDepth > minDepth)) {
    fail('light-space depth bounds are degenerate or overflowed');
  }

  const lightSpaceBounds: CascadedShadowBounds = {
    minX: snappedCenterX - halfX, maxX: snappedCenterX + halfX,
    minY: snappedCenterY - halfY, maxY: snappedCenterY + halfY,
    minDepth, maxDepth,
  };
  if (!Object.values(lightSpaceBounds).every(Number.isFinite)) fail('light-space bounds are not finite');
  const lightViewProjection = makeWorldToClip(lightRight, lightUp, direction, lightSpaceBounds);
  return {
    nearDistance: config.nearDistance,
    farDistance: config.farDistance,
    shadowWidth: config.width,
    shadowHeight: config.height,
    radius,
    snappedCenterX,
    snappedCenterY,
    texelWorldSizeX,
    texelWorldSizeY,
    lightRight,
    lightUp,
    lightDirection: direction,
    frustumCorners,
    lightSpaceBounds,
    lightViewProjection,
  };
}
