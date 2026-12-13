/**
 * Select among caller-supplied mesh LODs using a conservative perspective
 * screen-space displacement bound. The guarantee requires each errorBound to
 * be a caller-supplied maximum displacement between corresponding source and
 * LOD surface points, and the camera-space sphere to enclose the source surface.
 * Average or heuristic errors do not provide this guarantee. This module never
 * creates or simplifies a mesh: levels and their bounds come from the caller.
 */

export type LodErrorSpace = 'world' | 'object';

export interface MeshLodLevel {
  /** Caller-provided max displacement between corresponding source/LOD points; not measured here. */
  readonly errorBound: number;
  /** Number of triangles represented by this level. */
  readonly triangleCount: number;
}

export interface MeshLodSet {
  /** All error bounds in this set use the same coordinate space. */
  readonly errorSpace: LodErrorSpace;
  /** First entry is the source mesh, with errorBound=0; later entries get coarser. */
  readonly levels: readonly MeshLodLevel[];
}

export interface LodBoundingSphere {
  /** Center of a sphere enclosing the source surface, expressed in camera coordinates. */
  readonly centerX: number;
  readonly centerY: number;
  readonly centerDepth: number;
  readonly radius: number;
}

export interface PerspectiveLodCamera {
  /** Vertical field of view, in radians. */
  readonly verticalFovRadians: number;
  readonly viewportHeightPixels: number;
  readonly nearPlane: number;
  /** Required for object-space error; a conservative max singular-value bound for the world transform. */
  readonly conservativeMaxStretch?: number;
}

export interface MeshLodSelectionOptions {
  /** Maximum accepted screen-space displacement, in pixels. */
  readonly pixelTolerance: number;
  /** Previous level index, if any. Feed the returned levelIndex back on the next selection. */
  readonly previousLevelIndex?: number;
  /** Optional pixel band for delayed coarse transitions. Must be less than pixelTolerance. */
  readonly hysteresisPixels?: number;
}

export interface MeshLodSelection {
  readonly levelIndex: number;
  readonly triangleCount: number;
  readonly errorSpace: LodErrorSpace;
  /** The original caller-provided bound for the selected level. */
  readonly suppliedErrorBound: number;
  /** The supplied error bound converted to world units. */
  readonly worldSpaceErrorBound: number;
  /** Conservative screen-space displacement bound at this view, in pixels. */
  readonly screenSpaceErrorBound: number;
  readonly pixelTolerance: number;
  /** False when the entire expanded bounding sphere is before the near plane. */
  readonly visible: boolean;
  /** True when any coarser candidate reaches across the near plane and has an unbounded projection. */
  readonly nearPlaneUnbounded: boolean;
}

export class LodSelectionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'LodSelectionError';
  }
}

interface ValidatedLodSet {
  errorSpace: LodErrorSpace;
  levels: Array<{ errorBound: number; triangleCount: number }>;
}

function finiteNonNegative(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new LodSelectionError(`${label} must be a finite non-negative number`);
  }
  return value;
}

function positiveFinite(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new LodSelectionError(`${label} must be a finite positive number`);
  }
  return value;
}

function validateLodSet(value: MeshLodSet): ValidatedLodSet {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new LodSelectionError('LOD set must be an object');
  }
  if (value.errorSpace !== 'world' && value.errorSpace !== 'object') {
    throw new LodSelectionError('LOD errorSpace must be world or object');
  }
  if (!Array.isArray(value.levels) || value.levels.length === 0) {
    throw new LodSelectionError('LOD levels must be a non-empty array');
  }
  const levels = value.levels.map((level, index) => {
    if (level === null || typeof level !== 'object' || Array.isArray(level)) {
      throw new LodSelectionError(`LOD level ${index} must be an object`);
    }
    const errorBound = finiteNonNegative(level.errorBound, `LOD level ${index} errorBound`);
    const triangleCount = level.triangleCount;
    if (!Number.isSafeInteger(triangleCount) || triangleCount < 1) {
      throw new LodSelectionError(`LOD level ${index} triangleCount must be a positive safe integer`);
    }
    return { errorBound, triangleCount };
  });
  if (levels[0]!.errorBound !== 0) {
    throw new LodSelectionError('LOD level 0 is the source mesh and must have errorBound 0');
  }
  for (let index = 1; index < levels.length; index += 1) {
    if (levels[index]!.errorBound < levels[index - 1]!.errorBound) {
      throw new LodSelectionError('LOD error bounds must be monotonic non-decreasing from fine to coarse');
    }
    if (levels[index]!.triangleCount >= levels[index - 1]!.triangleCount) {
      throw new LodSelectionError('LOD triangle counts must strictly decrease from fine to coarse');
    }
  }
  return { errorSpace: value.errorSpace, levels };
}

function validateSphere(value: LodBoundingSphere): LodBoundingSphere {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new LodSelectionError('bounding sphere must be an object');
  }
  const centerX = value.centerX;
  const centerY = value.centerY;
  const centerDepth = value.centerDepth;
  const radius = value.radius;
  for (const [number, label] of [
    [centerX, 'sphere.centerX'],
    [centerY, 'sphere.centerY'],
    [centerDepth, 'sphere.centerDepth'],
  ] as const) {
    if (typeof number !== 'number' || !Number.isFinite(number)) {
      throw new LodSelectionError(`${label} must be finite`);
    }
  }
  finiteNonNegative(radius, 'sphere.radius');
  return { centerX, centerY, centerDepth, radius };
}

function validateCamera(value: PerspectiveLodCamera, errorSpace: LodErrorSpace): PerspectiveLodCamera {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new LodSelectionError('perspective camera must be an object');
  }
  if (typeof value.verticalFovRadians !== 'number' || !Number.isFinite(value.verticalFovRadians) ||
      value.verticalFovRadians <= 0 || value.verticalFovRadians >= Math.PI) {
    throw new LodSelectionError('verticalFovRadians must be finite and between 0 and PI');
  }
  positiveFinite(value.viewportHeightPixels, 'viewportHeightPixels');
  positiveFinite(value.nearPlane, 'nearPlane');
  if (errorSpace === 'object') {
    finiteNonNegative(value.conservativeMaxStretch, 'conservativeMaxStretch');
  }
  return value;
}

function screenErrorBound(
  worldError: number,
  sphere: LodBoundingSphere,
  camera: PerspectiveLodCamera,
): { pixels: number; visible: boolean; nearPlaneUnbounded: boolean } {
  const near = camera.nearPlane;

  // Any source or LOD point is within this expanded sphere, given the caller's
  // displacement bound. Visibility must use this level-specific sphere too.
  const expandedRadius = sphere.radius + worldError;
  const farthestDepth = sphere.centerDepth + expandedRadius;
  if (farthestDepth <= near) {
    return { pixels: 0, visible: false, nearPlaneUnbounded: false };
  }
  if (worldError === 0) {
    return { pixels: 0, visible: true, nearPlaneUnbounded: false };
  }

  // If any point in the displacement neighborhood reaches the near plane,
  // finite perspective projection bounds do not exist; report infinity.
  const nearestDepth = sphere.centerDepth - expandedRadius;
  if (nearestDepth <= near) {
    return { pixels: Infinity, visible: true, nearPlaneUnbounded: true };
  }

  // For perspective projection u=f*x/z, v=f*y/z, the screen-space Jacobian's
  // operator norm is f*sqrt(z²+x²+y²)/z². Bound every coordinate over the
  // expanded sphere and integrate that derivative along any displacement <= e.
  // This covers camera-space off-axis offsets and depth change conservatively.
  const farthestX = Math.abs(sphere.centerX) + expandedRadius;
  const farthestY = Math.abs(sphere.centerY) + expandedRadius;
  const focalPixels = camera.viewportHeightPixels / (2 * Math.tan(camera.verticalFovRadians / 2));
  const pixels =
    focalPixels * worldError *
    Math.sqrt(farthestDepth * farthestDepth + farthestX * farthestX + farthestY * farthestY) /
    (nearestDepth * nearestDepth);
  return { pixels, visible: true, nearPlaneUnbounded: false };
}

/**
 * Select the coarsest supplied level whose conservative pixel error does not
 * exceed pixelTolerance. For object-space bounds, conservativeMaxStretch scales
 * them into world units. It must be a caller-provided upper bound on transform stretch.
 */
export function selectMeshLod(
  lodSetValue: MeshLodSet,
  sphereValue: LodBoundingSphere,
  cameraValue: PerspectiveLodCamera,
  optionsValue: MeshLodSelectionOptions,
): MeshLodSelection {
  const lodSet = validateLodSet(lodSetValue);
  const sphere = validateSphere(sphereValue);
  const camera = validateCamera(cameraValue, lodSet.errorSpace);
  if (optionsValue === null || typeof optionsValue !== 'object' || Array.isArray(optionsValue)) {
    throw new LodSelectionError('selection options must be an object');
  }
  const pixelTolerance = finiteNonNegative(optionsValue.pixelTolerance, 'pixelTolerance');
  const hysteresisPixels = finiteNonNegative(optionsValue.hysteresisPixels ?? 0, 'hysteresisPixels');
  if (hysteresisPixels >= pixelTolerance && hysteresisPixels !== 0) {
    throw new LodSelectionError('hysteresisPixels must be less than pixelTolerance');
  }
  const previous = optionsValue.previousLevelIndex;
  if (previous !== undefined && (!Number.isSafeInteger(previous) || previous < 0 || previous >= lodSet.levels.length)) {
    throw new LodSelectionError('previousLevelIndex must reference an existing LOD level');
  }

  const worldErrors = lodSet.levels.map((level, index) => {
    if (lodSet.errorSpace === 'world') return level.errorBound;
    const stretched = level.errorBound * camera.conservativeMaxStretch!;
    if (!Number.isFinite(stretched)) {
      if (level.errorBound === 0) return 0;
      return Infinity;
    }
    return stretched;
  });
  const projections = worldErrors.map((error) => screenErrorBound(error, sphere, camera));
  if (projections[0]!.pixels !== 0) {
    throw new LodSelectionError('source LOD must project with zero error');
  }

  // Hysteresis delays moving from a finer level to a coarser one while staying
  // within the caller's pixelTolerance. It never permits a bound over tolerance.
  const entryTolerance = previous !== undefined && previous < lodSet.levels.length - 1
    ? pixelTolerance - hysteresisPixels
    : pixelTolerance;
  let selected = 0;
  for (let index = 1; index < projections.length; index += 1) {
    if (projections[index]!.pixels <= entryTolerance) selected = index;
    else break;
  }
  if (previous !== undefined && previous > selected && projections[previous]!.pixels <= pixelTolerance) {
    selected = previous;
  }

  const level = lodSet.levels[selected]!;
  const projection = projections[selected]!;
  return {
    levelIndex: selected,
    triangleCount: level.triangleCount,
    errorSpace: lodSet.errorSpace,
    suppliedErrorBound: level.errorBound,
    worldSpaceErrorBound: worldErrors[selected]!,
    screenSpaceErrorBound: projection.pixels,
    pixelTolerance,
    visible: projection.visible,
    nearPlaneUnbounded: projections.some((candidate, index) => index > 0 && candidate.nearPlaneUnbounded),
  };
}
