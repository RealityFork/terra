import {
  PerInstancePositionLodSelector,
  type LocalBoundingSphere,
  type PerInstancePositionLodResult,
} from './instance-position-lod.ts';
import type { PreparedPositionLodSet } from './mesh-lod-preparation.ts';
import type { PerspectiveLodCamera } from './lod.ts';

export const INSTANCE_LOD_HYSTERESIS_LIMITS = Object.freeze({
  maxLevels: 32,
  maxPixelTolerance: 16_384,
  maxHysteresisPixels: 64,
  maxViewportDimension: 32_768,
});

export class InstanceLodHysteresisError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InstanceLodHysteresisError';
  }
}

export type InstanceLodHysteresisResetReason =
  | 'initial'
  | 'prepared-set'
  | 'scene'
  | 'camera'
  | 'viewport'
  | 'projection';

export interface InstanceLodHysteresisContext {
  /** Replace this identity when the owning scene changes. */
  readonly sceneIdentity: object;
  /** Replace this identity when the camera object changes. */
  readonly cameraIdentity: object;
  /** Increment for a camera cut, teleport, or other discontinuous camera change. */
  readonly cameraDiscontinuityGeneration: number;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
}

export interface InstanceLodHysteresisOptions {
  /** Hard upper bound for accepted conservative screen-space error. */
  readonly pixelTolerance: number;
  /**
   * Coarsening requires the next level to be at least this many pixels below
   * pixelTolerance. Refinement happens as soon as the current level exceeds
   * pixelTolerance. Must be smaller than pixelTolerance and at most 64 px.
   */
  readonly hysteresisPixels: number;
}

export interface InstanceLodHysteresisResult extends PerInstancePositionLodResult {
  readonly resetReason: InstanceLodHysteresisResetReason | null;
}

interface Snapshot {
  readonly prepared: PreparedPositionLodSet;
  readonly sceneIdentity: object;
  readonly cameraIdentity: object;
  readonly cameraDiscontinuityGeneration: number;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  readonly verticalFovRadians: number;
  readonly nearPlane: number;
}

function fail(message: string): never {
  throw new InstanceLodHysteresisError(message);
}

function identity(value: unknown, label: string): asserts value is object {
  if (value === null || (typeof value !== 'object' && typeof value !== 'function')) {
    fail(label + ' must be an object identity');
  }
}

function validateInput(
  prepared: PreparedPositionLodSet,
  camera: Omit<PerspectiveLodCamera, 'conservativeMaxStretch'>,
  context: InstanceLodHysteresisContext,
  options: InstanceLodHysteresisOptions,
): void {
  if (prepared === null || typeof prepared !== 'object' || !Array.isArray(prepared.levels) ||
      !Array.isArray(prepared.lodSet?.levels) || prepared.levels.length < 1 ||
      prepared.levels.length > INSTANCE_LOD_HYSTERESIS_LIMITS.maxLevels ||
      prepared.lodSet.levels.length !== prepared.levels.length) {
    fail('prepared LOD set must contain 1 to ' + INSTANCE_LOD_HYSTERESIS_LIMITS.maxLevels + ' matching levels');
  }
  identity(context?.sceneIdentity, 'sceneIdentity');
  identity(context?.cameraIdentity, 'cameraIdentity');
  if (!Number.isSafeInteger(context.cameraDiscontinuityGeneration) || context.cameraDiscontinuityGeneration < 0) {
    fail('cameraDiscontinuityGeneration must be a nonnegative safe integer');
  }
  for (const [value, name] of [
    [context.viewportWidth, 'viewportWidth'],
    [context.viewportHeight, 'viewportHeight'],
  ] as const) {
    if (!Number.isSafeInteger(value) || value <= 0 || value > INSTANCE_LOD_HYSTERESIS_LIMITS.maxViewportDimension) {
      fail(name + ' must be a positive bounded integer');
    }
  }
  if (camera === null || typeof camera !== 'object' ||
      !Number.isFinite(camera.verticalFovRadians) || camera.verticalFovRadians <= 0 || camera.verticalFovRadians >= Math.PI ||
      !Number.isFinite(camera.nearPlane) || camera.nearPlane <= 0 ||
      camera.viewportHeightPixels !== context.viewportHeight) {
    fail('camera projection must be finite and match the current viewport height');
  }
  if (options === null || typeof options !== 'object' ||
      !Number.isFinite(options.pixelTolerance) || options.pixelTolerance < 0 ||
      options.pixelTolerance > INSTANCE_LOD_HYSTERESIS_LIMITS.maxPixelTolerance ||
      !Number.isFinite(options.hysteresisPixels) || options.hysteresisPixels < 0 ||
      options.hysteresisPixels > INSTANCE_LOD_HYSTERESIS_LIMITS.maxHysteresisPixels ||
      (options.hysteresisPixels !== 0 && options.hysteresisPixels >= options.pixelTolerance)) {
    fail('pixelTolerance and hysteresisPixels are outside the bounded hysteresis contract');
  }
}

function resetReason(snapshot: Snapshot | undefined,
  prepared: PreparedPositionLodSet,
  camera: Omit<PerspectiveLodCamera, 'conservativeMaxStretch'>,
  context: InstanceLodHysteresisContext): InstanceLodHysteresisResetReason | null {
  if (snapshot === undefined) return 'initial';
  if (snapshot.prepared !== prepared) return 'prepared-set';
  if (snapshot.sceneIdentity !== context.sceneIdentity) return 'scene';
  if (snapshot.cameraIdentity !== context.cameraIdentity ||
      snapshot.cameraDiscontinuityGeneration !== context.cameraDiscontinuityGeneration) return 'camera';
  if (snapshot.viewportWidth !== context.viewportWidth || snapshot.viewportHeight !== context.viewportHeight) {
    return 'viewport';
  }
  if (!Object.is(snapshot.verticalFovRadians, camera.verticalFovRadians) ||
      !Object.is(snapshot.nearPlane, camera.nearPlane)) return 'projection';
  return null;
}

/**
 * Per-instance LOD hysteresis with an explicit bounded pixel band.
 *
 * The underlying selector only accepts a level when its conservative projected
 * error is <= pixelTolerance. The band delays coarse entry to
 * pixelTolerance-hysteresisPixels; it never relaxes the hard error limit.
 * Supply a new cameraDiscontinuityGeneration on cuts/teleports. Ordinary smooth
 * camera motion is allowed to retain hysteresis state.
 */
export class InstanceLodHysteresisSelector {
  private readonly selector = new PerInstancePositionLodSelector();
  private snapshot: Snapshot | undefined;

  select(
    prepared: PreparedPositionLodSet,
    localSphere: LocalBoundingSphere,
    modelViewMatrix: ArrayLike<number>,
    camera: Omit<PerspectiveLodCamera, 'conservativeMaxStretch'>,
    context: InstanceLodHysteresisContext,
    options: InstanceLodHysteresisOptions,
  ): InstanceLodHysteresisResult {
    try {
      validateInput(prepared, camera, context, options);
      const reason = resetReason(this.snapshot, prepared, camera, context);
      if (reason !== null) this.selector.reset();
      const enteringTolerance = reason === null
        ? options.pixelTolerance
        : options.pixelTolerance - options.hysteresisPixels;
      const selected = this.selector.select(prepared, localSphere, modelViewMatrix, camera, {
        pixelTolerance: enteringTolerance,
        hysteresisPixels: reason === null ? options.hysteresisPixels : 0,
      });
      const selection = enteringTolerance === options.pixelTolerance
        ? selected.selection
        : Object.freeze({ ...selected.selection, pixelTolerance: options.pixelTolerance });
      this.snapshot = Object.freeze({
        prepared,
        sceneIdentity: context.sceneIdentity,
        cameraIdentity: context.cameraIdentity,
        cameraDiscontinuityGeneration: context.cameraDiscontinuityGeneration,
        viewportWidth: context.viewportWidth,
        viewportHeight: context.viewportHeight,
        verticalFovRadians: camera.verticalFovRadians,
        nearPlane: camera.nearPlane,
      });
      return Object.freeze({ ...selected, selection, resetReason: reason });
    } catch (error) {
      this.selector.reset();
      this.snapshot = undefined;
      throw error;
    }
  }

  reset(): void {
    this.selector.reset();
    this.snapshot = undefined;
  }
}
