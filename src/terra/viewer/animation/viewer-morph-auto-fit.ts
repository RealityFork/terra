import type { ViewerMorphAabb } from './viewer-morph-bounds.ts';
import type {
  ViewerMorphBoundsControllerResult,
  ViewerMorphBoundsFrameInput,
} from './viewer-morph-bounds-controller.ts';

export interface ViewerMorphAutoFitSnapshot {
  /** Copy of the world AABB used for this explicit fit request. */
  readonly bounds: ViewerMorphAabb;
  readonly center: Float64Array;
  readonly radius: number;
  /** Incremented only when requestFit() successfully commits a new fit. */
  readonly revision: number;
}

export interface ViewerMorphAutoFitRequest {
  readonly applied: boolean;
  /** Last valid fit, retained unchanged when current bounds are unavailable. */
  readonly fit: ViewerMorphAutoFitSnapshot;
  readonly reason: string | undefined;
}

export interface ViewerMorphAutoFitFrameState {
  /** Current-frame aggregate, potentially infinite when failOpen is true. */
  readonly bounds: ViewerMorphAabb;
  readonly failOpen: boolean;
  readonly reason: string | undefined;
}

export interface ViewerMorphBoundsControllerLike {
  update(inputs: readonly ViewerMorphBoundsFrameInput[]): ViewerMorphBoundsControllerResult;
}

export interface ViewerMorphAutoFitOptions {
  /** Extra camera framing margin; default matches the viewer's current 5% margin. */
  readonly padding?: number;
  /** Minimum camera fit sphere radius for degenerate point/line bounds. */
  readonly minimumRadius?: number;
}

function isValidAabb(value: unknown): value is ViewerMorphAabb {
  if (value === null || typeof value !== 'object') return false;
  const bounds = value as ViewerMorphAabb;
  if (!(bounds.min instanceof Float64Array) || !(bounds.max instanceof Float64Array) ||
      bounds.min.length !== 3 || bounds.max.length !== 3) return false;
  for (let axis = 0; axis < 3; axis += 1) {
    const min = bounds.min[axis]!;
    const max = bounds.max[axis]!;
    if (!Number.isFinite(min) || !Number.isFinite(max) || min > max ||
        !Number.isFinite(Math.fround(min)) || !Number.isFinite(Math.fround(max))) return false;
  }
  return true;
}

function copyBounds(source: ViewerMorphAabb): ViewerMorphAabb {
  return Object.freeze({
    min: new Float64Array(source.min),
    max: new Float64Array(source.max),
  });
}

const float32Rounder = new DataView(new ArrayBuffer(4));

function roundUpFloat32(value: number): number {
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) return rounded;
  if (rounded >= value) return rounded;
  float32Rounder.setFloat32(0, rounded, true);
  const bits = float32Rounder.getUint32(0, true);
  if (bits === 0x7f7fffff) return Infinity;
  float32Rounder.setUint32(0, bits + 1, true);
  return float32Rounder.getFloat32(0, true);
}

function makeFit(
  bounds: ViewerMorphAabb,
  padding: number,
  minimumRadius: number,
  revision: number,
): ViewerMorphAutoFitSnapshot {
  if (!isValidAabb(bounds)) throw new Error('fit bounds must be a finite, ordered Float32-representable AABB');
  const center = new Float64Array(3);
  const halfExtent = new Float64Array(3);
  for (let axis = 0; axis < 3; axis += 1) {
    const min = bounds.min[axis]!;
    const max = bounds.max[axis]!;
    const midpoint = min * 0.5 + max * 0.5;
    center[axis] = Math.fround(midpoint);
    // The camera ultimately consumes Float32 transforms. Measure each extent
    // from the rounded center so its quantization cannot exclude an AABB corner.
    halfExtent[axis] = Math.max(Math.abs(max - center[axis]!), Math.abs(center[axis]! - min));
  }
  const rawRadius = Math.hypot(halfExtent[0]!, halfExtent[1]!, halfExtent[2]!);
  const radius = roundUpFloat32(Math.max(rawRadius * padding, minimumRadius));
  if (![...center, rawRadius, radius].every((value) =>
    Number.isFinite(value) && Number.isFinite(Math.fround(value)))) {
    throw new Error('fit sphere exceeds finite Float32 camera range');
  }
  return Object.freeze({
    bounds: copyBounds(bounds),
    center,
    radius,
    revision,
  });
}

/**
 * Explicit morph-aware camera framing adapter.
 *
 * update() refreshes current morph bounds only; it never changes the camera fit.
 * Call requestFit() after update() from a reset button or another explicit
 * user action. If current bounds are missing, unbounded, malformed, or too large
 * for Float32 camera uniforms, requestFit() keeps the previous valid fit and
 * reports applied=false. This avoids per-frame camera jumps during animation.
 * The supplied initial AABB is retained as the fail-open fit until a valid
 * explicit request succeeds.
 */
export function createViewerMorphAutoFitController(
  boundsController: ViewerMorphBoundsControllerLike,
  initialBounds: ViewerMorphAabb,
  options: ViewerMorphAutoFitOptions = {},
): {
  readonly frame: ViewerMorphAutoFitFrameState;
  readonly fit: ViewerMorphAutoFitSnapshot;
  update(inputs: readonly ViewerMorphBoundsFrameInput[]): ViewerMorphAutoFitFrameState;
  requestFit(): ViewerMorphAutoFitRequest;
} {
  if (boundsController === null || typeof boundsController !== 'object' ||
      typeof boundsController.update !== 'function') {
    throw new Error('boundsController must provide update(inputs)');
  }
  if (options === null || typeof options !== 'object') throw new Error('options must be an object');
  const padding = options.padding ?? 1.05;
  const minimumRadius = options.minimumRadius ?? 0.001;
  if (!Number.isFinite(padding) || padding < 1 || !Number.isFinite(Math.fround(padding))) {
    throw new Error('padding must be finite Float32 and at least 1');
  }
  if (!Number.isFinite(minimumRadius) || minimumRadius <= 0 ||
      !Number.isFinite(Math.fround(minimumRadius))) {
    throw new Error('minimumRadius must be positive finite Float32');
  }

  const unbounded: ViewerMorphAabb = Object.freeze({
    min: new Float64Array([-Infinity, -Infinity, -Infinity]),
    max: new Float64Array([Infinity, Infinity, Infinity]),
  });
  const frame: ViewerMorphAutoFitFrameState = {
    bounds: unbounded,
    failOpen: true,
    reason: 'No current-frame morph bounds have been updated.',
  };
  let fit = makeFit(initialBounds, padding, minimumRadius, 0);

  const update = (inputs: readonly ViewerMorphBoundsFrameInput[]): ViewerMorphAutoFitFrameState => {
    try {
      const result = boundsController.update(inputs);
      (frame as { bounds: ViewerMorphAabb }).bounds = result.bounds;
      (frame as { failOpen: boolean }).failOpen = result.failOpen;
      (frame as { reason: string | undefined }).reason = result.reason;
    } catch (error) {
      (frame as { bounds: ViewerMorphAabb }).bounds = unbounded;
      (frame as { failOpen: boolean }).failOpen = true;
      (frame as { reason: string | undefined }).reason =
        'Morph bounds update failed: ' + (error instanceof Error ? error.message : String(error));
    }
    return frame;
  };

  const requestFit = (): ViewerMorphAutoFitRequest => {
    if (frame.failOpen) return { applied: false, fit, reason: frame.reason ?? 'Current morph bounds are unavailable.' };
    try {
      const nextFit = makeFit(frame.bounds, padding, minimumRadius, fit.revision + 1);
      fit = nextFit;
      return { applied: true, fit, reason: undefined };
    } catch (error) {
      return {
        applied: false,
        fit,
        reason: 'Current morph bounds cannot frame the camera: ' +
          (error instanceof Error ? error.message : String(error)),
      };
    }
  };

  return {
    frame,
    get fit() { return fit; },
    update,
    requestFit,
  };
}
