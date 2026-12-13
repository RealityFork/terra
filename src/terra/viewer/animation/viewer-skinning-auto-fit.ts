import type { ViewerSkinningAabb } from './viewer-skinning-bounds.ts';
import type {
  ViewerSkinningBoundsControllerResult,
  ViewerSkinningBoundsFrameInput,
} from './viewer-skinning-bounds-controller.ts';

export interface ViewerSkinningAutoFitSnapshot {
  /** Copy of the world AABB used for this explicit fit request. */
  readonly bounds: ViewerSkinningAabb;
  /** Float32-representable world-space camera target. */
  readonly center: Float64Array;
  /** Float32-representable sphere radius with the configured margin. */
  readonly radius: number;
  /** Incremented only when requestFit() commits a new fit. */
  readonly revision: number;
}

export interface ViewerSkinningAutoFitRequest {
  readonly applied: boolean;
  /** Last valid fit, retained unchanged when current bounds are unavailable. */
  readonly fit: ViewerSkinningAutoFitSnapshot;
  readonly reason: string | undefined;
}

export interface ViewerSkinningAutoFitFrameState {
  /** Current-frame aggregate; infinite extents when failOpen is true. */
  readonly bounds: ViewerSkinningAabb;
  readonly failOpen: boolean;
  readonly reason: string | undefined;
}

export interface ViewerSkinningBoundsControllerLike {
  update(inputs: readonly ViewerSkinningBoundsFrameInput[]): ViewerSkinningBoundsControllerResult;
}

export interface ViewerSkinningAutoFitOptions {
  /** Extra camera framing margin; default 1.05. */
  readonly padding?: number;
  /** Minimum fit radius for degenerate point/line bounds; default 0.001. */
  readonly minimumRadius?: number;
}

function isValidAabb(value: unknown): value is ViewerSkinningAabb {
  if (value === null || typeof value !== 'object') return false;
  const bounds = value as ViewerSkinningAabb;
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

function copyBounds(source: ViewerSkinningAabb): ViewerSkinningAabb {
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
  bounds: ViewerSkinningAabb,
  padding: number,
  minimumRadius: number,
  revision: number,
): ViewerSkinningAutoFitSnapshot {
  if (!isValidAabb(bounds)) throw new Error('fit bounds must be a finite, ordered Float32-representable AABB');
  const center = new Float64Array(3);
  const halfExtent = new Float64Array(3);
  for (let axis = 0; axis < 3; axis += 1) {
    const min = bounds.min[axis]!;
    const max = bounds.max[axis]!;
    center[axis] = Math.fround(min * 0.5 + max * 0.5);
    // The camera consumes Float32 transforms; measure from the rounded center
    // so center quantization cannot exclude an AABB corner.
    halfExtent[axis] = Math.max(Math.abs(max - center[axis]!), Math.abs(center[axis]! - min));
  }
  const rawRadius = Math.hypot(halfExtent[0]!, halfExtent[1]!, halfExtent[2]!);
  const radius = roundUpFloat32(Math.max(rawRadius * padding, minimumRadius));
  for (let axis = 0; axis < 3; axis += 1) {
    if (!Number.isFinite(center[axis]) || !Number.isFinite(Math.fround(center[axis]!))) {
      throw new Error('fit center exceeds finite Float32 camera range');
    }
  }
  if (!Number.isFinite(radius) || !Number.isFinite(Math.fround(radius))) {
    throw new Error('fit sphere exceeds finite Float32 camera range');
  }
  return Object.freeze({ bounds: copyBounds(bounds), center, radius, revision });
}

/**
 * Explicit camera-framing adapter for the per-instance skin bounds controller.
 * update() refreshes pose bounds but never changes camera framing. Call
 * requestFit() from reset or another explicit user action. Failed, unbounded,
 * malformed, or Float32-out-of-range current bounds retain the previous valid
 * fit and return applied=false. The initial AABB is the fail-open fit.
 */
export function createViewerSkinningAutoFitController(
  boundsController: ViewerSkinningBoundsControllerLike,
  initialBounds: ViewerSkinningAabb,
  options: ViewerSkinningAutoFitOptions = {},
): {
  readonly frame: ViewerSkinningAutoFitFrameState;
  readonly fit: ViewerSkinningAutoFitSnapshot;
  update(inputs: readonly ViewerSkinningBoundsFrameInput[]): ViewerSkinningAutoFitFrameState;
  requestFit(): ViewerSkinningAutoFitRequest;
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

  const unbounded: ViewerSkinningAabb = Object.freeze({
    min: new Float64Array([-Infinity, -Infinity, -Infinity]),
    max: new Float64Array([Infinity, Infinity, Infinity]),
  });
  const frame: ViewerSkinningAutoFitFrameState = {
    bounds: unbounded,
    failOpen: true,
    reason: 'No current-frame skin bounds have been updated.',
  };
  let fit = makeFit(initialBounds, padding, minimumRadius, 0);

  const update = (inputs: readonly ViewerSkinningBoundsFrameInput[]): ViewerSkinningAutoFitFrameState => {
    try {
      const result = boundsController.update(inputs);
      (frame as { bounds: ViewerSkinningAabb }).bounds = result.bounds;
      (frame as { failOpen: boolean }).failOpen = result.failOpen;
      (frame as { reason: string | undefined }).reason = result.reason;
    } catch (error) {
      (frame as { bounds: ViewerSkinningAabb }).bounds = unbounded;
      (frame as { failOpen: boolean }).failOpen = true;
      (frame as { reason: string | undefined }).reason =
        'Skin bounds update failed: ' + (error instanceof Error ? error.message : String(error));
    }
    return frame;
  };

  const requestFit = (): ViewerSkinningAutoFitRequest => {
    if (frame.failOpen) {
      return { applied: false, fit, reason: frame.reason ?? 'Current skin bounds are unavailable.' };
    }
    try {
      fit = makeFit(frame.bounds, padding, minimumRadius, fit.revision + 1);
      return { applied: true, fit, reason: undefined };
    } catch (error) {
      return {
        applied: false,
        fit,
        reason: 'Current skin bounds cannot frame the camera: ' +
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
