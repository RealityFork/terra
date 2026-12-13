import type { ViewerMorphAabb } from './viewer-morph-bounds.ts';
import type { ViewerMorphAutoFitFrameState } from './viewer-morph-auto-fit.ts';

const DEFAULT_MAX_UPDATES_PER_SECOND = 10;
const MAX_UPDATES_PER_SECOND = 60;

export interface ViewerMorphBoundsRefreshSource {
  /** Samples animated weights and transforms, then recomputes target-extrema bounds. */
  updateCurrentFrame(elapsedSeconds?: number): ViewerMorphAutoFitFrameState;
}

export interface ViewerMorphBoundsRefreshOptions {
  /** Maximum sampling frequency; defaults to 10 Hz and is capped at 60 Hz. */
  readonly maxUpdatesPerSecond?: number;
}

export interface ViewerMorphBoundsRefreshResult {
  /** Last sampled box. It is usable for current-frame decisions only if current is true. */
  bounds: ViewerMorphAabb;
  /** Time supplied to the most recent successful sampling attempt. */
  sampledElapsedSeconds: number | undefined;
  /** True only when bounds were refreshed for this call. */
  current: boolean;
  /** True when bounds are unavailable or stale; callers must fail open for culling. */
  failOpen: boolean;
  reason: string | undefined;
  /** Number of source update calls made, including failed samples. */
  updateCount: number;
}

/**
 * Rate-limited current-pose bound sampling for morph animation.
 *
 * The wrapped source already computes bounds from compact per-target extrema;
 * it does not walk all vertices per update. This controller limits weight/world
 * sampling work to maxUpdatesPerSecond. Calls skipped by the rate limit expose
 * the last box for inspection but set current=false and failOpen=true, so stale
 * bounds cannot accidentally cull animated geometry. It never moves the camera;
 * callers may use the existing explicit Reset view/requestFit path to apply a
 * sampled box. A backward time jump (seek/reset) samples immediately.
 *
 * This is a morph-only bounds helper. It does not account for skinning and does
 * not make a stale sample conservative between updates.
 */
export function createViewerMorphBoundsRefreshController(
  source: ViewerMorphBoundsRefreshSource,
  options: ViewerMorphBoundsRefreshOptions = {},
): ViewerMorphBoundsRefreshResult & {
  refresh(elapsedSeconds: number): ViewerMorphBoundsRefreshResult;
} {
  if (source === null || typeof source !== 'object' ||
      typeof source.updateCurrentFrame !== 'function') {
    throw new Error('source must provide updateCurrentFrame(elapsedSeconds)');
  }
  if (options === null || typeof options !== 'object') throw new Error('options must be an object');
  const maxUpdatesPerSecond = options.maxUpdatesPerSecond ?? DEFAULT_MAX_UPDATES_PER_SECOND;
  if (!Number.isFinite(maxUpdatesPerSecond) || maxUpdatesPerSecond <= 0 ||
      maxUpdatesPerSecond > MAX_UPDATES_PER_SECOND) {
    throw new Error('maxUpdatesPerSecond must be finite and in (0, 60]');
  }
  const minimumInterval = 1 / maxUpdatesPerSecond;
  const unavailableBounds: ViewerMorphAabb = Object.freeze({
    min: new Float64Array([-Infinity, -Infinity, -Infinity]),
    max: new Float64Array([Infinity, Infinity, Infinity]),
  });
  const result: ViewerMorphBoundsRefreshResult = {
    bounds: unavailableBounds,
    sampledElapsedSeconds: undefined,
    current: false,
    failOpen: true,
    reason: 'No current morph bounds have been sampled.',
    updateCount: 0,
  };
  let lastAttemptElapsedSeconds: number | undefined;

  const refresh = (elapsedSeconds: number): ViewerMorphBoundsRefreshResult => {
    if (!Number.isFinite(elapsedSeconds) || !Number.isFinite(Math.fround(elapsedSeconds))) {
      result.current = false;
      result.failOpen = true;
      result.reason = 'Elapsed animation time must be finite Float32 seconds.';
      return result;
    }

    const timeMovedBackward = lastAttemptElapsedSeconds !== undefined &&
      elapsedSeconds < lastAttemptElapsedSeconds;
    const due = lastAttemptElapsedSeconds === undefined || timeMovedBackward ||
      elapsedSeconds - lastAttemptElapsedSeconds >= minimumInterval;
    if (!due) {
      result.current = false;
      result.failOpen = true;
      result.reason = 'Morph bounds sample rate limited; the last box is stale.';
      return result;
    }

    lastAttemptElapsedSeconds = elapsedSeconds;
    result.sampledElapsedSeconds = elapsedSeconds;
    result.updateCount += 1;
    try {
      const frame = source.updateCurrentFrame(elapsedSeconds);
      result.bounds = frame.bounds;
      result.current = !frame.failOpen;
      result.failOpen = frame.failOpen;
      result.reason = frame.reason;
    } catch (error) {
      result.bounds = unavailableBounds;
      result.current = false;
      result.failOpen = true;
      result.reason = 'Morph bounds refresh failed: ' +
        (error instanceof Error ? error.message : String(error));
    }
    return result;
  };

  return Object.assign(result, { refresh });
}
