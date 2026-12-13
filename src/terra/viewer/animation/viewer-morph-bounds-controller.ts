import type { ViewerMorphAabb, ViewerMorphBoundsUpdater } from './viewer-morph-bounds.ts';

export interface ViewerMorphBoundsControllerEntry {
  readonly id: string | number;
  readonly updater: ViewerMorphBoundsUpdater;
}

export interface ViewerMorphBoundsFrameInput {
  readonly weights: Float32Array;
  readonly meshWorldMatrix: ArrayLike<number>;
}

export interface ViewerMorphBoundsControllerInstance {
  readonly id: string | number;
  /** Current-frame world box, or infinite extents when input/update failed. */
  bounds: ViewerMorphAabb;
  /** True means callers must retain visibility and avoid bounds-based culling. */
  unbounded: boolean;
  /** Present only while this instance has missing/invalid current-frame bounds. */
  error: string | undefined;
}

export interface ViewerMorphBoundsControllerResult {
  readonly instances: readonly ViewerMorphBoundsControllerInstance[];
  /** Union for auto-fit; infinite extents when any current instance is unbounded. */
  readonly bounds: ViewerMorphAabb;
  /** When true, skip culling and keep the last valid auto-fit. */
  failOpen: boolean;
  reason: string | undefined;
}

function makeUnboundedAabb(): ViewerMorphAabb {
  return Object.freeze({
    min: new Float64Array([-Infinity, -Infinity, -Infinity]),
    max: new Float64Array([Infinity, Infinity, Infinity]),
  });
}

function setUnboundedAabb(bounds: ViewerMorphAabb): void {
  bounds.min.fill(-Infinity);
  bounds.max.fill(Infinity);
}

function copyAabb(destination: ViewerMorphAabb, source: ViewerMorphAabb): void {
  for (let axis = 0; axis < 3; axis += 1) {
    destination.min[axis] = source.min[axis]!;
    destination.max[axis] = source.max[axis]!;
  }
}

function isFiniteAabb(bounds: ViewerMorphAabb): boolean {
  if (bounds === null || typeof bounds !== 'object' ||
      !(bounds.min instanceof Float64Array) || !(bounds.max instanceof Float64Array) ||
      bounds.min.length !== 3 || bounds.max.length !== 3) return false;
  for (let axis = 0; axis < 3; axis += 1) {
    if (!Number.isFinite(bounds.min[axis]) || !Number.isFinite(bounds.max[axis]) ||
        bounds.min[axis]! > bounds.max[axis]!) return false;
  }
  return true;
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Scene-level per-instance adapter for morph-only dynamic bounds. Every update
 * requires one weights/world-matrix pair per entry. Missing or failed current
 * frame data becomes an infinite instance box; the aggregate is infinite and
 * failOpen is true until every instance updates successfully. No prior frame's
 * box is reused for a missing instance. Recreate this controller when the scene
 * or instance mapping changes. This does not combine morphing with skinning.
 */
export function createViewerMorphBoundsController(
  entries: readonly ViewerMorphBoundsControllerEntry[],
): ViewerMorphBoundsControllerResult & {
  update(inputs: readonly ViewerMorphBoundsFrameInput[]): ViewerMorphBoundsControllerResult;
} {
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new Error('entries must contain at least one morph instance');
  }
  const ids = new Set<string | number>();
  for (const entry of entries) {
    if (entry === null || typeof entry !== 'object' ||
        (typeof entry.id !== 'string' && typeof entry.id !== 'number') ||
        (typeof entry.id === 'number' && !Number.isFinite(entry.id))) {
      throw new Error('each entry must have a finite string or numeric id');
    }
    if (ids.has(entry.id)) throw new Error('duplicate morph instance id ' + String(entry.id));
    if (entry.updater === null || typeof entry.updater !== 'object' ||
        typeof entry.updater.update !== 'function') {
      throw new Error('entry ' + String(entry.id) + ' must provide a morph bounds updater');
    }
    ids.add(entry.id);
  }

  // Keep the instance-to-updater mapping stable if the caller later mutates
  // the array used to construct this controller.
  const stableEntries = entries.map((entry) => ({ id: entry.id, updater: entry.updater }));

  const aggregate: ViewerMorphAabb = Object.freeze({
    min: new Float64Array([-Infinity, -Infinity, -Infinity]),
    max: new Float64Array([Infinity, Infinity, Infinity]),
  });
  const records: ViewerMorphBoundsControllerInstance[] = stableEntries.map((entry) => ({
    id: entry.id,
    bounds: makeUnboundedAabb(),
    unbounded: true,
    error: 'No current-frame morph bounds have been updated yet.',
  }));
  const result: ViewerMorphBoundsControllerResult = {
    instances: records,
    bounds: aggregate,
    failOpen: true,
    reason: 'No current-frame morph bounds have been updated yet.',
  };

  const failAllOpen = (reason: string): ViewerMorphBoundsControllerResult => {
    for (const record of records) {
      setUnboundedAabb(record.bounds);
      record.unbounded = true;
      record.error = reason;
    }
    aggregate.min.fill(-Infinity);
    aggregate.max.fill(Infinity);
    result.failOpen = true;
    result.reason = reason;
    return result;
  };

  const failAggregateOpen = (reason: string): ViewerMorphBoundsControllerResult => {
    aggregate.min.fill(-Infinity);
    aggregate.max.fill(Infinity);
    result.failOpen = true;
    result.reason = reason;
    return result;
  };

  const update = (inputs: readonly ViewerMorphBoundsFrameInput[]): ViewerMorphBoundsControllerResult => {
    if (!Array.isArray(inputs) || inputs.length !== stableEntries.length) {
      return failAllOpen('Expected ' + stableEntries.length + ' morph bound inputs, got ' +
        (Array.isArray(inputs) ? inputs.length : 'non-array') + '.');
    }

    let failed = false;
    let firstFailure: string | undefined;
    for (let index = 0; index < stableEntries.length; index += 1) {
      const input = inputs[index];
      const record = records[index]!;
      if (input === undefined || input === null ||
          input.weights === undefined || input.meshWorldMatrix === undefined) {
        const message = 'Missing current-frame morph data for instance ' + String(record.id) + '.';
        setUnboundedAabb(record.bounds);
        record.unbounded = true;
        record.error = message;
        failed = true;
        firstFailure ??= message;
        continue;
      }
      try {
        const bounds = stableEntries[index]!.updater.update(input.weights, input.meshWorldMatrix).world;
        if (!isFiniteAabb(bounds)) throw new Error('bounds updater returned a non-finite or inverted world AABB');
        copyAabb(record.bounds, bounds);
        record.unbounded = false;
        record.error = undefined;
      } catch (error) {
        const message = 'Could not update morph instance ' + String(record.id) +
          ' bounds: ' + errorText(error);
        setUnboundedAabb(record.bounds);
        record.unbounded = true;
        record.error = message;
        failed = true;
        firstFailure ??= message;
      }
    }

    if (failed) return failAggregateOpen(firstFailure!);
    aggregate.min.fill(Infinity);
    aggregate.max.fill(-Infinity);
    for (const record of records) {
      for (let axis = 0; axis < 3; axis += 1) {
        aggregate.min[axis] = Math.min(aggregate.min[axis]!, record.bounds.min[axis]!);
        aggregate.max[axis] = Math.max(aggregate.max[axis]!, record.bounds.max[axis]!);
      }
    }
    result.failOpen = false;
    result.reason = undefined;
    return result;
  };

  return Object.assign(result, { update });
}
