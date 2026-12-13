import type { ViewerSkinningAabb, ViewerSkinningBoundsUpdater } from './viewer-skinning-bounds.ts';

export interface ViewerSkinningBoundsControllerEntry {
  readonly id: string | number;
  readonly updater: ViewerSkinningBoundsUpdater;
}

export interface ViewerSkinningBoundsFrameInput {
  readonly jointMatrices: ArrayLike<number>;
  readonly meshWorldMatrix: ArrayLike<number>;
}

export interface ViewerSkinningBoundsControllerInstance {
  readonly id: string | number;
  /** Per-instance world box, or infinite extents when update failed. */
  bounds: ViewerSkinningAabb;
  /** True means this instance must be treated as visible by every culling test. */
  unbounded: boolean;
  /** Present only when this instance's current update failed. */
  error: string | undefined;
}

export interface ViewerSkinningBoundsControllerResult {
  readonly instances: readonly ViewerSkinningBoundsControllerInstance[];
  /** Union for auto-fit; infinite extents if any instance could not be bounded. */
  readonly bounds: ViewerSkinningAabb;
  /** If true, the caller must skip culling and retain the last valid auto-fit. */
  failOpen: boolean;
  reason: string | undefined;
}

function makeUnboundedAabb(): ViewerSkinningAabb {
  return Object.freeze({
    min: new Float64Array([-Infinity, -Infinity, -Infinity]),
    max: new Float64Array([Infinity, Infinity, Infinity]),
  });
}

function setUnboundedAabb(bounds: ViewerSkinningAabb): void {
  bounds.min.fill(-Infinity);
  bounds.max.fill(Infinity);
}

function copyAabb(destination: ViewerSkinningAabb, source: ViewerSkinningAabb): void {
  for (let axis = 0; axis < 3; axis += 1) {
    destination.min[axis] = source.min[axis]!;
    destination.max[axis] = source.max[axis]!;
  }
}

function isFiniteAabb(bounds: ViewerSkinningAabb): boolean {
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
 * Scene-level adapter for dynamic skin bounds. It keeps per-instance updater
 * state, aggregates valid boxes for auto-fit, and converts any failed/missing
 * update into an infinite box. Callers must use failOpen/unbounded to bypass
 * culling; for auto-fit they should retain the last valid camera bounds while
 * the scene aggregate is unbounded. No GPU readback or per-frame allocation.
 *
 * `entries` and their source geometry are a scene snapshot. Recreate this
 * controller when the scene or instance mapping changes.
 */
export function createViewerSkinningBoundsController(
  entries: readonly ViewerSkinningBoundsControllerEntry[],
): ViewerSkinningBoundsControllerResult & {
  update(inputs: readonly ViewerSkinningBoundsFrameInput[]): ViewerSkinningBoundsControllerResult;
} {
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new Error('entries must contain at least one skinned instance');
  }
  const ids = new Set<string | number>();
  for (const entry of entries) {
    if (entry === null || typeof entry !== 'object' ||
        (typeof entry.id !== 'string' && typeof entry.id !== 'number') ||
        (typeof entry.id === 'number' && !Number.isFinite(entry.id))) {
      throw new Error('each entry must have a finite string or numeric id');
    }
    if (ids.has(entry.id)) throw new Error('duplicate skinned instance id ' + String(entry.id));
    if (entry.updater === null || typeof entry.updater !== 'object' ||
        typeof entry.updater.update !== 'function') {
      throw new Error('entry ' + String(entry.id) + ' must provide a bounds updater');
    }
    ids.add(entry.id);
  }

  // The controller owns a stable per-instance mapping; caller mutation of the
  // input array must not redirect an existing record to another updater.
  const stableEntries = entries.map((entry) => ({ id: entry.id, updater: entry.updater }));

  const aggregate: ViewerSkinningAabb = Object.freeze({
    min: new Float64Array([-Infinity, -Infinity, -Infinity]),
    max: new Float64Array([Infinity, Infinity, Infinity]),
  });
  const records: ViewerSkinningBoundsControllerInstance[] = stableEntries.map((entry) => ({
    id: entry.id,
    bounds: makeUnboundedAabb(),
    unbounded: true,
    error: 'No pose bounds have been updated yet.',
  }));
  const result: ViewerSkinningBoundsControllerResult = {
    instances: records,
    bounds: aggregate,
    failOpen: true,
    reason: 'No pose bounds have been updated yet.',
  };

  const failAllOpen = (reason: string): ViewerSkinningBoundsControllerResult => {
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

  const failAllAggregate = (reason: string): ViewerSkinningBoundsControllerResult => {
    aggregate.min.fill(-Infinity);
    aggregate.max.fill(Infinity);
    result.failOpen = true;
    result.reason = reason;
    return result;
  };

  const update = (inputs: readonly ViewerSkinningBoundsFrameInput[]): ViewerSkinningBoundsControllerResult => {
    if (!Array.isArray(inputs) || inputs.length !== stableEntries.length) {
      return failAllOpen('Expected ' + stableEntries.length + ' skinning bound inputs, got ' +
        (Array.isArray(inputs) ? inputs.length : 'non-array') + '.');
    }

    let failed = false;
    let firstFailure: string | undefined;
    for (let index = 0; index < stableEntries.length; index += 1) {
      const input = inputs[index];
      const record = records[index]!;
      if (input === undefined || input === null ||
          input.jointMatrices === undefined || input.meshWorldMatrix === undefined) {
        const message = 'Missing frame matrices for skinned instance ' + String(record.id) + '.';
        setUnboundedAabb(record.bounds);
        record.unbounded = true;
        record.error = message;
        failed = true;
        firstFailure ??= message;
        continue;
      }
      try {
        const bounds = stableEntries[index]!.updater.update(input.jointMatrices, input.meshWorldMatrix);
        if (!isFiniteAabb(bounds)) throw new Error('bounds updater returned a non-finite or inverted AABB');
        copyAabb(record.bounds, bounds);
        record.unbounded = false;
        record.error = undefined;
      } catch (error) {
        const message = 'Could not update skinned instance ' + String(record.id) +
          ' bounds: ' + errorText(error);
        setUnboundedAabb(record.bounds);
        record.unbounded = true;
        record.error = message;
        failed = true;
        firstFailure ??= message;
      }
    }

    if (failed) return failAllAggregate(firstFailure!);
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
