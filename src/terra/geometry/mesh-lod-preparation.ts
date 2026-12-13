/**
 * Experimental offline preparation of position-only mesh LOD levels.
 *
 * Levels are simplified independently from the original input. Preparation
 * uses the smaller of the simplifier's accumulated bound and its experimental
 * representative-displacement bound when both are finite; otherwise it falls
 * back to the accumulated bound. The symmetric surface-distance bound supplies
 * existential matches in both directions for selectMeshLod's positional
 * projection, but no stable vertex/texture correspondence. This is not a
 * production/Nanite system; attributes, self-intersection checks, and viewer
 * integration are absent.
 */
import {
  selectMeshLod,
  type LodBoundingSphere,
  type MeshLodSelection,
  type MeshLodSelectionOptions,
  type MeshLodSet,
  type PerspectiveLodCamera,
} from './lod.ts';
import { simplifyIndexedMesh } from './mesh-simplify.ts';
import { representativeDisplacementBound } from './mesh-simplify-representative-bound.ts';

export interface PositionLodTargetAttempt {
  readonly requestedTargetTriangleCount: number;
  readonly outputTriangleCount: number;
  readonly targetReached: boolean;
  /** Null means this attempt did not produce a unique, bounded lower-triangle level. */
  readonly levelIndex: number | null;
  readonly outcome: 'included' | 'no-triangle-reduction' | 'no-error-bound';
}

export interface PreparedPositionLodLevel {
  /** Treat as read-only: mutation invalidates errorBound and LOD selection guarantees. */
  readonly positions: Float32Array;
  /** Treat as read-only: mutation invalidates triangleCount/errorBound correspondence. */
  readonly indices: Uint32Array;
  readonly triangleCount: number;
  /** Conservative object-space bound from the original surface to this level. */
  readonly errorBound: number;
  readonly requestedTargetTriangleCount: number | null;
  readonly targetReached: boolean;
}

export interface PreparedPositionLodSet {
  readonly lodSet: MeshLodSet;
  /** Geometry entries are in the same fine-to-coarse order as lodSet.levels. */
  readonly levels: readonly PreparedPositionLodLevel[];
  /** Includes failed/unreachable targets so callers can report actual outcomes. */
  readonly attempts: readonly PositionLodTargetAttempt[];
}

export interface SelectedPositionLod {
  readonly selection: MeshLodSelection;
  /** Shares the prepared level arrays; keep them read-only to preserve the bound. */
  readonly level: PreparedPositionLodLevel;
}

export class PositionLodPreparationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'PositionLodPreparationError';
  }
}

/** Use the experimental representative bound only when both finite bounds exist. */
export function choosePositionLodErrorBound(
  accumulatedBound: number | null,
  representativeBound: number | null,
): number | null {
  if (accumulatedBound === null || !Number.isFinite(accumulatedBound) || accumulatedBound < 0) return null;
  if (representativeBound === null || !Number.isFinite(representativeBound) || representativeBound < 0) {
    return accumulatedBound;
  }
  return Math.min(accumulatedBound, representativeBound);
}

/**
 * Prepare levels from requested triangle targets. Targets are attempted in
 * descending order; only actual unique reductions with finite bounds are added.
 * An unreachable target remains visible in attempts with targetReached=false.
 * Returned typed arrays are mutable by JavaScript; callers must treat them as
 * read-only after preparation, or the recorded error bounds cease to apply.
 * Invalid geometry is rejected by simplifyIndexedMesh.
 */
export function preparePositionLodSet(
  positions: Float32Array,
  indices: Uint32Array,
  requestedTargets: readonly number[],
): PreparedPositionLodSet {
  if (!(positions instanceof Float32Array) || !(indices instanceof Uint32Array) || indices.length % 3 !== 0) {
    throw new PositionLodPreparationError('positions and triangle indices must be Float32Array and Uint32Array');
  }
  const sourceTriangleCount = indices.length / 3;
  if (sourceTriangleCount === 0) {
    throw new PositionLodPreparationError('cannot prepare selectable LODs for an empty mesh');
  }
  if (!Array.isArray(requestedTargets)) {
    throw new PositionLodPreparationError('requestedTargets must be an array');
  }

  const targets = requestedTargets.map((target, index) => {
    if (!Number.isSafeInteger(target) || target < 0 || target >= sourceTriangleCount) {
      throw new PositionLodPreparationError(
        'target ' + index + ' must be a nonnegative integer below the source triangle count',
      );
    }
    return target;
  }).sort((a, b) => b - a);

  const source = simplifyIndexedMesh(positions, indices, { targetTriangleCount: sourceTriangleCount });
  const levels: PreparedPositionLodLevel[] = [{
    positions: source.positions,
    indices: source.indices,
    triangleCount: source.outputTriangleCount,
    errorBound: 0,
    requestedTargetTriangleCount: null,
    targetReached: true,
  }];
  const attempts: PositionLodTargetAttempt[] = [];
  const lodLevels: { errorBound: number; triangleCount: number }[] = [{
    errorBound: 0,
    triangleCount: source.outputTriangleCount,
  }];

  for (const target of targets) {
    const simplified = simplifyIndexedMesh(positions, indices, { targetTriangleCount: target });
    const outputTriangleCount = simplified.outputTriangleCount;
    const previous = levels[levels.length - 1]!;
    let representativeBound: number | null = null;
    try {
      // Pass the very result whose provenance map and positions are being considered.
      representativeBound = representativeDisplacementBound(positions, indices, simplified);
    } catch {
      // Keep the existing accumulated bound when optional provenance is unavailable.
    }
    const measuredBound = choosePositionLodErrorBound(simplified.objectSpaceErrorBound, representativeBound);
    if (measuredBound === null) {
      attempts.push({
        requestedTargetTriangleCount: target,
        outputTriangleCount,
        targetReached: simplified.targetReached,
        levelIndex: null,
        outcome: 'no-error-bound',
      });
      continue;
    }
    if (outputTriangleCount >= previous.triangleCount) {
      attempts.push({
        requestedTargetTriangleCount: target,
        outputTriangleCount,
        targetReached: simplified.targetReached,
        levelIndex: null,
        outcome: 'no-triangle-reduction',
      });
      continue;
    }

    // Preserve the selector's required monotonicity. Raising an independently
    // measured bound is still conservative; lowering it would not be.
    const errorBound = Math.max(previous.errorBound, measuredBound);
    const levelIndex = levels.length;
    levels.push({
      positions: simplified.positions,
      indices: simplified.indices,
      triangleCount: outputTriangleCount,
      errorBound,
      requestedTargetTriangleCount: target,
      targetReached: simplified.targetReached,
    });
    lodLevels.push({ errorBound, triangleCount: outputTriangleCount });
    attempts.push({
      requestedTargetTriangleCount: target,
      outputTriangleCount,
      targetReached: simplified.targetReached,
      levelIndex,
      outcome: 'included',
    });
  }

  return Object.freeze({
    lodSet: Object.freeze({
      errorSpace: 'object' as const,
      levels: Object.freeze(lodLevels.map((level) => Object.freeze(level))),
    }),
    levels: Object.freeze(levels.map((level) => Object.freeze(level))),
    attempts: Object.freeze(attempts.map((attempt) => Object.freeze(attempt))),
  });
}

/** Select a prepared geometry level with the existing conservative LOD policy. */
export function selectPreparedPositionLod(
  prepared: PreparedPositionLodSet,
  sphere: LodBoundingSphere,
  camera: PerspectiveLodCamera,
  options: MeshLodSelectionOptions,
): SelectedPositionLod {
  const selection = selectMeshLod(prepared.lodSet, sphere, camera, options);
  const level = prepared.levels[selection.levelIndex];
  if (!level || level.triangleCount !== selection.triangleCount || level.indices.length / 3 !== selection.triangleCount) {
    throw new PositionLodPreparationError('prepared geometry and LOD metadata are inconsistent');
  }
  return Object.freeze({ selection, level });
}
