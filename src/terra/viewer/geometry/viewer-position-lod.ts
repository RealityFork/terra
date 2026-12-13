/**
 * Bounded offline LOD preparation for a viewer primitive that passed the
 * conservative POSITION-only eligibility gate. This module never mutates the
 * source primitive or its attributes; on failure it returns a source-only set
 * when the source indices are structurally usable.
 */
import {
  assessViewerLodEligibility,
  type ViewerLodEligibility,
  type ViewerLodEligibilityContext,
} from './viewer-lod-eligibility.ts';
import {
  preparePositionLodSet,
  type PreparedPositionLodSet,
} from '../../geometry/mesh-lod-preparation.ts';

export const VIEWER_LOD_MAX_INPUT_VERTICES = 16_384;
export const VIEWER_LOD_MAX_INPUT_TRIANGLES = 32_768;
export const VIEWER_LOD_MAX_COARSER_LEVELS = 4;

export type ViewerPositionLodFallbackReason =
  | 'ineligible'
  | 'input-limit-exceeded'
  | 'level-limit-exceeded'
  | 'no-triangle-reduction'
  | 'preparation-failed';

export interface ViewerPositionLodPrepared {
  readonly status: 'prepared';
  readonly reason: null;
  readonly detail: null;
  readonly sourcePrimitive: unknown;
  readonly eligibility: Extract<ViewerLodEligibility, { eligible: true }>;
  readonly prepared: PreparedPositionLodSet;
}

export interface ViewerPositionLodFallback {
  readonly status: 'fallback';
  readonly reason: ViewerPositionLodFallbackReason;
  readonly detail: string;
  /** Keep using this exact input primitive for the original triangles. */
  readonly sourcePrimitive: unknown;
  readonly eligibility: ViewerLodEligibility | null;
  /** Source-only geometry when structurally usable; otherwise null. */
  readonly prepared: PreparedPositionLodSet | null;
}

export type ViewerPositionLodPreparation = ViewerPositionLodPrepared | ViewerPositionLodFallback;

interface PrimitiveGeometry {
  readonly positions: Float32Array;
  readonly indices: Uint32Array;
}

function readGeometry(value: unknown): PrimitiveGeometry | null {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return null;
  const record = value as Record<string, unknown>;
  if (!(record.positions instanceof Float32Array) || !(record.indices instanceof Uint32Array)) return null;
  return { positions: record.positions, indices: record.indices };
}

function sourceOnlySet(geometry: PrimitiveGeometry): PreparedPositionLodSet | null {
  const { positions, indices } = geometry;
  const positionCount = positions.length / 3;
  if (positions.length === 0 || positions.length % 3 !== 0 ||
      indices.length === 0 || indices.length % 3 !== 0) return null;
  for (let i = 0; i < positions.length; i += 1) if (!Number.isFinite(positions[i])) return null;
  for (let i = 0; i < indices.length; i += 1) if (indices[i]! >= positionCount) return null;

  const triangleCount = indices.length / 3;
  const level = Object.freeze({
    positions,
    indices,
    triangleCount,
    errorBound: 0,
    requestedTargetTriangleCount: null,
    targetReached: true,
  });
  return Object.freeze({
    lodSet: Object.freeze({
      errorSpace: 'object' as const,
      levels: Object.freeze([Object.freeze({ errorBound: 0, triangleCount })]),
    }),
    levels: Object.freeze([level]),
    attempts: Object.freeze([]),
  });
}

function fallback(
  reason: ViewerPositionLodFallbackReason,
  detail: string,
  sourcePrimitive: unknown,
  eligibility: ViewerLodEligibility | null,
  geometry: PrimitiveGeometry | null,
): ViewerPositionLodFallback {
  return {
    status: 'fallback',
    reason,
    detail,
    sourcePrimitive,
    eligibility,
    prepared: geometry ? sourceOnlySet(geometry) : null,
  };
}

/**
 * Prepare bounded position-only LODs. Targets are triangle counts below the
 * source count. Any preflight/preparation failure or lack of an actual reduced
 * level returns the original primitive and a source-only set when possible.
 */
export function prepareViewerPositionOnlyLods(
  primitive: unknown,
  context: ViewerLodEligibilityContext,
  requestedTargets: readonly number[],
): ViewerPositionLodPreparation {
  const geometry = readGeometry(primitive);
  if (!geometry) {
    return fallback('ineligible', 'primitive has no readable Float32 positions and Uint32 indices', primitive, null, null);
  }
  const { positions, indices } = geometry;
  const sourceTriangleCount = indices.length / 3;
  if (positions.length / 3 > VIEWER_LOD_MAX_INPUT_VERTICES ||
      sourceTriangleCount > VIEWER_LOD_MAX_INPUT_TRIANGLES) {
    return fallback(
      'input-limit-exceeded',
      'primitive exceeds the bounded position-only LOD input budget',
      primitive,
      null,
      null,
    );
  }
  if (!Array.isArray(requestedTargets) || requestedTargets.length > VIEWER_LOD_MAX_COARSER_LEVELS) {
    return fallback(
      'level-limit-exceeded',
      'requested target count must be an array with at most ' + VIEWER_LOD_MAX_COARSER_LEVELS + ' entries',
      primitive,
      null,
      geometry,
    );
  }

  const eligibility = assessViewerLodEligibility(primitive, context);
  if (!eligibility.eligible) {
    return fallback('ineligible', eligibility.detail, primitive, eligibility, geometry);
  }

  try {
    const result = preparePositionLodSet(positions, indices, requestedTargets);
    if (result.levels.length > VIEWER_LOD_MAX_COARSER_LEVELS + 1) {
      return fallback(
        'level-limit-exceeded',
        'prepared LOD set exceeds the bounded level count',
        primitive,
        eligibility,
        geometry,
      );
    }
    if (result.levels.length < 2 ||
        !result.levels.some((level) => level.triangleCount < sourceTriangleCount)) {
      return fallback(
        'no-triangle-reduction',
        'simplifier produced no lower-triangle level; original triangles are retained',
        primitive,
        eligibility,
        geometry,
      );
    }
    if (result.levels[0]!.triangleCount !== sourceTriangleCount) {
      return fallback(
        'preparation-failed',
        'prepared source level does not match the original triangle count',
        primitive,
        eligibility,
        geometry,
      );
    }

    // The preparer may compact/reorder vertices even for its source level.
    // Keep the exact source arrays in level zero; coarser levels retain their
    // proven bounds against the same source surface.
    const sourceLevel = Object.freeze({
      ...result.levels[0]!,
      positions,
      indices,
      triangleCount: sourceTriangleCount,
      errorBound: 0,
      requestedTargetTriangleCount: null,
      targetReached: true,
    });
    const prepared = Object.freeze({
      ...result,
      levels: Object.freeze([sourceLevel, ...result.levels.slice(1)]),
    });
    return {
      status: 'prepared',
      reason: null,
      detail: null,
      sourcePrimitive: primitive,
      eligibility,
      prepared,
    };
  } catch (error) {
    return fallback(
      'preparation-failed',
      error instanceof Error ? error.message : String(error),
      primitive,
      eligibility,
      geometry,
    );
  }
}
