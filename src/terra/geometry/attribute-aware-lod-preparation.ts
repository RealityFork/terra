import {
  createAttributeAwareSimplifierSession,
  MAX_ATTRIBUTE_AWARE_LOD_VERTICES, MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES,
  AttributeAwareUnsupportedTopologyError,
  AttributeAwareWorkBudget,
  AttributeAwareWorkBudgetExceededError,
  type AttributeAwareMeshInput,
  type AttributeAwareMeshResult,
} from './mesh-simplify-attributes.ts';
import { surfaceCoverBound } from './mesh-surface-cover-bound.ts';
import { representativeDisplacementBound } from './mesh-simplify-representative-bound.ts';

export const MAX_ATTRIBUTE_AWARE_LOD_LEVELS = 8;
export { MAX_ATTRIBUTE_AWARE_LOD_VERTICES, MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES };

export type AttributeAwareLodDiagnosticStatus =
  | 'added'
  | 'no-reduction'
  | 'failed'
  | 'duplicate-target'
  | 'duplicate-output';

export interface PrepareAttributeAwareLodsOptions {
  /** Requested targets are sorted from largest to smallest before preparation. */
  readonly targetTriangleCounts: readonly number[];
  /** Retain collapse lineage for projecting baked surface attributes onto reduced levels. */
  readonly retainSourceVertexMapping?: true;
  /** Refine geometry-only error with a bounded two-sided cover of the actual triangles. */
  readonly refineSurfaceError?: true;
  /** Internal request-scoped budget; omitted uses the bounded default. */
  readonly workBudget?: AttributeAwareWorkBudget;
}

export interface PreparedAttributeAwareLodLevel {
  readonly kind: 'source' | 'reduced';
  readonly positions: Float32Array;
  readonly indices: Uint32Array;
  readonly attributes: AttributeAwareMeshResult['attributes'];
  readonly sourceVertexToOutputVertex?: Uint32Array;
  readonly triangleCount: number;
  /**
   * Nondecreasing conservative geometry-only surface bound. Uses the tighter
   * representative face-lineage bound when valid, otherwise the accumulated
   * per-collapse bound; monotonicity may raise it above either raw metric.
   */
  readonly objectSpaceErrorBound: number;
  readonly requestedTargetTriangleCount: number | null;
  readonly collapseCount: number;
  readonly targetReached: boolean;
}

export interface AttributeAwareLodDiagnostic {
  readonly requestedTargetTriangleCount: number;
  readonly status: AttributeAwareLodDiagnosticStatus;
  readonly actualTriangleCount: number;
  /** Existing accumulated collapse-displacement metric, retained for diagnosis. */
  readonly rawObjectSpaceErrorBound: number | null;
  /** Tighter face-lineage bound; null when provenance could not be measured. */
  readonly representativeObjectSpaceErrorBound?: number | null;
  /** Effective monotonic bound published on the prepared level, when added. */
  readonly conservativeObjectSpaceErrorBound?: number;
  readonly detail: string;
}

export interface PreparedAttributeAwareLodSet {
  readonly status: 'prepared' | 'source-only';
  readonly sourceTriangleCount: number;
  readonly levels: readonly PreparedAttributeAwareLodLevel[];
  readonly diagnostics: readonly AttributeAwareLodDiagnostic[];
}

const authenticPreparedLevels = new WeakMap<
  PreparedAttributeAwareLodSet,
  readonly PreparedAttributeAwareLodLevel[]
>();

/**
 * Return the immutable level records registered by prepareAttributeAwareLods.
 * Typed-array contents are treated as immutable inputs for the lifetime of a
 * prepared set; callers must not mutate positions, indices, or attributes.
 */
export function getAuthenticPreparedAttributeAwareLodLevels(
  set: PreparedAttributeAwareLodSet,
): readonly PreparedAttributeAwareLodLevel[] | undefined {
  const registered = authenticPreparedLevels.get(set);
  if (!registered || set.levels !== registered) return undefined;
  return registered;
}

/**
 * Freeze and register a response only after the worker client has validated its
 * complete payload against the request snapshot. Structured clone breaks source
 * object identity, so the receiving side adopts the validated records as a new
 * local prepared set. This function is for trusted validation code, not arbitrary
 * caller-provided LOD objects.
 */
export function registerValidatedWorkerAttributeAwareLodSet(
  set: PreparedAttributeAwareLodSet,
): PreparedAttributeAwareLodSet {
  if (set === null || typeof set !== 'object' || !Array.isArray(set.levels) ||
      set.levels.length < 1 || set.levels.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS ||
      !Array.isArray(set.diagnostics) || set.diagnostics.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS - 1) {
    throw new AttributeAwareLodPreparationError('validated worker LOD set has malformed arrays');
  }
  const levels = Object.freeze(set.levels.map(level => {
    if (!level || typeof level !== 'object' || !(level.positions instanceof Float32Array) ||
        !(level.indices instanceof Uint32Array) || level.attributes === null || typeof level.attributes !== 'object') {
      throw new AttributeAwareLodPreparationError('validated worker LOD level is malformed');
    }
    Object.freeze(level.attributes);
    return Object.freeze(level);
  }));
  const diagnostics = Object.freeze(set.diagnostics.map(diagnostic => Object.freeze(diagnostic)));
  const registeredSet: PreparedAttributeAwareLodSet = Object.freeze({
    status: set.status,
    sourceTriangleCount: set.sourceTriangleCount,
    levels,
    diagnostics,
  });
  authenticPreparedLevels.set(registeredSet, levels);
  return registeredSet;
}

export class AttributeAwareLodPreparationError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'AttributeAwareLodPreparationError';
  }
}

export class AttributeAwareLodUnsupportedTopologyError extends AttributeAwareLodPreparationError {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'AttributeAwareLodUnsupportedTopologyError';
  }
}

function validatePreparationInput(
  input: AttributeAwareMeshInput,
  options: PrepareAttributeAwareLodsOptions,
): { sourceTriangles: number; targets: number[] } {
  if (input === null || typeof input !== 'object' ||
      !(input.positions instanceof Float32Array) ||
      !(input.indices instanceof Uint32Array)) {
    throw new AttributeAwareLodPreparationError('input must contain Float32Array positions and Uint32Array indices');
  }
  const vertexCount = input.positions.length / 3;
  const sourceTriangles = input.indices.length / 3;
  if (input.positions.length % 3 !== 0 || input.indices.length % 3 !== 0 ||
      vertexCount < 3 || sourceTriangles < 1) {
    throw new AttributeAwareLodPreparationError('input must contain complete xyz vertices and at least one triangle');
  }
  if (vertexCount > MAX_ATTRIBUTE_AWARE_LOD_VERTICES || sourceTriangles > MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES) {
    throw new AttributeAwareLodPreparationError('input exceeds attribute-aware LOD preparation limits');
  }
  if (options === null || typeof options !== 'object' || !Array.isArray(options.targetTriangleCounts)) {
    throw new AttributeAwareLodPreparationError('targetTriangleCounts must be an array');
  }
  if (options.targetTriangleCounts.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS - 1) {
    throw new AttributeAwareLodPreparationError(
      'at most ' + (MAX_ATTRIBUTE_AWARE_LOD_LEVELS - 1) + ' reduced LOD targets plus the source level are allowed',
    );
  }
  const targets = [...options.targetTriangleCounts];
  for (const target of targets) {
    if (!Number.isSafeInteger(target) || target < 1 || target > sourceTriangles) {
      throw new AttributeAwareLodPreparationError('each target triangle count must be an integer in [1, source triangle count]');
    }
  }
  return { sourceTriangles, targets };
}

function sourceLevel(input: AttributeAwareMeshInput, triangleCount: number): PreparedAttributeAwareLodLevel {
  return {
    kind: 'source',
    positions: input.positions,
    indices: input.indices,
    attributes: input.attributes,
    triangleCount,
    objectSpaceErrorBound: 0,
    requestedTargetTriangleCount: null,
    collapseCount: 0,
    targetReached: false,
  };
}

/**
 * Prepare a bounded, deterministic set of attribute-aware levels.
 * Unsupported attributes or malformed source topology throw before levels are
 * returned. Individual target failures leave the original source as a valid
 * source-only fallback and are reported in diagnostics.
 */
export function prepareAttributeAwareLods(
  input: AttributeAwareMeshInput,
  options: PrepareAttributeAwareLodsOptions,
): PreparedAttributeAwareLodSet {
  const { sourceTriangles, targets } = validatePreparationInput(input, options);
  const workBudget = options.workBudget ?? new AttributeAwareWorkBudget();

  // Validate attributes and topology explicitly, even when the caller requests
  // no reduced levels. Unsupported inputs are rejected instead of silently
  // returning a misleading source-only set.
  let session: ReturnType<typeof createAttributeAwareSimplifierSession> | undefined;
  try {
    // Session creation validates source faces, adjacency and seams. Its first
    // snapshot would only compact the unchanged source and revalidate the same
    // topology; sourceLevel below already retains the original arrays.
    session = createAttributeAwareSimplifierSession(input, workBudget, options.refineSurfaceError);
  } catch (error) {
    if (error instanceof AttributeAwareWorkBudgetExceededError) throw error;
    const message = error instanceof Error ? error.message : String(error);
    if (error instanceof AttributeAwareUnsupportedTopologyError) {
      throw new AttributeAwareLodUnsupportedTopologyError('source mesh is not supported: ' + message, { cause: error });
    }
    throw new AttributeAwareLodPreparationError('source mesh is not supported: ' + message, { cause: error });
  }

  const levels: PreparedAttributeAwareLodLevel[] = [sourceLevel(input, sourceTriangles)];
  const diagnostics: AttributeAwareLodDiagnostic[] = [];
  const ordered = targets
    .map((target, inputOrder) => ({ target, inputOrder }))
    .sort((a, b) => b.target - a.target || a.inputOrder - b.inputOrder);
  const seenTargets = new Set<number>();
  let previousBound = 0;

  for (const { target } of ordered) {
    if (seenTargets.has(target)) {
      diagnostics.push({
        requestedTargetTriangleCount: target,
        status: 'duplicate-target',
        actualTriangleCount: levels[levels.length - 1]!.triangleCount,
        rawObjectSpaceErrorBound: 0,
        detail: 'duplicate target ignored',
      });
      continue;
    }
    seenTargets.add(target);
    let result: AttributeAwareMeshResult;
    try {
      session ??= createAttributeAwareSimplifierSession(input, workBudget, options.refineSurfaceError);
      result = session.snapshot(target);
    } catch (error) {
      if (!(error instanceof AttributeAwareUnsupportedTopologyError)) throw error;
      // Never resume after a failed checkpoint; a later level starts fresh.
      session = undefined;
      const message = error.message;
      diagnostics.push({
        requestedTargetTriangleCount: target,
        status: 'failed',
        actualTriangleCount: levels[levels.length - 1]!.triangleCount,
        rawObjectSpaceErrorBound: null,
        detail: 'simplification failed; retained previous level: ' + message,
      });
      continue;
    }

    if (result.outputTriangleCount >= sourceTriangles) {
      diagnostics.push({
        requestedTargetTriangleCount: target,
        status: 'no-reduction',
        actualTriangleCount: result.outputTriangleCount,
        rawObjectSpaceErrorBound: result.objectSpaceErrorBound,
        detail: 'target produced no reduction; source fallback remains available',
      });
      continue;
    }
    if (result.outputTriangleCount >= levels[levels.length - 1]!.triangleCount) {
      diagnostics.push({
        requestedTargetTriangleCount: target,
        status: 'duplicate-output',
        actualTriangleCount: result.outputTriangleCount,
        rawObjectSpaceErrorBound: result.objectSpaceErrorBound,
        detail: 'target produced no coarser output than the previous accepted level',
      });
      continue;
    }

    workBudget.charge(16 * (input.positions.length / 3 + input.indices.length));
    const representativeBound = representativeDisplacementBound(input.positions, input.indices, result);
    const selectedBound = representativeBound !== null && Number.isFinite(representativeBound) && representativeBound >= 0
      ? Math.min(result.objectSpaceErrorBound, representativeBound)
      : result.objectSpaceErrorBound;
    const surfaceBound = options.refineSurfaceError ? surfaceCoverBound(input, result, selectedBound) : selectedBound;
    const monotonicBound = Math.max(previousBound, surfaceBound);
    levels.push({
      kind: 'reduced',
      positions: result.positions,
      indices: result.indices,
      attributes: result.attributes,
      ...(options.retainSourceVertexMapping ? { sourceVertexToOutputVertex: result.sourceVertexToOutputVertex } : {}),
      triangleCount: result.outputTriangleCount,
      objectSpaceErrorBound: monotonicBound,
      requestedTargetTriangleCount: target,
      collapseCount: result.collapseCount,
      targetReached: result.targetReached,
    });
    previousBound = monotonicBound;
    diagnostics.push({
      requestedTargetTriangleCount: target,
      status: 'added',
      actualTriangleCount: result.outputTriangleCount,
      rawObjectSpaceErrorBound: result.objectSpaceErrorBound,
      representativeObjectSpaceErrorBound: representativeBound,
      conservativeObjectSpaceErrorBound: monotonicBound,
      detail: surfaceBound < selectedBound ? 'reduced level accepted with a two-sided triangle surface bound'
        : representativeBound === null || !Number.isFinite(representativeBound)
        ? 'reduced level accepted; representative bound unavailable, accumulated bound retained'
        : representativeBound < result.objectSpaceErrorBound
          ? monotonicBound === representativeBound
            ? 'reduced level accepted; tighter representative face-lineage bound selected'
            : 'reduced level accepted; representative bound raised to preserve monotonic ordering'
          : monotonicBound === result.objectSpaceErrorBound
            ? 'reduced level accepted; representative and accumulated bounds agree'
            : 'reduced level accepted; bound raised to preserve monotonic ordering',
    });
  }

  const frozenLevels = Object.freeze(levels.map(level => Object.freeze(level)));
  const frozenDiagnostics = Object.freeze(diagnostics.map(diagnostic => Object.freeze(diagnostic)));
  const preparedSet: PreparedAttributeAwareLodSet = Object.freeze({
    status: frozenLevels.length > 1 ? 'prepared' as const : 'source-only' as const,
    sourceTriangleCount: sourceTriangles,
    levels: frozenLevels,
    diagnostics: frozenDiagnostics,
  });
  authenticPreparedLevels.set(preparedSet, frozenLevels);
  return preparedSet;
}
