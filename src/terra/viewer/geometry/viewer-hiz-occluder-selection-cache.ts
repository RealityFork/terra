import {
  selectViewerHiZOccluderSubset,
  VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS,
  ViewerHiZOccluderSelectionError,
  type ViewerHiZOccluderCandidate,
  type ViewerHiZOccluderSelection,
  type ViewerHiZOccluderSelectionOptions,
} from './viewer-hiz-occluder-selection.ts';
import type { ViewerHiZStaticDepthDraw } from './viewer-hiz-depth-prepass.ts';

export interface ViewerHiZOccluderSelectionCacheInput {
  /** Stable scene identity; replace or invalidate on scene change. */
  readonly sceneIdentity: object;
  /** GPU device identity; invalidate on device loss even if the object is reused. */
  readonly deviceIdentity: object;
  /** Increment when geometry, index data, or conservative local bounds change. */
  readonly geometryGeneration: number;
  /** Monotonic frame counter within this scene/device generation. */
  readonly frameNumber: number;
  /** Recompute after this many frames. Default is 4. */
  readonly refreshIntervalFrames?: number;
  readonly candidates: readonly ViewerHiZOccluderCandidate[];
  readonly clipFromWorld: ArrayLike<number>;
  readonly options: ViewerHiZOccluderSelectionOptions;
}

export interface ViewerHiZOccluderSelectionCacheResult {
  /** Selection records come from the last refresh; draw references are current scene draw identities. */
  readonly selection: ViewerHiZOccluderSelection;
  readonly refreshed: boolean;
  /** Frames since the last projection/ranking pass. */
  readonly ageFrames: number;
}

interface DrawSnapshot {
  readonly draw: ViewerHiZStaticDepthDraw | null;
  readonly vertexBuffer: unknown;
  readonly indexBuffer: unknown;
  readonly visible: unknown;
  readonly alphaMode: unknown;
  readonly doubleSided: unknown;
  readonly indexFormat: unknown;
  readonly indexCount: unknown;
  readonly firstIndex: unknown;
  readonly baseVertex: unknown;
}

interface CacheSnapshot {
  readonly sceneIdentity: object;
  readonly deviceIdentity: object;
  readonly geometryGeneration: number;
  readonly frameNumber: number;
  readonly refreshIntervalFrames: number;
  readonly optionValues: readonly number[];
  readonly draws: readonly DrawSnapshot[];
  readonly selection: ViewerHiZOccluderSelection;
}

function invalid(message: string): never {
  throw new ViewerHiZOccluderSelectionError(message);
}

function objectIdentity(value: unknown, name: string): asserts value is object {
  if (value === null || (typeof value !== 'object' && typeof value !== 'function')) {
    invalid(name + ' must be an object identity');
  }
}

function positiveSafeInteger(value: number, name: string, maximum: number): void {
  if (!Number.isSafeInteger(value) || value <= 0 || value > maximum) {
    invalid(name + ' must be a positive safe integer no greater than ' + maximum);
  }
}

function normalizeOptions(options: ViewerHiZOccluderSelectionOptions): readonly number[] {
  if (!options || typeof options !== 'object') invalid('options are required');
  const viewportWidth = options.viewportWidth;
  const viewportHeight = options.viewportHeight;
  const minArea = options.minProjectedAreaPixels ?? 8;
  const maxDraws = options.maxSelectedDraws ?? 256;
  const maxTriangles = options.maxSelectedTriangles ?? 250_000;
  const jitter = options.jitterMarginPixels ?? 0;
  positiveSafeInteger(viewportWidth, 'viewportWidth', 32_768);
  positiveSafeInteger(viewportHeight, 'viewportHeight', 32_768);
  positiveSafeInteger(maxDraws, 'maxSelectedDraws', VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxSelectedDraws);
  positiveSafeInteger(maxTriangles, 'maxSelectedTriangles', VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxSelectedTriangles);
  if (!Number.isFinite(minArea) || minArea < 0 ||
      minArea > VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxProjectedAreaPixels) {
    invalid('minProjectedAreaPixels must be finite and within the bounded screen-area limit');
  }
  if (!Number.isFinite(jitter) || jitter < 0 || jitter > 32_768) {
    invalid('jitterMarginPixels must be finite and in [0, 32768]');
  }
  return [viewportWidth, viewportHeight, minArea, maxDraws, maxTriangles, jitter];
}

function validCandidates(candidates: readonly ViewerHiZOccluderCandidate[]): void {
  if (!Array.isArray(candidates) || candidates.length > VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxInputCandidates) {
    invalid('candidates must be an array within the bounded input limit');
  }
}

function validClipFromWorld(matrix: ArrayLike<number>): boolean {
  if (matrix === null || matrix === undefined || typeof matrix.length !== 'number' || matrix.length !== 16) {
    return false;
  }
  for (let index = 0; index < 16; index += 1) {
    const value = matrix[index];
    if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) return false;
  }
  return true;
}

function optionsMatch(values: readonly number[], options: ViewerHiZOccluderSelectionOptions): boolean {
  if (!options || typeof options !== 'object') invalid('options are required');
  const viewportWidth = options.viewportWidth;
  const viewportHeight = options.viewportHeight;
  const minArea = options.minProjectedAreaPixels ?? 8;
  const maxDraws = options.maxSelectedDraws ?? 256;
  const maxTriangles = options.maxSelectedTriangles ?? 250_000;
  const jitter = options.jitterMarginPixels ?? 0;
  positiveSafeInteger(viewportWidth, 'viewportWidth', 32_768);
  positiveSafeInteger(viewportHeight, 'viewportHeight', 32_768);
  positiveSafeInteger(maxDraws, 'maxSelectedDraws', VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxSelectedDraws);
  positiveSafeInteger(maxTriangles, 'maxSelectedTriangles', VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxSelectedTriangles);
  if (!Number.isFinite(minArea) || minArea < 0 ||
      minArea > VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxProjectedAreaPixels) {
    invalid('minProjectedAreaPixels must be finite and within the bounded screen-area limit');
  }
  if (!Number.isFinite(jitter) || jitter < 0 || jitter > 32_768) {
    invalid('jitterMarginPixels must be finite and in [0, 32768]');
  }
  return Object.is(values[0], viewportWidth) && Object.is(values[1], viewportHeight) &&
    Object.is(values[2], minArea) && Object.is(values[3], maxDraws) &&
    Object.is(values[4], maxTriangles) && Object.is(values[5], jitter);
}

function snapshotDraws(candidates: readonly ViewerHiZOccluderCandidate[]): DrawSnapshot[] {
  validCandidates(candidates);
  const result = new Array<DrawSnapshot>(candidates.length);
  for (let index = 0; index < candidates.length; index += 1) {
    const draw = candidates[index]?.draw;
    const record = draw !== null && typeof draw === 'object' ? draw : null;
    result[index] = record === null
      ? {
          draw: null,
          vertexBuffer: null,
          indexBuffer: null,
          visible: undefined,
          alphaMode: undefined,
          doubleSided: undefined,
          indexFormat: undefined,
          indexCount: undefined,
          firstIndex: undefined,
          baseVertex: undefined,
        }
      : {
          draw: record,
          vertexBuffer: record.vertexBuffer,
          indexBuffer: record.indexBuffer,
          visible: record.visible,
          alphaMode: record.alphaMode,
          doubleSided: record.doubleSided,
          indexFormat: record.indexFormat,
          indexCount: record.indexCount,
          firstIndex: record.firstIndex,
          baseVertex: record.baseVertex,
        };
  }
  return result;
}

function sameDrawSnapshots(
  saved: readonly DrawSnapshot[],
  candidates: readonly ViewerHiZOccluderCandidate[],
): boolean {
  if (saved.length !== candidates.length) return false;
  for (let index = 0; index < saved.length; index += 1) {
    const a = saved[index]!;
    const draw = candidates[index]?.draw;
    const b = draw !== null && typeof draw === 'object' ? draw : null;
    if (a.draw !== b ||
        a.vertexBuffer !== (b?.vertexBuffer ?? null) ||
        a.indexBuffer !== (b?.indexBuffer ?? null) ||
        a.visible !== b?.visible ||
        a.alphaMode !== b?.alphaMode ||
        a.doubleSided !== b?.doubleSided ||
        a.indexFormat !== b?.indexFormat ||
        a.indexCount !== b?.indexCount ||
        a.firstIndex !== b?.firstIndex ||
        a.baseVertex !== b?.baseVertex) return false;
  }
  return true;
}

function currentOpaqueDrawIsUsable(draw: ViewerHiZStaticDepthDraw): boolean {
  if (!draw || draw.visible !== true || draw.alphaMode !== 'OPAQUE' ||
      typeof draw.doubleSided !== 'boolean' ||
      draw.vertexBuffer === null || typeof draw.vertexBuffer !== 'object' ||
      draw.indexBuffer === null || typeof draw.indexBuffer !== 'object' ||
      (draw.indexFormat !== 'uint16' && draw.indexFormat !== 'uint32') ||
      !Number.isSafeInteger(draw.indexCount) || draw.indexCount <= 0 || draw.indexCount % 3 !== 0 ||
      (draw.firstIndex !== undefined && (!Number.isSafeInteger(draw.firstIndex) || draw.firstIndex < 0)) ||
      (draw.baseVertex !== undefined && !Number.isSafeInteger(draw.baseVertex)) ||
      draw.modelMatrix === null || draw.modelMatrix === undefined ||
      typeof draw.modelMatrix.length !== 'number' || draw.modelMatrix.length !== 16) return false;
  for (let index = 0; index < 16; index += 1) {
    const value = draw.modelMatrix[index];
    if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) return false;
  }
  return true;
}

/**
 * Bounded ranking cache for current-frame Hi-Z occluder selection.
 *
 * A cache hit reuses only the ranking/subset, never old draw commands or depth.
 * It verifies the complete candidate draw identity sequence and stable geometry
 * metadata, then returns those same draw objects from the current candidate list.
 * Model matrices and world bounds may change between hits: rasterization still
 * uses each original draw's current data, while stale ranking can only omit a
 * useful occluder or retain a less useful one. Geometry/index/local-bound data
 * changes must increment geometryGeneration; scene/device replacement must use
 * new identities. Call invalidate() on device loss or when the caller cannot
 * maintain those generation contracts.
 */
export class ViewerHiZOccluderSelectionCache {
  private snapshot: CacheSnapshot | undefined;
  private disposed = false;
  private lastRequestedFrame = -1;

  select(input: ViewerHiZOccluderSelectionCacheInput): ViewerHiZOccluderSelectionCacheResult {
    if (this.disposed) invalid('selection cache is disposed');
    objectIdentity(input?.sceneIdentity, 'sceneIdentity');
    objectIdentity(input?.deviceIdentity, 'deviceIdentity');
    if (!Number.isSafeInteger(input.geometryGeneration) || input.geometryGeneration < 0) {
      invalid('geometryGeneration must be a non-negative safe integer');
    }
    if (!Number.isSafeInteger(input.frameNumber) || input.frameNumber < 0) {
      invalid('frameNumber must be a non-negative safe integer');
    }
    const refreshIntervalFrames = input.refreshIntervalFrames ?? 4;
    positiveSafeInteger(refreshIntervalFrames, 'refreshIntervalFrames', 10_000);
    validCandidates(input.candidates);
    const old = this.snapshot;
    const frameWentBackwards = input.frameNumber < this.lastRequestedFrame;
    let identityMatch = old !== undefined &&
      old.sceneIdentity === input.sceneIdentity &&
      old.deviceIdentity === input.deviceIdentity &&
      old.geometryGeneration === input.geometryGeneration &&
      old.refreshIntervalFrames === refreshIntervalFrames &&
      validClipFromWorld(input.clipFromWorld) &&
      optionsMatch(old.optionValues, input.options) &&
      sameDrawSnapshots(old.draws, input.candidates);
    const due = old === undefined ||
      input.frameNumber - old.frameNumber >= refreshIntervalFrames;
    if (identityMatch && old !== undefined) {
      const selected = old.selection.selected;
      for (let index = 0; index < selected.length; index += 1) {
        if (!currentOpaqueDrawIsUsable(selected[index]!.draw)) {
          identityMatch = false;
          break;
        }
      }
    }
    if (!frameWentBackwards && identityMatch && !due && old) {
      this.lastRequestedFrame = input.frameNumber;
      return Object.freeze({
        selection: old.selection,
        refreshed: false,
        ageFrames: input.frameNumber - old.frameNumber,
      });
    }

    this.invalidate();
    const optionValues = normalizeOptions(input.options);
    const selection = selectViewerHiZOccluderSubset(input.candidates, input.clipFromWorld, input.options);
    // Keep the result only if every selected object remains a usable current
    // opaque draw. This also avoids serving a cache entry corrupted by mutable
    // input records on subsequent hits.
    for (let index = 0; index < selection.selected.length; index += 1) {
      if (!currentOpaqueDrawIsUsable(selection.selected[index]!.draw)) {
        this.lastRequestedFrame = input.frameNumber;
        return Object.freeze({ selection, refreshed: true, ageFrames: 0 });
      }
    }
    if (!validClipFromWorld(input.clipFromWorld)) {
      this.lastRequestedFrame = input.frameNumber;
      return Object.freeze({ selection, refreshed: true, ageFrames: 0 });
    }
    this.snapshot = Object.freeze({
      sceneIdentity: input.sceneIdentity,
      deviceIdentity: input.deviceIdentity,
      geometryGeneration: input.geometryGeneration,
      frameNumber: input.frameNumber,
      refreshIntervalFrames,
      optionValues,
      draws: snapshotDraws(input.candidates),
      selection,
    });
    this.lastRequestedFrame = input.frameNumber;
    return Object.freeze({ selection, refreshed: true, ageFrames: 0 });
  }

  invalidate(): void {
    this.snapshot = undefined;
    this.lastRequestedFrame = -1;
  }

  dispose(): void {
    this.invalidate();
    this.disposed = true;
  }
}
