import type { ViewerHiZStaticDepthDraw } from './viewer-hiz-depth-prepass.ts';
import {
  createViewerHiZProjectionWorkspace,
  prepareViewerHiZProjection,
  projectViewerHiZAabbIntoPrepared,
  type ViewerHiZWorldAabb,
} from './viewer-hiz-projection.ts';

export const VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS = Object.freeze({
  maxInputCandidates: 65_536,
  maxSelectedDraws: 4_096,
  maxSelectedTriangles: 10_000_000,
  maxProjectedAreaPixels: 1_073_741_824,
  maxRankedCandidates: 16_384,
});

export class ViewerHiZOccluderSelectionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZOccluderSelectionError';
  }
}

export interface ViewerHiZOccluderCandidate {
  /** Exact current-frame OPAQUE draw that may also appear in the color pass. */
  readonly draw: ViewerHiZStaticDepthDraw;
  /** Conservative world-space AABB for this draw and this frame. */
  readonly worldBounds: ViewerHiZWorldAabb;
}

export interface ViewerHiZOccluderSelectionOptions {
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  /** Maximum jitter expansion used by the matching current-frame projection. */
  readonly jitterMarginPixels?: number;
  /** Discard tiny projected AABBs; this never removes color draws. Defaults to 8 px². */
  readonly minProjectedAreaPixels?: number;
  readonly maxSelectedDraws?: number;
  readonly maxSelectedTriangles?: number;
}

export type ViewerHiZOccluderSkipReason =
  | 'duplicate'
  | 'not-visible'
  | 'non-opaque'
  | 'invalid-draw'
  | 'projection-fail-open'
  | 'below-projected-area'
  | 'ranking-cap'
  | 'budget';

export interface ViewerHiZOccluderSelectedRecord {
  readonly candidateIndex: number;
  readonly draw: ViewerHiZStaticDepthDraw;
  readonly projectedAreaPixels: number;
  readonly triangleCount: number;
}

export interface ViewerHiZOccluderSelection {
  /** These are a subset of current depth draws, in descending projected-area order. */
  readonly draws: readonly ViewerHiZStaticDepthDraw[];
  readonly selected: readonly ViewerHiZOccluderSelectedRecord[];
  readonly selectedTriangleCount: number;
  readonly eligibleOpaqueDrawCount: number;
  readonly eligibleOpaqueTriangleCount: number;
  readonly skipped: Readonly<Record<ViewerHiZOccluderSkipReason, number>>;
}

function fail(message: string): never {
  throw new ViewerHiZOccluderSelectionError(message);
}

function boundedInteger(value: number, name: string, max: number): number {
  if (!Number.isSafeInteger(value) || value <= 0 || value > max) {
    fail(name + ' must be a positive safe integer no greater than ' + max);
  }
  return value;
}

function validDepthDraw(draw: ViewerHiZStaticDepthDraw): boolean {
  if (draw === null || typeof draw !== 'object' || draw.visible !== true ||
      (draw.alphaMode !== 'OPAQUE' && draw.alphaMode !== 'MASK' && draw.alphaMode !== 'BLEND') ||
      typeof draw.doubleSided !== 'boolean' || draw.vertexBuffer === null || typeof draw.vertexBuffer !== 'object' ||
      draw.indexBuffer === null || typeof draw.indexBuffer !== 'object' ||
      (draw.indexFormat !== 'uint16' && draw.indexFormat !== 'uint32') ||
      !Number.isSafeInteger(draw.indexCount) || draw.indexCount <= 0 || draw.indexCount % 3 !== 0 ||
      (draw.firstIndex !== undefined && (!Number.isSafeInteger(draw.firstIndex) || draw.firstIndex < 0)) ||
      (draw.baseVertex !== undefined && !Number.isSafeInteger(draw.baseVertex)) ||
      draw.modelMatrix === null || draw.modelMatrix === undefined ||
      typeof draw.modelMatrix.length !== 'number' || draw.modelMatrix.length !== 16) return false;
  for (let i = 0; i < 16; i += 1) {
    const value = draw.modelMatrix[i];
    if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) return false;
  }
  return true;
}

/** Negative means left should be ranked before right. */
function compareRank(left: ViewerHiZOccluderSelectedRecord, right: ViewerHiZOccluderSelectedRecord): number {
  return right.projectedAreaPixels - left.projectedAreaPixels ||
    left.triangleCount - right.triangleCount ||
    left.candidateIndex - right.candidateIndex;
}

function isWorse(left: ViewerHiZOccluderSelectedRecord, right: ViewerHiZOccluderSelectedRecord): boolean {
  return compareRank(left, right) > 0;
}

function pushTopK(
  heap: ViewerHiZOccluderSelectedRecord[],
  capacity: number,
  item: ViewerHiZOccluderSelectedRecord,
): 0 | 1 | 2 {
  if (heap.length < capacity) {
    heap.push(item);
    let child = heap.length - 1;
    while (child > 0) {
      const parent = (child - 1) >>> 1;
      if (!isWorse(heap[child]!, heap[parent]!)) break;
      const swap = heap[child]!;
      heap[child] = heap[parent]!;
      heap[parent] = swap;
      child = parent;
    }
    return 1;
  }
  if (!isWorse(heap[0]!, item)) return 0;
  heap[0] = item;
  let parent = 0;
  for (;;) {
    const left = parent * 2 + 1;
    if (left >= heap.length) break;
    const right = left + 1;
    let worseChild = left;
    if (right < heap.length && isWorse(heap[right]!, heap[left]!)) worseChild = right;
    if (!isWorse(heap[worseChild]!, heap[parent]!)) break;
    const swap = heap[parent]!;
    heap[parent] = heap[worseChild]!;
    heap[worseChild] = swap;
    parent = worseChild;
  }
  return 2;
}

/**
 * Select a bounded subset of real current-frame OPAQUE draws to rasterize into
 * the fresh Hi-Z depth prepass. Candidate bounds are used only to rank and
 * reject off-screen/tiny candidates; selected depth always comes from the
 * original current-frame geometry and model matrix.
 *
 * Omitting a draw can only leave more depth pixels at the clear value, which
 * makes the max-reduction Hi-Z predicate more likely to keep geometry visible.
 * This result is for the occlusion depth input only; color draws are untouched.
 * Call it after current animation/transforms and pass its draws to the same
 * frame's depth-prepass encode. Any projection fail-open is skipped as an
 * occluder. The AABBs must conservatively describe the corresponding draw.
 *
 * To bound ranking work and leave room for triangle-budget backfill, at most
 * maxSelectedDraws + 32 and no more than 16,384 projected candidates are
 * retained. Candidates outside that top-K are omitted
 * as occluders only; this may reduce culling, never hide
 * color geometry.
 */
export function selectViewerHiZOccluderSubset(
  candidates: readonly ViewerHiZOccluderCandidate[],
  clipFromWorld: ArrayLike<number>,
  options: ViewerHiZOccluderSelectionOptions,
): ViewerHiZOccluderSelection {
  if (!Array.isArray(candidates) || candidates.length > VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxInputCandidates) {
    fail('candidates must be an array within the bounded input limit');
  }
  if (!options || typeof options !== 'object') fail('options are required');
  const viewportWidth = boundedInteger(options.viewportWidth, 'viewportWidth', 32_768);
  const viewportHeight = boundedInteger(options.viewportHeight, 'viewportHeight', 32_768);
  const maxSelectedDraws = boundedInteger(
    options.maxSelectedDraws ?? 256,
    'maxSelectedDraws',
    VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxSelectedDraws,
  );
  const maxSelectedTriangles = boundedInteger(
    options.maxSelectedTriangles ?? 250_000,
    'maxSelectedTriangles',
    VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxSelectedTriangles,
  );
  const minProjectedAreaPixels = options.minProjectedAreaPixels ?? 8;
  const jitterMarginPixels = options.jitterMarginPixels ?? 0;
  if (!Number.isFinite(minProjectedAreaPixels) || minProjectedAreaPixels < 0 ||
      minProjectedAreaPixels > VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxProjectedAreaPixels) {
    fail('minProjectedAreaPixels must be finite and within the bounded screen-area limit');
  }
  if (!Number.isFinite(jitterMarginPixels) || jitterMarginPixels < 0 || jitterMarginPixels > 32_768) {
    fail('jitterMarginPixels must be finite and in [0, 32768]');
  }

  const skipped: Record<ViewerHiZOccluderSkipReason, number> = {
    duplicate: 0,
    'not-visible': 0,
    'non-opaque': 0,
    'invalid-draw': 0,
    'projection-fail-open': 0,
    'below-projected-area': 0,
    'ranking-cap': 0,
    budget: 0,
  };
  const seen = new Set<ViewerHiZStaticDepthDraw>();
  const workspace = createViewerHiZProjectionWorkspace();
  const projectionOptions = { viewportWidth, viewportHeight, jitterMarginPixels };
  const frameProjectionFailure = prepareViewerHiZProjection(clipFromWorld, projectionOptions, workspace);
  const ranked: ViewerHiZOccluderSelectedRecord[] = [];
  const rankedCapacity = Math.min(
    VIEWER_HIZ_OCCLUDER_SELECTION_LIMITS.maxRankedCandidates,
    maxSelectedDraws + 32,
  );
  let eligibleOpaqueDrawCount = 0;
  let eligibleOpaqueTriangleCount = 0;

  for (let candidateIndex = 0; candidateIndex < candidates.length; candidateIndex += 1) {
    const candidate = candidates[candidateIndex];
    if (!candidate || typeof candidate !== 'object' || !candidate.draw || typeof candidate.draw !== 'object') {
      skipped['invalid-draw'] += 1;
      continue;
    }
    const draw = candidate.draw;
    if (seen.has(draw)) {
      skipped.duplicate += 1;
      continue;
    }
    seen.add(draw);
    if (draw.visible !== true) {
      skipped['not-visible'] += 1;
      continue;
    }
    if (draw.alphaMode !== 'OPAQUE') {
      skipped['non-opaque'] += 1;
      continue;
    }
    if (!validDepthDraw(draw) || !candidate.worldBounds || typeof candidate.worldBounds !== 'object') {
      skipped['invalid-draw'] += 1;
      continue;
    }

    const triangleCount = draw.indexCount / 3;
    eligibleOpaqueDrawCount += 1;
    eligibleOpaqueTriangleCount += triangleCount;
    if (!Number.isSafeInteger(eligibleOpaqueTriangleCount)) fail('eligible triangle total exceeds safe integer range');

    const projectionFailure = frameProjectionFailure ??
      projectViewerHiZAabbIntoPrepared(candidate.worldBounds, workspace);
    if (projectionFailure !== null) {
      skipped['projection-fail-open'] += 1;
      continue;
    }
    const bounds = workspace.bounds;
    const projectedAreaPixels = (bounds.maxX - bounds.minX) * (bounds.maxY - bounds.minY);
    if (!Number.isFinite(projectedAreaPixels)) {
      skipped['projection-fail-open'] += 1;
      continue;
    }
    if (projectedAreaPixels < minProjectedAreaPixels) {
      skipped['below-projected-area'] += 1;
      continue;
    }
    const item = { candidateIndex, draw, projectedAreaPixels, triangleCount };
    const result = pushTopK(ranked, rankedCapacity, item);
    if (result === 0 || result === 2) skipped['ranking-cap'] += 1;
  }

  ranked.sort(compareRank);

  const selected: ViewerHiZOccluderSelectedRecord[] = [];
  let selectedTriangleCount = 0;
  for (const item of ranked) {
    if (selected.length >= maxSelectedDraws ||
        item.triangleCount > maxSelectedTriangles - selectedTriangleCount) {
      skipped.budget += 1;
      continue;
    }
    selected.push(Object.freeze(item));
    selectedTriangleCount += item.triangleCount;
  }

  const records = Object.freeze(selected);
  return Object.freeze({
    draws: Object.freeze(records.map((entry) => entry.draw)),
    selected: records,
    selectedTriangleCount,
    eligibleOpaqueDrawCount,
    eligibleOpaqueTriangleCount,
    skipped: Object.freeze({ ...skipped }),
  });
}
