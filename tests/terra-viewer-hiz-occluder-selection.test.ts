import assert from 'node:assert/strict';
import test from 'node:test';
import {
  selectViewerHiZOccluderSubset,
  ViewerHiZOccluderSelectionError,
  type ViewerHiZOccluderCandidate,
} from '../src/terra/viewer/geometry/viewer-hiz-occluder-selection.ts';
import type { ViewerHiZStaticDepthDraw } from '../src/terra/viewer/geometry/viewer-hiz-depth-prepass.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);
const options = { viewportWidth: 100, viewportHeight: 100, minProjectedAreaPixels: 4 };

function draw(indexCount = 6, patch: Partial<ViewerHiZStaticDepthDraw> = {}): ViewerHiZStaticDepthDraw {
  return {
    visible: true,
    alphaMode: 'OPAQUE',
    doubleSided: true,
    vertexBuffer: {} as GPUBuffer,
    indexBuffer: {} as GPUBuffer,
    indexFormat: 'uint32',
    indexCount,
    modelMatrix: identity,
    ...patch,
  };
}
function candidate(
  bounds: readonly [readonly [number, number, number], readonly [number, number, number]],
  indexCount = 6,
  patch: Partial<ViewerHiZStaticDepthDraw> = {},
): ViewerHiZOccluderCandidate {
  return {
    draw: draw(indexCount, patch),
    worldBounds: { min: bounds[0], max: bounds[1] },
  };
}

test('selects only current visible OPAQUE draws with conservative in-viewport bounds above the pixel threshold', () => {
  const hidden = candidate([[-0.8, -0.8, 0.4], [0.8, 0.8, 0.6]], 6, { visible: false });
  const blend = candidate([[-0.8, -0.8, 0.4], [0.8, 0.8, 0.6]], 6, { alphaMode: 'BLEND' });
  const mask = candidate([[-0.8, -0.8, 0.4], [0.8, 0.8, 0.6]], 6, { alphaMode: 'MASK' });
  const outside = candidate([[1.1, -0.2, 0.4], [1.3, 0.2, 0.6]]);
  const tiny = candidate([[-0.01, -0.01, 0.4], [0.01, 0.01, 0.6]]);
  const large = candidate([[-0.7, -0.5, 0.4], [0.7, 0.5, 0.6]]);
  const input = [hidden, blend, mask, outside, tiny, large, large];

  const result = selectViewerHiZOccluderSubset(input, identity, options);
  assert.deepEqual(result.draws, [large.draw]);
  assert.equal(result.selected[0]!.candidateIndex, 5);
  assert.equal(result.eligibleOpaqueDrawCount, 3);
  assert.equal(result.eligibleOpaqueTriangleCount, 6);
  assert.deepEqual(result.skipped, {
    duplicate: 1,
    'not-visible': 1,
    'non-opaque': 2,
    'invalid-draw': 0,
    'projection-fail-open': 1,
    'below-projected-area': 1,
    'ranking-cap': 0,
    budget: 0,
  });
});

test('ranks large projected occluders first and enforces draw and triangle caps', () => {
  const tooManyTrianglesForBudget = candidate([[-0.95, -0.95, 0.4], [0.95, 0.95, 0.6]], 36);
  const first = candidate([[-0.8, -0.8, 0.4], [0.8, 0.8, 0.6]], 18);
  const second = candidate([[-0.6, -0.6, 0.4], [0.6, 0.6, 0.6]], 12);
  const third = candidate([[-0.4, -0.4, 0.4], [0.4, 0.4, 0.6]], 6);
  const result = selectViewerHiZOccluderSubset(
    [tooManyTrianglesForBudget, third, second, first],
    identity,
    { ...options, maxSelectedDraws: 2, maxSelectedTriangles: 10 },
  );
  assert.deepEqual(result.selected.map((item) => item.candidateIndex), [3, 2]);
  assert.deepEqual(result.draws, [first.draw, second.draw]);
  assert.equal(result.selectedTriangleCount, 10);
  assert.equal(result.skipped.budget, 2);
});

test('bounded top-K keeps the largest projected occluders and counts omitted candidates', () => {
  const candidates = Array.from({ length: 40 }, (_, index) => {
    const halfExtent = 0.1 + index * 0.02;
    return candidate([[-halfExtent, -halfExtent, 0.4], [halfExtent, halfExtent, 0.6]]);
  });
  const result = selectViewerHiZOccluderSubset(candidates, identity, {
    ...options,
    minProjectedAreaPixels: 0,
    maxSelectedDraws: 1,
    maxSelectedTriangles: 10,
  });
  assert.equal(result.selected[0]!.candidateIndex, 39);
  assert.equal(result.draws[0], candidates[39]!.draw);
  assert.equal(result.skipped['ranking-cap'], 7);
  assert.equal(result.selected.length, 1);
});

test('projection failures, near-plane crossings, and malformed draws are never selected as occluders', () => {
  const near = candidate([[-0.5, -0.5, -0.1], [0.5, 0.5, 0.2]]);
  const numeric = candidate([[Number.NaN, -0.5, 0.4], [0.5, 0.5, 0.6]]);
  const malformed = candidate([[-0.5, -0.5, 0.4], [0.5, 0.5, 0.6]], 5);
  const good = candidate([[-0.5, -0.5, 0.4], [0.5, 0.5, 0.6]]);
  const result = selectViewerHiZOccluderSubset([near, numeric, malformed, good], identity, options);
  assert.deepEqual(result.draws, [good.draw]);
  assert.equal(result.skipped['projection-fail-open'], 2);
  assert.equal(result.skipped['invalid-draw'], 1);
});

test('selected output contains only references to source depth draws and does not modify candidate matrices', () => {
  const model = Float32Array.from(identity);
  const item = draw(9, { modelMatrix: model });
  const skipped = draw(30, { alphaMode: 'BLEND' });
  const candidates: ViewerHiZOccluderCandidate[] = [
    { draw: item, worldBounds: { min: [-0.5, -0.5, 0.3], max: [0.5, 0.5, 0.7] } },
    { draw: skipped, worldBounds: { min: [-0.9, -0.9, 0.3], max: [0.9, 0.9, 0.7] } },
  ];
  const snapshot = Array.from(model);
  const result = selectViewerHiZOccluderSubset(candidates, identity, options);
  assert.equal(result.draws[0], item);
  assert.equal(result.selected[0]!.draw, item);
  assert.deepEqual(Array.from(model), snapshot);
  assert.equal(candidates.length, 2); // color-draw inputs remain the caller's full list
});

test('rejects unbounded counts and malformed options before selection', () => {
  assert.throws(
    () => selectViewerHiZOccluderSubset([], identity, { ...options, maxSelectedDraws: 0 }),
    ViewerHiZOccluderSelectionError,
  );
  assert.throws(
    () => selectViewerHiZOccluderSubset([], identity, { ...options, maxSelectedTriangles: 10_000_001 }),
    ViewerHiZOccluderSelectionError,
  );
  assert.throws(
    () => selectViewerHiZOccluderSubset([], identity, { ...options, minProjectedAreaPixels: -1 }),
    ViewerHiZOccluderSelectionError,
  );
});
