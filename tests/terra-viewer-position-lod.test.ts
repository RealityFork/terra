import assert from 'node:assert/strict';
import test from 'node:test';
import {
  prepareViewerPositionOnlyLods,
  VIEWER_LOD_MAX_COARSER_LEVELS,
  type ViewerPositionLodFallback,
} from '../src/terra/viewer/geometry/viewer-position-lod.ts';
import type { ViewerLodEligibilityContext } from '../src/terra/viewer/geometry/viewer-lod-eligibility.ts';

const context: ViewerLodEligibilityContext = {
  isStatic: true,
  hasSkin: false,
  hasMorphTargets: false,
};

function grid(size: number, extraAttributes: Record<string, unknown> = {}) {
  const positions = new Float32Array(size * size * 3);
  const triangles: number[] = [];
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const vertex = y * size + x;
    positions[vertex * 3] = x;
    positions[vertex * 3 + 1] = y;
  }
  for (let y = 0; y < size - 1; y += 1) for (let x = 0; x < size - 1; x += 1) {
    const a = y * size + x, b = a + 1, d = (y + 1) * size + x, c = d + 1;
    triangles.push(a, b, c, a, c, d);
  }
  const attributes = {
    POSITION: { count: size * size, componentsPerElement: 3 },
    ...extraAttributes,
  };
  return {
    mode: 4,
    positions,
    indices: new Uint32Array(triangles),
    normals: null,
    attributes,
  };
}

function fallback(result: ReturnType<typeof prepareViewerPositionOnlyLods>): ViewerPositionLodFallback {
  assert.equal(result.status, 'fallback');
  return result as ViewerPositionLodFallback;
}

test('prepares real reductions and preserves the exact source level and source arrays', () => {
  const primitive = grid(8);
  const originalPositions = primitive.positions.slice();
  const originalIndices = primitive.indices.slice();
  const originalAttributes = structuredClone(primitive.attributes);

  const result = prepareViewerPositionOnlyLods(primitive, context, [73, 49]);
  assert.equal(result.status, 'prepared');
  if (result.status !== 'prepared') return;
  assert.equal(result.prepared.levels.length, 3);
  assert.equal(result.prepared.levels[0]!.positions, primitive.positions);
  assert.equal(result.prepared.levels[0]!.indices, primitive.indices);
  assert.equal(result.prepared.levels[0]!.triangleCount, primitive.indices.length / 3);
  assert.equal(result.prepared.levels[0]!.errorBound, 0);
  assert.ok(result.prepared.levels[1]!.triangleCount < result.prepared.levels[0]!.triangleCount);
  assert.ok(result.prepared.levels[2]!.triangleCount < result.prepared.levels[1]!.triangleCount);
  assert.deepEqual(primitive.positions, originalPositions);
  assert.deepEqual(primitive.indices, originalIndices);
  assert.deepEqual(primitive.attributes, originalAttributes);
});

test('falls back to original triangles when no legal collapse reduces the mesh', () => {
  const primitive = grid(2);
  const result = fallback(prepareViewerPositionOnlyLods(primitive, context, [0]));
  assert.equal(result.reason, 'no-triangle-reduction');
  assert.equal(result.sourcePrimitive, primitive);
  assert.ok(result.prepared);
  assert.equal(result.prepared.levels.length, 1);
  assert.equal(result.prepared.levels[0]!.positions, primitive.positions);
  assert.equal(result.prepared.levels[0]!.indices, primitive.indices);
  assert.equal(result.prepared.levels[0]!.triangleCount, 2);
});

test('falls back to original triangles when simplification throws on invalid topology', () => {
  const primitive = {
    mode: 4,
    positions: new Float32Array([0, 0, 0, 0, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
    normals: null,
    attributes: { POSITION: { count: 3, componentsPerElement: 3 } },
  };
  const result = fallback(prepareViewerPositionOnlyLods(primitive, context, [0]));
  assert.equal(result.reason, 'preparation-failed');
  assert.ok(result.detail.length > 0);
  assert.equal(result.prepared?.levels[0]?.positions, primitive.positions);
  assert.equal(result.prepared?.levels[0]?.indices, primitive.indices);
});

test('skips attributed geometry and leaves its attributes and source triangles untouched', () => {
  const uvValues = new Float64Array([0, 0, 1, 0, 0, 1]);
  const primitive = grid(2, {
    TEXCOORD_0: { count: 4, componentsPerElement: 2, values: uvValues },
  });
  const attributes = primitive.attributes;
  const positions = primitive.positions;
  const indices = primitive.indices;
  const result = fallback(prepareViewerPositionOnlyLods(primitive, context, [0]));
  assert.equal(result.reason, 'ineligible');
  assert.equal(result.eligibility?.eligible, false);
  if (result.eligibility?.eligible === false) {
    assert.equal(result.eligibility.reason, 'attributes-not-position-only');
  }
  assert.equal(result.sourcePrimitive, primitive);
  assert.equal(primitive.attributes, attributes);
  assert.equal(primitive.positions, positions);
  assert.equal(primitive.indices, indices);
  assert.equal(result.prepared?.levels[0]?.positions, positions);
  assert.equal(result.prepared?.levels[0]?.indices, indices);
  assert.deepEqual(primitive.attributes.TEXCOORD_0.values, uvValues);
});

test('bounds target count and source mesh size before simplification', () => {
  const primitive = grid(2);
  const manyTargets = Array.from({ length: VIEWER_LOD_MAX_COARSER_LEVELS + 1 }, (_, index) => index);
  assert.equal(
    fallback(prepareViewerPositionOnlyLods(primitive, context, manyTargets)).reason,
    'level-limit-exceeded',
  );

  const tooManyVertices = grid(129);
  assert.equal(
    fallback(prepareViewerPositionOnlyLods(tooManyVertices, context, [0])).reason,
    'input-limit-exceeded',
  );
});

test('returns a source-preserving fallback for invalid requests and malformed primitives', () => {
  const primitive = grid(3);
  const invalidRequest = fallback(prepareViewerPositionOnlyLods(primitive, context, [100]));
  assert.equal(invalidRequest.reason, 'preparation-failed');
  assert.equal(invalidRequest.prepared?.levels[0]?.positions, primitive.positions);
  assert.equal(invalidRequest.prepared?.levels[0]?.indices, primitive.indices);

  const malformed = fallback(prepareViewerPositionOnlyLods(null, context, []));
  assert.equal(malformed.reason, 'ineligible');
  assert.equal(malformed.prepared, null);
});
