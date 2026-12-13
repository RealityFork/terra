import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeCascadedShadowSplits,
  fitPerspectiveCascadeToDirectionalLight,
  type CascadedShadowVec3,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import {
  computeCascadedShadowBlendRanges,
  fitCascadedShadowBlendMaps,
} from '../src/terra/lighting/shadows/cascaded-shadow-blend-fit.ts';

const view: PerspectiveShadowCamera = {
  position: [3, 2, 7],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3,
  aspect: 16 / 9,
  nearDistance: 0.1,
  farDistance: 100,
};
const splitConfig = {
  nearDistance: view.nearDistance,
  farDistance: view.farDistance,
  cascadeCount: 3,
  logarithmicBlend: 0.5,
} as const;
const light: CascadedShadowVec3 = [0.4, -1, 0.25];

function transform(matrix: Float32Array, point: CascadedShadowVec3): readonly [number, number, number] {
  const x = point[0], y = point[1], z = point[2];
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

test('zero overlap retains the exact hard split intervals and fitted matrices', () => {
  const hard = computeCascadedShadowSplits(splitConfig);
  const prepared = fitCascadedShadowBlendMaps(view, light, {
    ...splitConfig, width: 1024, height: 512, lightDepthPadding: 12, overlapFraction: 0,
  });
  assert.deepEqual(prepared.receiverRanges, hard.ranges);
  assert.deepEqual(prepared.halfWidths, [0, 0]);
  const baselineFits = hard.ranges.map(range => fitPerspectiveCascadeToDirectionalLight(view, light, {
    width: 1024, height: 512, nearDistance: range.nearDistance,
    farDistance: range.farDistance, lightDepthPadding: 12,
  }));
  assert.equal(prepared.fits.length, baselineFits.length);
  for (let index = 0; index < baselineFits.length; index += 1) {
    const actual = new Uint8Array(prepared.fits[index]!.lightViewProjection.buffer);
    const expected = new Uint8Array(baselineFits[index]!.lightViewProjection.buffer);
    assert.deepEqual(actual, expected, 'zero-overlap matrix bytes must match the hard-split fit');
  }
});

test('blend bands are fully contained by both neighboring receiver slices without holes', () => {
  const overlapFraction = 0.4;
  const prepared = fitCascadedShadowBlendMaps(view, light, {
    ...splitConfig,
    width: 1536,
    height: 1024,
    lightDepthPadding: 12,
    overlapFraction,
  });
  const { splits, halfWidths, receiverRanges, fits } = prepared;
  assert.equal(receiverRanges.length, splitConfig.cascadeCount);
  assert.equal(fits.length, splitConfig.cascadeCount);
  assert.equal(halfWidths.length, splitConfig.cascadeCount - 1);
  assert.equal(receiverRanges[0]!.nearDistance, splits.boundaries[0]);
  assert.equal(receiverRanges.at(-1)!.farDistance, splits.boundaries.at(-1));

  for (let index = 0; index < receiverRanges.length - 1; index += 1) {
    const split = Math.fround(splits.boundaries[index + 1]!);
    const previous = Math.fround(splits.boundaries[index]!);
    const next = Math.fround(splits.boundaries[index + 2]!);
    const expectedHalf = Math.fround(
      Math.fround(Math.fround(overlapFraction) * 0.5) *
      Math.min(Math.fround(split - previous), Math.fround(next - split)),
    );
    const half = halfWidths[index]!;
    assert.equal(half, expectedHalf, 'range overlap must use the same Float32 band as WGSL');
    assert.ok(half > 0);
    const bandNear = Math.fround(split - half);
    const bandFar = Math.fround(split + half);
    const lower = receiverRanges[index]!;
    const upper = receiverRanges[index + 1]!;
    assert.ok(lower.nearDistance <= bandNear && lower.farDistance >= bandFar,
      'lower map must contain the full blend band');
    assert.ok(upper.nearDistance <= bandNear && upper.farDistance >= bandFar,
      'upper map must contain the full blend band');
    assert.ok(lower.farDistance >= upper.nearDistance,
      'neighboring ranges must overlap or touch, never leave a depth gap');
    assert.ok(lower.farDistance > split && upper.nearDistance < split,
      'both maps must extend across the hard split');
  }
});

test('fitted expanded maps contain their entire perspective-slice corners in WebGPU clip bounds', () => {
  const prepared = fitCascadedShadowBlendMaps(view, light, {
    ...splitConfig,
    width: 1024,
    height: 1024,
    lightDepthPadding: 8,
    overlapFraction: 0.5,
  });
  for (let index = 0; index < prepared.fits.length; index += 1) {
    const fit = prepared.fits[index]!;
    assert.equal(fit.nearDistance, prepared.receiverRanges[index]!.nearDistance);
    assert.equal(fit.farDistance, prepared.receiverRanges[index]!.farDistance);
    for (const corner of fit.frustumCorners) {
      const clip = transform(fit.lightViewProjection, corner);
      assert.ok(clip[0] >= -1.00002 && clip[0] <= 1.00002, 'slice corner remains within clip X');
      assert.ok(clip[1] >= -1.00002 && clip[1] <= 1.00002, 'slice corner remains within clip Y');
      assert.ok(clip[2] >= -0.00002 && clip[2] <= 1.00002, 'slice corner remains within WebGPU [0,1] depth');
    }
  }
});

test('bounded overlap rejects invalid fractions and unrepresentable Float32 split order', () => {
  assert.throws(() => computeCascadedShadowBlendRanges(splitConfig, -0.001), /overlapFraction/);
  assert.throws(() => computeCascadedShadowBlendRanges(splitConfig, 0.5001), /overlapFraction/);
  assert.throws(() => computeCascadedShadowBlendRanges(splitConfig, Number.NaN), /overlapFraction/);
  assert.throws(() => computeCascadedShadowBlendRanges({
    nearDistance: 1,
    farDistance: 1 + 1e-7,
    cascadeCount: 2,
    logarithmicBlend: 0,
  }, 0.25), /Float32/);
});
