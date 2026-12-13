import assert from 'node:assert/strict';
import test from 'node:test';
import { fitPerspectiveCascadeToDirectionalLight, type PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import {
  expandCascadeForCasterAabbs,
  TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION,
  type CascadedShadowWorldAabb,
} from '../src/terra/lighting/shadows/cascaded-shadow-caster-expansion.ts';

const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  verticalFovRadians: Math.PI / 2,
  aspect: 1,
  nearDistance: 0.1,
  farDistance: 10,
};

function makeFit() {
  return fitPerspectiveCascadeToDirectionalLight(camera, [0, 0, -1], {
    nearDistance: 1,
    farDistance: 5,
    width: 256,
    height: 256,
  });
}
function aabb(min: readonly [number, number, number], max: readonly [number, number, number]): CascadedShadowWorldAabb {
  return { min, max };
}
function clipPoint(matrix: Float32Array, point: readonly [number, number, number]): readonly [number, number, number] {
  const [x, y, z] = point;
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

test('expands only for an upstream caster whose projected ray footprint intersects the receiver slice', () => {
  const original = makeFit();
  const result = expandCascadeForCasterAabbs(original, [
    aabb([-0.25, -0.25, 2], [0.25, 0.25, 3]),
    aabb([100, 100, 2], [101, 101, 3]),
    aabb([-0.25, -0.25, -7], [0.25, 0.25, -6]),
  ]);
  assert.deepEqual(result.includedCasterIndices, [0]);
  assert.equal(result.testedCasterCount, 3);
  assert.equal(result.expanded, true);
  assert.ok(result.fit.lightSpaceBounds.minDepth < original.lightSpaceBounds.minDepth);
  assert.ok(result.fit.lightSpaceBounds.maxX >= original.lightSpaceBounds.maxX);
});

test('expands XY to cover all corners of a known off-camera AABB whose shadow rays can hit the slice', () => {
  const original = makeFit();
  const offCamera = aabb([-20, -0.25, 2], [0.25, 0.25, 3]);
  const result = expandCascadeForCasterAabbs(original, [offCamera]);
  assert.deepEqual(result.includedCasterIndices, [0]);
  assert.ok(result.fit.lightSpaceBounds.minX < original.lightSpaceBounds.minX);
  assert.ok(result.fit.lightSpaceBounds.minDepth < original.lightSpaceBounds.minDepth);

  const bounds = result.fit.lightSpaceBounds;
  for (let corner = 0; corner < 8; corner += 1) {
    const point: readonly [number, number, number] = [
      corner & 1 ? offCamera.max[0] : offCamera.min[0],
      corner & 2 ? offCamera.max[1] : offCamera.min[1],
      corner & 4 ? offCamera.max[2] : offCamera.min[2],
    ];
    const clip = clipPoint(result.fit.lightViewProjection, point);
    assert.ok(clip[0] >= -1.00001 && clip[0] <= 1.00001, 'expanded caster corner fits clip X');
    assert.ok(clip[1] >= -1.00001 && clip[1] <= 1.00001, 'expanded caster corner fits clip Y');
    assert.ok(clip[2] >= -0.00001 && clip[2] <= 1.00001, 'expanded caster corner fits WebGPU depth');
  }
  for (const receiver of original.frustumCorners) {
    const clip = clipPoint(result.fit.lightViewProjection, receiver);
    assert.ok(clip[0] >= -1.00001 && clip[0] <= 1.00001, 'receiver corner remains in clip X');
    assert.ok(clip[1] >= -1.00001 && clip[1] <= 1.00001, 'receiver corner remains in clip Y');
    assert.ok(clip[2] >= -0.00001 && clip[2] <= 1.00001, 'receiver corner remains in clip depth');
  }
});

test('returns the original fit when no projected caster ray can reach the camera slice', () => {
  const original = makeFit();
  const result = expandCascadeForCasterAabbs(original, [
    aabb([20, 20, 2], [21, 21, 3]),
    aabb([-0.5, -0.5, -20], [0.5, 0.5, -10]),
  ]);
  assert.equal(result.fit, original);
  assert.deepEqual(result.includedCasterIndices, []);
  assert.equal(result.expanded, false);
});

test('rejects large-coordinate caster fits that Float32 clip arithmetic cannot represent safely', () => {
  const largeCamera: PerspectiveShadowCamera = {
    position: [1e9, 3e8, -2e8],
    forward: [0, 0, -1],
    up: [0, 1, 0],
    verticalFovRadians: Math.PI / 2,
    aspect: 1,
    nearDistance: 0.1,
    farDistance: 20,
  };
  const largeFit = fitPerspectiveCascadeToDirectionalLight(largeCamera, [0, 0, -1], {
    nearDistance: 1, farDistance: 5, width: 256, height: 256,
  });
  assert.throws(() => expandCascadeForCasterAabbs(largeFit, [
    aabb([999999996, 299999999.8, -199999998], [1000000004, 300000000.2, -199999997]),
  ]), /Float32 matrix cannot conservatively represent/);
});

test('uses projected convex regions and supports degenerate point/line AABBs', () => {
  const original = makeFit();
  const point = aabb([0, 0, 2], [0, 0, 2]);
  const line = aabb([0, -0.5, 2], [0, 0.5, 2]);
  const result = expandCascadeForCasterAabbs(original, [point, line]);
  assert.deepEqual(result.includedCasterIndices, [0, 1]);
  assert.ok(result.fit.lightSpaceBounds.minDepth < original.lightSpaceBounds.minDepth);
});

test('rejects malformed fits/AABBs and bounds scratch work by caster count', () => {
  const fit = makeFit();
  assert.throws(() => expandCascadeForCasterAabbs(fit, [
    aabb([2, 0, 1], [1, 1, 2]),
  ]), /min must not exceed max/);
  assert.throws(() => expandCascadeForCasterAabbs(fit, [
    aabb([0, 0, Number.NaN], [1, 1, 2]),
  ]), /finite/);
  const tooMany = Array.from({ length: TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION + 1 }, () => aabb([0, 0, 2], [0, 0, 2]));
  assert.throws(() => expandCascadeForCasterAabbs(fit, tooMany), /4096-item/);
  assert.throws(() => expandCascadeForCasterAabbs({ ...fit, frustumCorners: [] }, []), /eight receiver/);
});
