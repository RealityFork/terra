import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CascadedShadowError,
  computeCascadedShadowSplits,
  fitPerspectiveCascadeToDirectionalLight,
  type CascadedShadowVec3,
  type PerspectiveShadowCamera,
} from '../src/terra/lighting/shadows/cascaded-shadow.ts';

function camera(overrides: Partial<PerspectiveShadowCamera> = {}): PerspectiveShadowCamera {
  return {
    position: [3, 2, 7],
    forward: [0, 0, -1],
    up: [0, 1, 0],
    verticalFovRadians: Math.PI / 3,
    aspect: 16 / 9,
    nearDistance: 0.1,
    farDistance: 100,
    ...overrides,
  };
}
function fit(
  view: PerspectiveShadowCamera = camera(),
  nearDistance = view.nearDistance,
  farDistance = view.farDistance,
  width = 1024,
  height = 1024,
) {
  return fitPerspectiveCascadeToDirectionalLight(view, [0.4, -1, 0.25], {
    nearDistance, farDistance, width, height, lightDepthPadding: 12,
  });
}
function transform(matrix: Float32Array, point: CascadedShadowVec3): readonly [number, number, number] {
  const x = point[0], y = point[1], z = point[2];
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

test('practical splits preserve endpoints, increase strictly and blend uniform/logarithmic distributions', () => {
  const uniform = computeCascadedShadowSplits({
    nearDistance: 1, farDistance: 65, cascadeCount: 4, logarithmicBlend: 0,
  });
  assert.deepEqual(uniform.boundaries, [1, 17, 33, 49, 65]);
  assert.deepEqual(uniform.ranges.map(range => [range.nearDistance, range.farDistance]), [
    [1, 17], [17, 33], [33, 49], [49, 65],
  ]);

  const logarithmic = computeCascadedShadowSplits({
    nearDistance: 1, farDistance: 81, cascadeCount: 4, logarithmicBlend: 1,
  });
  const expectedLogarithmic = [1, 3, 9, 27, 81];
  for (let index = 0; index < expectedLogarithmic.length; index += 1) {
    assert.ok(Math.abs(logarithmic.boundaries[index]! - expectedLogarithmic[index]!) < 1e-12);
  }

  const blended = computeCascadedShadowSplits({
    nearDistance: 0.1, farDistance: 1000, cascadeCount: 4, logarithmicBlend: 0.5,
  });
  assert.equal(blended.boundaries[0], 0.1);
  assert.equal(blended.boundaries.at(-1), 1000);
  assert.equal(blended.ranges.length, 4);
  for (let index = 1; index < blended.boundaries.length; index += 1) {
    assert.ok(blended.boundaries[index]! > blended.boundaries[index - 1]!);
  }
  assert.ok(blended.boundaries[1]! < 250.075, 'log blend should allocate a shorter first cascade than uniform');
});

test('one cascade returns exactly the finite camera interval', () => {
  const result = computeCascadedShadowSplits({
    nearDistance: 0.25, farDistance: 300, cascadeCount: 1, logarithmicBlend: 0.7,
  });
  assert.deepEqual(result.boundaries, [0.25, 300]);
  assert.deepEqual(result.ranges, [{ index: 0, nearDistance: 0.25, farDistance: 300 }]);
});

test('texel-snapped light-space projection encloses every perspective slice corner', () => {
  const view = camera();
  const fitted = fit(view, 2, 25, 1536, 1024);
  const bounds = fitted.lightSpaceBounds;
  assert.ok(bounds.minX < bounds.maxX);
  assert.ok(bounds.minY < bounds.maxY);
  assert.ok(bounds.minDepth < bounds.maxDepth);
  assert.ok(fitted.texelWorldSizeX > 0 && fitted.texelWorldSizeY > 0);
  assert.equal(fitted.frustumCorners.length, 8);
  for (const corner of fitted.frustumCorners) {
    const clip = transform(fitted.lightViewProjection, corner);
    assert.ok(clip[0] >= -1.00001 && clip[0] <= 1.00001, 'corner must remain inside clip X');
    assert.ok(clip[1] >= -1.00001 && clip[1] <= 1.00001, 'corner must remain inside clip Y');
    assert.ok(clip[2] >= -0.00001 && clip[2] <= 1.00001, 'corner depth must use WebGPU [0,1]');
  }
});

test('sub-texel camera translation leaves snapped XY projection unchanged', () => {
  const baseCamera = camera();
  const base = fit(baseCamera, 1, 20, 2048, 2048);
  const middle = (1 + 20) * 0.5;
  const center: CascadedShadowVec3 = [
    baseCamera.position[0] + baseCamera.forward[0] * middle,
    baseCamera.position[1] + baseCamera.forward[1] * middle,
    baseCamera.position[2] + baseCamera.forward[2] * middle,
  ];
  const centerCoordinate = center[0] * base.lightRight[0] + center[1] * base.lightRight[1] + center[2] * base.lightRight[2];
  const offsetFromGrid = centerCoordinate - base.snappedCenterX;
  const amount = (base.texelWorldSizeX * 0.5 - Math.abs(offsetFromGrid)) * 0.25;
  assert.ok(amount > 0, 'chosen base camera must leave room inside its current texel');
  const shiftedPosition: CascadedShadowVec3 = [
    baseCamera.position[0] + base.lightRight[0] * amount,
    baseCamera.position[1] + base.lightRight[1] * amount,
    baseCamera.position[2] + base.lightRight[2] * amount,
  ];
  const shifted = fit(camera({ position: shiftedPosition }), 1, 20, 2048, 2048);
  assert.equal(shifted.snappedCenterX, base.snappedCenterX);
  assert.equal(shifted.snappedCenterY, base.snappedCenterY);
  for (const index of [0, 1, 4, 5, 8, 9, 12, 13]) {
    assert.ok(Math.abs(shifted.lightViewProjection[index]! - base.lightViewProjection[index]!) < 1e-7,
      'the light-space XY transform should not jitter inside a texel');
  }

  const movedByMoreThanHalfTexel = (base.texelWorldSizeX * 0.5 - offsetFromGrid) + base.texelWorldSizeX * 0.2;
  const advancedPosition: CascadedShadowVec3 = [
    baseCamera.position[0] + base.lightRight[0] * movedByMoreThanHalfTexel,
    baseCamera.position[1] + base.lightRight[1] * movedByMoreThanHalfTexel,
    baseCamera.position[2] + base.lightRight[2] * movedByMoreThanHalfTexel,
  ];
  const advanced = fit(camera({ position: advancedPosition }), 1, 20, 2048, 2048);
  assert.notEqual(advanced.snappedCenterX, base.snappedCenterX, 'crossing the snap threshold should advance the grid center');
});

test('each cascade uses a stable light basis while its fitted XY extent follows its own slice', () => {
  const view = camera();
  const first = fit(view, 0.1, 12);
  const second = fit(view, 12, 35);
  assert.deepEqual(first.lightRight, second.lightRight);
  assert.deepEqual(first.lightUp, second.lightUp);
  assert.ok(first.radius < second.radius, 'the farther cascade has a wider frustum slice');
  assert.notDeepEqual(
    [first.lightSpaceBounds.minDepth, first.lightSpaceBounds.maxDepth],
    [second.lightSpaceBounds.minDepth, second.lightSpaceBounds.maxDepth],
  );
});

test('validates cascade count, split interval, FOV, basis, map size and padding', () => {
  const badSplit = (overrides: Record<string, number>) => assert.throws(
    () => computeCascadedShadowSplits({
      nearDistance: 1, farDistance: 100, cascadeCount: 4, logarithmicBlend: 0.5, ...overrides,
    }),
    CascadedShadowError,
  );
  badSplit({ nearDistance: 0 });
  badSplit({ farDistance: 1 });
  badSplit({ cascadeCount: 0 });
  badSplit({ cascadeCount: 9 });
  badSplit({ logarithmicBlend: -0.01 });
  badSplit({ logarithmicBlend: 1.01 });
  badSplit({ nearDistance: 1, farDistance: 1 + Number.EPSILON, cascadeCount: 8 });

  assert.throws(() => fit(camera({ verticalFovRadians: 0 })), CascadedShadowError);
  assert.throws(() => fit(camera({ aspect: 0 })), CascadedShadowError);
  assert.throws(() => fit(camera({ forward: [0, 1, 0], up: [0, 2, 0] })), /must not be parallel/);
  assert.throws(() => fit(camera(), 0.05, 10), /within the camera near\/far range/);
  assert.throws(() => fit(camera(), 2, 1), /farDistance must be greater/);
  assert.throws(() => fitPerspectiveCascadeToDirectionalLight(camera(), [0, 0, 0], {
    nearDistance: 1, farDistance: 10, width: 1024, height: 1024,
  }), /lightDirection must be nonzero/);
  assert.throws(() => fitPerspectiveCascadeToDirectionalLight(camera(), [0, 1, 0], {
    nearDistance: 1, farDistance: 10, width: 1, height: 1024,
  }), /shadow dimensions/);
  assert.throws(() => fitPerspectiveCascadeToDirectionalLight(camera(), [0, 1, 0], {
    nearDistance: 1, farDistance: 10, width: 8193, height: 1024,
  }), /shadow dimensions/);
  assert.throws(() => fitPerspectiveCascadeToDirectionalLight(camera(), [0, 1, 0], {
    nearDistance: 1, farDistance: 10, width: 1024, height: 1024, lightDepthPadding: -1,
  }), /lightDepthPadding/);
});
