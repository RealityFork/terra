import assert from 'node:assert/strict';
import test from 'node:test';
import { InstanceLodHysteresisSelector } from '../src/terra/geometry/instance-lod-hysteresis.ts';
import type { PreparedPositionLodSet } from '../src/terra/geometry/mesh-lod-preparation.ts';

function prepared(): PreparedPositionLodSet {
  const levels = [
    { errorBound: 0, triangleCount: 3 },
    { errorBound: 0.05, triangleCount: 2 },
    { errorBound: 0.1, triangleCount: 1 },
  ];
  const geometries = levels.map((level) => ({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array(Array.from({ length: level.triangleCount * 3 }, (_, index) => index % 3)),
    triangleCount: level.triangleCount,
    errorBound: level.errorBound,
    requestedTargetTriangleCount: null,
    targetReached: true,
  }));
  return {
    lodSet: { errorSpace: 'object', levels },
    levels: geometries,
    attempts: [],
  };
}

function matrixAt(distance: number): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[14] = -distance;
  return matrix;
}

function select(
  selector: InstanceLodHysteresisSelector,
  input: {
    prepared?: PreparedPositionLodSet;
    scene?: object;
    cameraIdentity?: object;
    cameraGeneration?: number;
    width?: number;
    height?: number;
    fov?: number;
    near?: number;
    distance: number;
    tolerance?: number;
    hysteresis?: number;
  },
) {
  const source = input.prepared ?? preparedSet;
  const height = input.height ?? 600;
  return selector.select(
    source,
    { center: [0, 0, 0], radius: 0 },
    matrixAt(input.distance),
    {
      verticalFovRadians: input.fov ?? Math.PI / 3,
      viewportHeightPixels: height,
      nearPlane: input.near ?? 0.1,
    },
    {
      sceneIdentity: input.scene ?? sceneIdentity,
      cameraIdentity: input.cameraIdentity ?? cameraIdentity,
      cameraDiscontinuityGeneration: input.cameraGeneration ?? 0,
      viewportWidth: input.width ?? 800,
      viewportHeight: height,
    },
    { pixelTolerance: input.tolerance ?? 5, hysteresisPixels: input.hysteresis ?? 1 },
  );
}

const preparedSet = prepared();
const sceneIdentity = {};
const cameraIdentity = {};

test('coarsening waits for safety margin while refinement happens at the hard bound', () => {
  const selector = new InstanceLodHysteresisSelector();

  const atThreshold = select(selector, { distance: 10.5 });
  assert.equal(atThreshold.selection.levelIndex, 1,
    'fresh coarse entry waits until its error is at least one pixel below tolerance');
  assert.ok(atThreshold.selection.screenSpaceErrorBound <= atThreshold.selection.pixelTolerance);

  const safelyFar = select(selector, { distance: 14 });
  assert.equal(safelyFar.selection.levelIndex, 2);
  assert.ok(safelyFar.selection.screenSpaceErrorBound <= 4);

  const oscillatingNear = select(selector, { distance: 10.8 });
  assert.equal(oscillatingNear.selection.levelIndex, 2,
    'the previous coarse level is retained while still under the hard tolerance');
  assert.ok(oscillatingNear.selection.screenSpaceErrorBound <= 5);

  const overHardLimit = select(selector, { distance: 10.5 });
  assert.equal(overHardLimit.selection.levelIndex, 1,
    'a coarser level over tolerance is refined immediately');
  assert.ok(overHardLimit.selection.screenSpaceErrorBound <= overHardLimit.selection.pixelTolerance);

  const backInsideBand = select(selector, { distance: 10.8 });
  assert.equal(backInsideBand.selection.levelIndex, 1,
    'coarsening is not re-entered until the safety margin is satisfied');
  assert.ok(backInsideBand.selection.screenSpaceErrorBound <= backInsideBand.selection.pixelTolerance);
});

test('scene, viewport, camera discontinuity, projection, and prepared-set changes reset history', () => {
  const selector = new InstanceLodHysteresisSelector();
  assert.equal(select(selector, { distance: 14 }).selection.levelIndex, 2);

  const sceneChanged = select(selector, { distance: 10.5, scene: {} });
  assert.equal(sceneChanged.resetReason, 'scene');
  assert.equal(sceneChanged.selection.levelIndex, 1);

  assert.equal(select(selector, { distance: 14 }).selection.levelIndex, 2);
  const resized = select(selector, { distance: 10.5, width: 1024 });
  assert.equal(resized.resetReason, 'viewport');
  assert.equal(resized.selection.levelIndex, 1);

  assert.equal(select(selector, { distance: 14 }).selection.levelIndex, 2);
  const cameraCut = select(selector, { distance: 10.5, cameraGeneration: 1 });
  assert.equal(cameraCut.resetReason, 'camera');
  assert.equal(cameraCut.selection.levelIndex, 1);

  assert.equal(select(selector, { distance: 14 }).selection.levelIndex, 2);
  const changedProjection = select(selector, { distance: 10.5, fov: Math.PI / 2 });
  assert.equal(changedProjection.resetReason, 'projection');
  assert.ok(changedProjection.selection.screenSpaceErrorBound <= 5);

  assert.equal(select(selector, { distance: 14 }).selection.levelIndex, 2);
  const changedSet = select(selector, { distance: 10.5, prepared: prepared() });
  assert.equal(changedSet.resetReason, 'prepared-set');
  assert.equal(changedSet.selection.levelIndex, 1);
});

test('invalid context and unbounded hysteresis are rejected without retaining stale selection', () => {
  const selector = new InstanceLodHysteresisSelector();
  assert.equal(select(selector, { distance: 14 }).selection.levelIndex, 2);
  assert.throws(
    () => select(selector, { distance: 14, tolerance: 2, hysteresis: 2 }),
    /outside the bounded hysteresis contract/,
  );
  const afterFailure = select(selector, { distance: 10.8 });
  assert.equal(afterFailure.resetReason, 'initial');
  assert.equal(afterFailure.selection.levelIndex, 1);
  assert.throws(
    () => selector.select(preparedSet, { center: [0, 0, 0], radius: 0 }, matrixAt(10), {
      verticalFovRadians: Math.PI / 3, viewportHeightPixels: 600, nearPlane: 0.1,
    }, {
      sceneIdentity, cameraIdentity, cameraDiscontinuityGeneration: 0,
      viewportWidth: 800, viewportHeight: 601,
    }, { pixelTolerance: 5, hysteresisPixels: 1 }),
    /match the current viewport height/,
  );
});
