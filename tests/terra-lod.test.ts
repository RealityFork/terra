import assert from 'node:assert/strict';
import test from 'node:test';
import {
  LodSelectionError,
  selectMeshLod,
  type MeshLodSet,
  type PerspectiveLodCamera,
} from '../src/terra/geometry/lod.ts';

const levels: MeshLodSet = {
  errorSpace: 'world',
  levels: [
    { errorBound: 0, triangleCount: 1200 },
    { errorBound: 1, triangleCount: 500 },
    { errorBound: 4, triangleCount: 100 },
  ],
};
const sphere = { centerX: 0, centerY: 0, centerDepth: 1000, radius: 1 };
const camera: PerspectiveLodCamera = {
  verticalFovRadians: Math.PI / 2,
  viewportHeightPixels: 1000,
  nearPlane: 0.1,
};

test('selects finer levels on approach and the coarsest admissible level at distance', () => {
  const near = selectMeshLod(levels, { ...sphere, centerDepth: 100 }, camera, { pixelTolerance: 3 });
  const far = selectMeshLod(levels, sphere, camera, { pixelTolerance: 3 });

  assert.equal(near.levelIndex, 0);
  assert.equal(far.levelIndex, 2);
  assert.equal(far.triangleCount, 100);
  assert.ok(far.screenSpaceErrorBound <= far.pixelTolerance);
  assert.ok(near.screenSpaceErrorBound <= near.pixelTolerance);
});

test('scales object-space bounds with the caller-supplied conservative max stretch', () => {
  const objectSet: MeshLodSet = {
    errorSpace: 'object',
    levels: [
      { errorBound: 0, triangleCount: 900 },
      { errorBound: 0.5, triangleCount: 400 },
      { errorBound: 2, triangleCount: 50 },
    ],
  };
  const worldSet: MeshLodSet = {
    errorSpace: 'world',
    levels: [
      { errorBound: 0, triangleCount: 900 },
      { errorBound: 1.5, triangleCount: 400 },
      { errorBound: 6, triangleCount: 50 },
    ],
  };
  const transformedCamera = { ...camera, conservativeMaxStretch: 3 };
  const objectSelection = selectMeshLod(objectSet, { ...sphere, centerDepth: 200 }, transformedCamera, {
    pixelTolerance: 5,
  });
  const worldSelection = selectMeshLod(worldSet, { ...sphere, centerDepth: 200 }, camera, {
    pixelTolerance: 5,
  });

  assert.equal(objectSelection.levelIndex, worldSelection.levelIndex);
  assert.equal(objectSelection.levelIndex, 1);
  assert.equal(objectSelection.suppliedErrorBound, 0.5);
  assert.equal(objectSelection.worldSpaceErrorBound, 1.5);
  assert.equal(objectSelection.screenSpaceErrorBound, worldSelection.screenSpaceErrorBound);
  assert.throws(
    () => selectMeshLod(objectSet, sphere, camera, { pixelTolerance: 2 }),
    /conservativeMaxStretch must be a finite non-negative number/,
  );
});

test('accounts for viewport height, vertical FOV, and camera-space off-axis extent', () => {
  const oneLevel: MeshLodSet = {
    errorSpace: 'world',
    levels: [
      { errorBound: 0, triangleCount: 100 },
      { errorBound: 1, triangleCount: 10 },
    ],
  };
  const baseline = selectMeshLod(oneLevel, sphere, camera, { pixelTolerance: 0.75 });
  const tallViewport = selectMeshLod(oneLevel, sphere, {
    ...camera,
    viewportHeightPixels: 2000,
  }, { pixelTolerance: 0.75 });
  const narrowFov = selectMeshLod(oneLevel, sphere, {
    ...camera,
    verticalFovRadians: Math.PI / 3,
  }, { pixelTolerance: 0.75 });
  const offAxis = selectMeshLod(oneLevel, { ...sphere, centerX: 500 }, camera, { pixelTolerance: 0.75 });

  assert.equal(baseline.levelIndex, 1);
  assert.equal(tallViewport.levelIndex, 0);
  assert.equal(narrowFov.levelIndex, 0);
  assert.ok(offAxis.screenSpaceErrorBound > baseline.screenSpaceErrorBound);
});

test('returns an unbounded positive error when an error neighborhood crosses the near plane', () => {
  const nearBound: MeshLodSet = {
    errorSpace: 'world',
    levels: [
      { errorBound: 0, triangleCount: 100 },
      { errorBound: 0.05, triangleCount: 50 },
    ],
  };
  const crossing = selectMeshLod(
    nearBound,
    { centerX: 0, centerY: 0, centerDepth: 1.2, radius: 0.3 },
    { ...camera, nearPlane: 1 },
    { pixelTolerance: 1000 },
  );
  assert.equal(crossing.levelIndex, 0);
  assert.equal(crossing.screenSpaceErrorBound, 0);
  assert.equal(crossing.nearPlaneUnbounded, true);

  const entirelyClipped = selectMeshLod(
    nearBound,
    { centerX: 0, centerY: 0, centerDepth: 0.5, radius: 0.1 },
    { ...camera, nearPlane: 1 },
    { pixelTolerance: 0 },
  );
  assert.equal(entirelyClipped.visible, false);
  assert.equal(entirelyClipped.levelIndex, 1);

  const sourceClippedButErrorExpansionVisible = selectMeshLod(
    nearBound,
    { centerX: 0, centerY: 0, centerDepth: 0.86, radius: 0.1 },
    { ...camera, nearPlane: 1 },
    { pixelTolerance: 1000 },
  );
  assert.equal(sourceClippedButErrorExpansionVisible.levelIndex, 0);
  assert.equal(sourceClippedButErrorExpansionVisible.visible, false);
  assert.equal(sourceClippedButErrorExpansionVisible.nearPlaneUnbounded, true);

  const centerAtCamera = selectMeshLod(
    nearBound,
    { centerX: 0, centerY: 0, centerDepth: 0, radius: 1.1 },
    { ...camera, nearPlane: 1 },
    { pixelTolerance: 1000 },
  );
  assert.equal(centerAtCamera.levelIndex, 0);
  assert.equal(centerAtCamera.visible, true);
  assert.equal(centerAtCamera.nearPlaneUnbounded, true);

  const centerBehindCamera = selectMeshLod(
    nearBound,
    { centerX: 0, centerY: 0, centerDepth: -0.2, radius: 1.4 },
    { ...camera, nearPlane: 1 },
    { pixelTolerance: 1000 },
  );
  assert.equal(centerBehindCamera.levelIndex, 0);
  assert.equal(centerBehindCamera.visible, true);
});

test('hysteresis delays coarsening but never permits a level over pixelTolerance', () => {
  const banded: MeshLodSet = {
    errorSpace: 'world',
    levels: [
      { errorBound: 0, triangleCount: 1000 },
      { errorBound: 0.5, triangleCount: 100 },
    ],
  };
  const view = { ...sphere, centerDepth: 1000 };
  const delayedCoarse = selectMeshLod(banded, view, camera, {
    pixelTolerance: 0.3,
    previousLevelIndex: 0,
    hysteresisPixels: 0.1,
  });
  const heldCoarse = selectMeshLod(banded, view, camera, {
    pixelTolerance: 0.3,
    previousLevelIndex: 1,
    hysteresisPixels: 0.1,
  });
  const forcedFine = selectMeshLod(banded, { ...view, centerDepth: 800 }, camera, {
    pixelTolerance: 0.3,
    previousLevelIndex: 1,
    hysteresisPixels: 0.1,
  });

  assert.equal(delayedCoarse.levelIndex, 0);
  assert.equal(heldCoarse.levelIndex, 1);
  assert.ok(heldCoarse.screenSpaceErrorBound <= heldCoarse.pixelTolerance);
  assert.equal(forcedFine.levelIndex, 0);
  assert.ok(forcedFine.screenSpaceErrorBound <= forcedFine.pixelTolerance);
});

test('rejects invalid level ordering, camera inputs, and thresholds', () => {
  const badErrorOrder: MeshLodSet = {
    errorSpace: 'world',
    levels: [
      { errorBound: 0, triangleCount: 100 },
      { errorBound: 2, triangleCount: 50 },
      { errorBound: 1, triangleCount: 10 },
    ],
  };
  const badTriangles: MeshLodSet = {
    errorSpace: 'world',
    levels: [
      { errorBound: 0, triangleCount: 100 },
      { errorBound: 1, triangleCount: 100 },
    ],
  };
  assert.throws(() => selectMeshLod(badErrorOrder, sphere, camera, { pixelTolerance: 1 }), /monotonic/);
  assert.throws(() => selectMeshLod(badTriangles, sphere, camera, { pixelTolerance: 1 }), /strictly decrease/);
  assert.throws(() => selectMeshLod({ ...levels, levels: [{ errorBound: 0.1, triangleCount: 10 }] }, sphere, camera, {
    pixelTolerance: 1,
  }), /source mesh and must have errorBound 0/);
  assert.throws(() => selectMeshLod(levels, sphere, camera, { pixelTolerance: -1 }), LodSelectionError);
  assert.throws(() => selectMeshLod(levels, sphere, camera, {
    pixelTolerance: 1,
    hysteresisPixels: 1,
  }), /hysteresisPixels must be less than pixelTolerance/);
  assert.throws(() => selectMeshLod(levels, sphere, {
    ...camera,
    verticalFovRadians: Math.PI,
  }, { pixelTolerance: 1 }), /between 0 and PI/);
});
