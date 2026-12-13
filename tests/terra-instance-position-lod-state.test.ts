import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareViewerPositionOnlyLods } from '../src/terra/viewer/geometry/viewer-position-lod.ts';
import {
  InstanceLodSelectionError,
  PerInstancePositionLodSelector,
} from '../src/terra/geometry/instance-position-lod.ts';

function makeGrid(size: number) {
  const positions = new Float32Array(size * size * 3);
  const triangles: number[] = [];
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const offset = (y * size + x) * 3;
      positions[offset] = x - (size - 1) / 2;
      positions[offset + 1] = y - (size - 1) / 2;
      positions[offset + 2] = 0.2 * Math.sin(x * 0.7) * Math.cos(y * 0.6);
    }
  }
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < size - 1; x += 1) {
      const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
      triangles.push(a, b, c, a, c, d);
    }
  }
  return {
    mode: 4,
    positions,
    indices: new Uint32Array(triangles),
    normals: null,
    attributes: { POSITION: { count: size * size, componentsPerElement: 3 } },
  };
}

function prepareGrid(size = 8) {
  const primitive = makeGrid(size);
  const result = prepareViewerPositionOnlyLods(primitive, {
    isStatic: true,
    hasSkin: false,
    hasMorphTargets: false,
  }, [73, 49, 24]);
  assert.equal(result.status, 'prepared');
  if (result.status !== 'prepared') throw new Error(result.detail);
  return { primitive, prepared: result.prepared };
}

function translate(x: number, depth: number): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[12] = x;
  matrix[14] = -depth;
  return matrix;
}

const camera = {
  verticalFovRadians: Math.PI / 3,
  viewportHeightPixels: 600,
  nearPlane: 0.1,
};

test('selectors sharing one prepared set keep per-instance level history isolated', () => {
  const { primitive, prepared } = prepareGrid();
  const sourcePositions = primitive.positions;
  const sourceIndices = primitive.indices;
  const positionsByLevel = prepared.levels.map((level) => level.positions);
  const indicesByLevel = prepared.levels.map((level) => level.indices);

  const probe = new PerInstancePositionLodSelector();
  const nearError = probe.select(
    prepared, { center: [0, 0, 0], radius: 5 }, translate(-6, 20), camera, { pixelTolerance: 1e9 },
  ).selection.screenSpaceErrorBound;
  const farError = probe.select(
    prepared, { center: [0, 0, 0], radius: 5 }, translate(6, 90), camera, { pixelTolerance: 1e9 },
  ).selection.screenSpaceErrorBound;
  const tolerance = Math.sqrt(nearError * farError);

  const firstInstance = new PerInstancePositionLodSelector();
  const secondInstance = new PerInstancePositionLodSelector();
  const near = firstInstance.select(
    prepared, { center: [0, 0, 0], radius: 5 }, translate(-6, 20), camera, { pixelTolerance: tolerance },
  );
  const far = secondInstance.select(
    prepared, { center: [0, 0, 0], radius: 5 }, translate(6, 90), camera, { pixelTolerance: tolerance },
  );
  assert.ok(near.level.triangleCount > far.level.triangleCount);

  const secondLevelBefore = far.selection.levelIndex;
  const nearPlane = firstInstance.select(
    prepared, { center: [0, 0, 0], radius: 5 }, translate(-6, 4), camera, { pixelTolerance: tolerance },
  );
  assert.equal(nearPlane.selection.levelIndex, 0);
  assert.equal(nearPlane.selection.nearPlaneUnbounded, true);
  const secondAgain = secondInstance.select(
    prepared, { center: [0, 0, 0], radius: 5 }, translate(6, 90), camera, { pixelTolerance: tolerance },
  );
  assert.equal(secondAgain.selection.levelIndex, secondLevelBefore,
    'a near-plane selection on instance one must not alter instance two history');

  assert.equal(primitive.positions, sourcePositions);
  assert.equal(primitive.indices, sourceIndices);
  assert.deepEqual(prepared.levels.map((level) => level.positions), positionsByLevel);
  assert.deepEqual(prepared.levels.map((level) => level.indices), indicesByLevel);
  assert.equal(prepared.levels[near.selection.levelIndex]!.positions, near.level.positions);
  assert.equal(prepared.levels[far.selection.levelIndex]!.indices, far.level.indices);
  // This CPU helper reuses the prepared geometry and has no GPU buffer/readback
  // API. Repeated selection above changes only selector state and result objects.
});

test('near-plane guard and replacement set reset level history', () => {
  const { prepared } = prepareGrid();
  const selector = new PerInstancePositionLodSelector();
  const sphere = { center: [0, 0, 0] as const, radius: 5 };
  const coarse = selector.select(prepared, sphere, translate(0, 20), camera, { pixelTolerance: 1e9 });
  assert.ok(coarse.selection.levelIndex > 0);

  const nearPlane = selector.select(prepared, sphere, translate(0, 4), camera, { pixelTolerance: 1e9 });
  assert.equal(nearPlane.selection.levelIndex, 0);
  assert.equal(nearPlane.selection.nearPlaneUnbounded, true);

  const farCoarse = selector.select(prepared, sphere, translate(0, 90), camera, { pixelTolerance: 1e9 });
  assert.equal(farCoarse.selection.levelIndex, prepared.levels.length - 1);
  const triangle = {
    mode: 4,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
    normals: null,
    attributes: { POSITION: { count: 3, componentsPerElement: 3 } },
  };
  const fallback = prepareViewerPositionOnlyLods(triangle, {
    isStatic: true, hasSkin: false, hasMorphTargets: false,
  }, [0]);
  assert.equal(fallback.status, 'fallback');
  if (fallback.status !== 'fallback' || !fallback.prepared) throw new Error('expected source-only prepared set');

  const replacement = selector.select(
    fallback.prepared,
    { center: [0, 0, 0], radius: 1 },
    translate(0, 90),
    camera,
    { pixelTolerance: 1e9 },
  );
  assert.equal(replacement.resetPreviousLevel, true);
  assert.equal(replacement.selection.levelIndex, 0);
});

test('rejects NaN and projective modelView matrices', () => {
  const { prepared } = prepareGrid();
  const selector = new PerInstancePositionLodSelector();
  const sphere = { center: [0, 0, 0] as const, radius: 5 };
  const nanMatrix = translate(0, 20);
  nanMatrix[6] = Number.NaN;
  assert.throws(
    () => selector.select(prepared, sphere, nanMatrix, camera, { pixelTolerance: 1 }),
    InstanceLodSelectionError,
  );

  const projectiveMatrix = translate(0, 20);
  projectiveMatrix[3] = 1e-8;
  assert.throws(
    () => selector.select(prepared, sphere, projectiveMatrix, camera, { pixelTolerance: 1 }),
    /must be affine/,
  );
});
