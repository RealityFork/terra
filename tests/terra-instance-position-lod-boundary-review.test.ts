import assert from 'node:assert/strict';
import test from 'node:test';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { selectMeshLod } from '../src/terra/geometry/lod.ts';
import { PerInstancePositionLodSelector, transformLocalSphereToCamera } from '../src/terra/geometry/instance-position-lod.ts';
import { ViewerLodDiagnosticCache } from '../src/terra/viewer/geometry/viewer-lod-diagnostic-cache.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

function importedPrepared() {
  const primitive = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb()).primitives[0]!;
  const prepared = adaptAttributeAwareLodSet(prepareAttributeAwareLods(
    adaptStaticPrimitiveForAttributeAwareLod(primitive),
    { targetTriangleCounts: [180, 120, 60] },
  ));
  let radius = 0;
  for (let i = 0; i < primitive.positions.length; i += 3) {
    radius = Math.max(radius, Math.hypot(
      primitive.positions[i]!, primitive.positions[i + 1]!, primitive.positions[i + 2]!,
    ));
  }
  return { prepared, radius };
}

function translatedZ(depth: number): Float64Array {
  const matrix = new Float64Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[14] = -depth;
  return matrix;
}

test('imported-mesh selection changes exactly at the conservative screen-error threshold', () => {
  const { prepared, radius } = importedPrepared();
  const sphere = { center: [0, 0, 0] as const, radius };
  const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 720, nearPlane: 0.1 };
  const matrix = translatedZ(60);
  const probe = new PerInstancePositionLodSelector();
  const measured = probe.select(prepared, sphere, matrix, camera, { pixelTolerance: 100 });
  assert.ok(measured.selection.levelIndex > 0, 'fixture must select a reduced level below 100 px');

  const atBoundary = new PerInstancePositionLodSelector().select(
    prepared, sphere, matrix, camera, { pixelTolerance: measured.selection.screenSpaceErrorBound },
  );
  assert.equal(atBoundary.selection.levelIndex, measured.selection.levelIndex,
    'an error bound equal to the tolerance is accepted');
  assert.ok(atBoundary.selection.screenSpaceErrorBound <= atBoundary.selection.pixelTolerance);

  const belowBoundary = new PerInstancePositionLodSelector().select(
    prepared, sphere, matrix, camera,
    { pixelTolerance: measured.selection.screenSpaceErrorBound * (1 - 8 * Number.EPSILON) },
  );
  assert.ok(belowBoundary.selection.levelIndex < measured.selection.levelIndex,
    'a tolerance just below the bound must refine');
  assert.ok(belowBoundary.selection.screenSpaceErrorBound <= belowBoundary.selection.pixelTolerance);
});

test('a candidate tangent to the near plane fails open to a finer level', () => {
  const { prepared, radius } = importedPrepared();
  assert.ok(prepared.levels.length >= 3);
  const firstReducedError = prepared.levels[1]!.errorBound;
  const camera = {
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: 720,
    nearPlane: 0.1,
    conservativeMaxStretch: 1,
  };
  const sphere = {
    centerX: 0,
    centerY: 0,
    centerDepth: camera.nearPlane + radius + firstReducedError,
    radius,
  };
  const atTangent = selectMeshLod(prepared.lodSet, sphere, camera, { pixelTolerance: 1e12 });
  assert.equal(atTangent.levelIndex, 0);
  assert.equal(atTangent.nearPlaneUnbounded, true);
  assert.equal(atTangent.screenSpaceErrorBound, 0);

  const safelyBeyond = selectMeshLod(
    prepared.lodSet,
    { ...sphere, centerDepth: sphere.centerDepth + 1e-6 },
    camera,
    { pixelTolerance: 1e12 },
  );
  assert.equal(safelyBeyond.levelIndex, 1,
    'the first reduced level becomes selectable once its expanded sphere clears the near plane');
  assert.ok(safelyBeyond.screenSpaceErrorBound <= safelyBeyond.pixelTolerance);
});

test('diagnostic cache invalidates on a representable subpixel camera translation', () => {
  const cache = new ViewerLodDiagnosticCache<number>();
  const prepared = {};
  const sphere = { center: [0, 0, 0] as const, radius: 1 };
  const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 720, nearPlane: 0.1 };
  const options = { pixelTolerance: 2 };
  const matrix = translatedZ(60);
  let computes = 0;
  const compute = () => ++computes;

  assert.equal(cache.getOrCompute(prepared, sphere, matrix, camera, options, compute), 1);
  const moved = matrix.slice();
  moved[14] = matrix[14]! - 1e-13;
  assert.equal(cache.getOrCompute(prepared, sphere, moved, camera, options, compute), 2);
  assert.equal(cache.lastHit, false);
  assert.equal(cache.getOrCompute(prepared, sphere, moved, camera, options, compute), 2);
  assert.equal(cache.lastHit, true);
});

test('camera-space sphere transformation keeps signed nonuniform/sheared imported bounds conservative', () => {
  const { radius } = importedPrepared();
  const matrix = new Float64Array([
    -0.7, 0.2, 0.1, 0,
    1.3, 2.1, -0.4, 0,
    -0.3, 0.6, 0.5, 0,
    5, -3, -80, 1,
  ]);
  const transformed = transformLocalSphereToCamera({ center: [0, 0, 0], radius }, matrix);
  assert.ok(transformed.sphere.radius >= radius * transformed.conservativeMaxStretch);
  assert.ok(Number.isFinite(transformed.sphere.centerDepth));
  assert.ok(transformed.sphere.centerDepth > transformed.sphere.radius);
});
