import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AttributeAwareInstanceLodAdapterError,
  adaptAttributeAwareLodSet,
} from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { prepareAttributeAwareLods, type PreparedAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';
import {
  createAttributeAwareUploadedLevelStatus,
  formatAttributeAwareUploadedLevelStatus,
  verifyAttributeAwareInstanceLodScenario,
} from './terra-attribute-aware-instance-lod-gpu.browser.ts';

function prepare() {
  const fixture = createAttributeAwareLodFixture(12);
  const source = prepareAttributeAwareLods(fixture.input, { targetTriangleCounts: [180, 120, 60] });
  return { fixture, source, adapted: adaptAttributeAwareLodSet(source) };
}
function sphereRadius(positions: Float32Array): number {
  let radius = 0;
  for (let i = 0; i < positions.length; i += 3) {
    radius = Math.max(radius, Math.hypot(positions[i]!, positions[i + 1]!, positions[i + 2]!));
  }
  return radius;
}
function modelView(distance: number, x = 0): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[12] = x;
  matrix[14] = -distance;
  return matrix;
}
function select(
  selector: PerInstancePositionLodSelector,
  adapted: ReturnType<typeof adaptAttributeAwareLodSet>,
  radius: number,
  distance: number,
  pixelTolerance: number,
  height = 600,
) {
  return selector.select(adapted, { center: [0, 0, 0], radius }, modelView(distance), {
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: height,
    nearPlane: 0.1,
  }, { pixelTolerance });
}

test('adapter preserves matching position and attribute levels with bounded monotonic metadata', () => {
  const { source, adapted } = prepare();
  assert.equal(adapted.levels.length, source.levels.length);
  assert.equal(adapted.lodSet.errorSpace, 'object');
  assert.equal(adapted.lodSet.levels.length, source.levels.length);
  assert.deepEqual(adapted.attempts, []);
  for (let i = 0; i < source.levels.length; i += 1) {
    assert.equal(adapted.levels[i]!.positions, source.levels[i]!.positions);
    assert.equal(adapted.levels[i]!.indices, source.levels[i]!.indices);
    assert.equal(adapted.levels[i]!.triangleCount, source.levels[i]!.triangleCount);
    assert.equal(adapted.lodSet.levels[i]!.triangleCount, source.levels[i]!.triangleCount);
    assert.equal(adapted.lodSet.levels[i]!.errorBound, source.levels[i]!.objectSpaceErrorBound);
    assert.equal(adapted.levels[i]!.indices.length / 3, adapted.levels[i]!.triangleCount);
    assert.equal(source.levels[i]!.attributes.NORMAL!.length, source.levels[i]!.positions.length);
    assert.equal(source.levels[i]!.attributes.TEXCOORD_0!.length, source.levels[i]!.positions.length / 3 * 2);
    assert.equal(source.levels[i]!.attributes.COLOR_0!.length, source.levels[i]!.positions.length / 3 * 4);
  }
});

test('independent per-instance selectors choose by distance and near-plane crossing forces source', () => {
  const { fixture, adapted } = prepare();
  const radius = sphereRadius(fixture.input.positions);
  let chosenTolerance: number | undefined;
  let nearIndex = -1, farIndex = -1;
  for (let tolerance = 0.1; tolerance <= 1000; tolerance *= 1.5) {
    const near = select(new PerInstancePositionLodSelector(), adapted, radius, 18, tolerance);
    const far = select(new PerInstancePositionLodSelector(), adapted, radius, 60, tolerance);
    if (near.selection.levelIndex < far.selection.levelIndex) {
      chosenTolerance = tolerance;
      nearIndex = near.selection.levelIndex;
      farIndex = far.selection.levelIndex;
      break;
    }
  }
  assert.notEqual(chosenTolerance, undefined, 'fixture must select a coarser far instance');
  assert.ok(nearIndex < farIndex);

  const nearSelector = new PerInstancePositionLodSelector();
  const farSelector = new PerInstancePositionLodSelector();
  const near = select(nearSelector, adapted, radius, 18, chosenTolerance!);
  const far = select(farSelector, adapted, radius, 60, chosenTolerance!);
  assert.ok(near.selection.levelIndex < far.selection.levelIndex);
  const farBefore = farSelector.select(adapted, { center: [0, 0, 0], radius }, modelView(60), {
    verticalFovRadians: Math.PI / 3, viewportHeightPixels: 600, nearPlane: 0.1,
  }, { pixelTolerance: chosenTolerance! });
  const movedNear = select(nearSelector, adapted, radius, 2, chosenTolerance!);
  assert.equal(movedNear.selection.levelIndex, 0);
  assert.equal(movedNear.selection.nearPlaneUnbounded, true);
  assert.equal(farBefore.selection.levelIndex, far.selection.levelIndex, 'near selector movement must not change the far selector');
});

test('adapter rejects malformed triangles, unsupported attributes, bad bounds, and excess levels', () => {
  const { source } = prepare();
  const base = adaptAttributeAwareLodSet(source);
  const malformedTriangles = {
    ...source,
    levels: source.levels.map((level, index) => index === 1 ? { ...level, triangleCount: level.triangleCount + 1 } : level),
  } as PreparedAttributeAwareLodSet;
  assert.throws(() => adaptAttributeAwareLodSet(malformedTriangles), AttributeAwareInstanceLodAdapterError);

  const malformedBounds = {
    ...source,
    levels: source.levels.map((level, index) => index === 1 ? { ...level, objectSpaceErrorBound: -1 } : level),
  } as PreparedAttributeAwareLodSet;
  assert.throws(() => adaptAttributeAwareLodSet(malformedBounds), /nonconservative|nonmonotonic/);

  const malformedAttribute = {
    ...source,
    levels: source.levels.map((level, index) => index === 1
      ? { ...level, attributes: { ...level.attributes, JOINTS_0: new Float32Array(4) } as never }
      : level),
  } as PreparedAttributeAwareLodSet;
  assert.throws(() => adaptAttributeAwareLodSet(malformedAttribute), /unsupported attribute JOINTS_0/);

  const excess = {
    ...source,
    levels: Array.from({ length: 9 }, (_, index) => source.levels[Math.min(index, source.levels.length - 1)]!),
  } as PreparedAttributeAwareLodSet;
  assert.throws(() => adaptAttributeAwareLodSet(excess), /invalid level/);
  assert.equal(base.levels.length, source.levels.length);
});

test('browser scenario preuploads matching attribute levels and verifies near/far plus near-plane selection', () => {
  const scenario = verifyAttributeAwareInstanceLodScenario(560);
  assert.equal(scenario.source.status, 'prepared');
  assert.equal(scenario.prepared.levels.length, scenario.source.levels.length);
  assert.ok(scenario.nearSelection.selection.levelIndex < scenario.farSelection.selection.levelIndex);
  assert.equal(scenario.nearPlaneSelection.selection.levelIndex, 0);
  assert.equal(scenario.nearPlaneSelection.selection.nearPlaneUnbounded, true);
  for (let index = 0; index < scenario.source.levels.length; index += 1) {
    const sourceLevel = scenario.source.levels[index]!;
    const selectorLevel = scenario.prepared.levels[index]!;
    assert.equal(sourceLevel.triangleCount, selectorLevel.triangleCount);
    assert.equal(sourceLevel.indices.length, selectorLevel.indices.length);
    assert.equal(sourceLevel.attributes.NORMAL!.length, sourceLevel.positions.length);
    assert.equal(sourceLevel.attributes.TEXCOORD_0!.length, sourceLevel.positions.length / 3 * 2);
    assert.equal(sourceLevel.attributes.COLOR_0!.length, sourceLevel.positions.length / 3 * 4);
  }
});

test('browser status formatter maps objectSpaceErrorBound and never formats an undefined bound', () => {
  const scenario = verifyAttributeAwareInstanceLodScenario(560);
  const statusLevels = scenario.source.levels.map(createAttributeAwareUploadedLevelStatus);
  for (let index = 0; index < statusLevels.length; index += 1) {
    assert.equal(statusLevels[index]!.triangleCount, scenario.source.levels[index]!.triangleCount);
    assert.equal(statusLevels[index]!.errorBound, scenario.source.levels[index]!.objectSpaceErrorBound);
    assert.ok(Number.isFinite(statusLevels[index]!.errorBound));
  }
  const selectedIndex = scenario.farSelection.selection.levelIndex;
  const line = formatAttributeAwareUploadedLevelStatus(
    'Far instance',
    selectedIndex,
    statusLevels[selectedIndex]!,
    scenario.farSelection.selection.screenSpaceErrorBound,
    scenario.farSelection.selection.nearPlaneUnbounded,
  );
  assert.match(line, /^Far instance: level \d+, \d+ triangles, error \d/);
  assert.match(line, /object units, screen bound .* px/);
  assert.throws(
    () => formatAttributeAwareUploadedLevelStatus('Broken', 1, { triangleCount: 2, errorBound: undefined as never }, 0, false),
    /invalid attribute-aware LOD status/,
  );
});
