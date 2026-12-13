import assert from 'node:assert/strict';
import test from 'node:test';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { assessViewerAttributeAwareLodEligibility } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

function localSphereRadius(positions: Float32Array): number {
  let radius = 0;
  for (let offset = 0; offset < positions.length; offset += 3) {
    radius = Math.max(radius, Math.hypot(positions[offset]!, positions[offset + 1]!, positions[offset + 2]!));
  }
  return radius;
}

function selectLevel(
  selector: PerInstancePositionLodSelector,
  prepared: ReturnType<typeof adaptAttributeAwareLodSet>,
  worldMatrix: Float32Array,
  radius: number,
  pixelTolerance: number,
) {
  return selector.select(prepared, { center: [0, 0, 0], radius }, worldMatrix, {
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: 600,
    nearPlane: 0.1,
  }, { pixelTolerance });
}

test('production GLB loader → adapter → simplifier → per-instance selector keeps shared source data intact', () => {
  const loaded = parseAnimatedSceneGLB(buildSharedAttributeAwareLodGlb());
  assert.equal(loaded.animations.length, 0);
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 2);
  const primitive = loaded.primitives[0]!;
  const instanceA = loaded.scene.meshInstances[0]!;
  const instanceB = loaded.scene.meshInstances[1]!;
  assert.equal(instanceA.meshIndex, primitive.meshIndex);
  assert.equal(instanceB.meshIndex, primitive.meshIndex);
  assert.notStrictEqual(instanceA.node, instanceB.node);
  assert.equal(instanceA.node.worldMatrix[14], -18);
  assert.equal(instanceB.node.worldMatrix[14], -60);

  const sourcePositions = primitive.positions.slice();
  const sourceIndices = primitive.indices.slice();
  const sourceAttributes = Object.fromEntries(
    Object.entries(primitive.attributes).map(([name, attribute]) => [name, attribute.values.slice()]),
  );
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const eligibility = assessViewerAttributeAwareLodEligibility({
    primitive,
    material: null,
    isStatic: true,
    hasAnimation: loaded.animations.length > 0,
    hasSkin: false,
    morphTargetCount: 0,
    sourceAttributesAreStable: true,
    requestedTargets: [180, 120, 60],
    instanceCount: loaded.scene.meshInstances.length,
  });
  assert.equal(eligibility.eligible, true, eligibility.reasons.join(', '));
  const sourceTriangleCount = input.indices.length / 3;
  const prepared = prepareAttributeAwareLods(input, {
    targetTriangleCounts: [180, 120, 60].filter((target) => target < sourceTriangleCount),
  });
  assert.equal(prepared.status, 'prepared');
  const selectorSet = adaptAttributeAwareLodSet(prepared);
  assert.ok(selectorSet.levels.length > 1);

  let pixelTolerance: number | undefined;
  for (let tolerance = 0.1; tolerance <= 1000; tolerance *= 1.5) {
    const near = selectLevel(
      new PerInstancePositionLodSelector(), selectorSet, instanceA.node.worldMatrix,
      localSphereRadius(primitive.positions), tolerance,
    );
    const far = selectLevel(
      new PerInstancePositionLodSelector(), selectorSet, instanceB.node.worldMatrix,
      localSphereRadius(primitive.positions), tolerance,
    );
    if (near.selection.levelIndex < far.selection.levelIndex) {
      pixelTolerance = tolerance;
      break;
    }
  }
  assert.notEqual(pixelTolerance, undefined, 'two imported instances at different depths must select different LOD levels');
  const near = selectLevel(
    new PerInstancePositionLodSelector(), selectorSet, instanceA.node.worldMatrix,
    localSphereRadius(primitive.positions), pixelTolerance!,
  );
  const far = selectLevel(
    new PerInstancePositionLodSelector(), selectorSet, instanceB.node.worldMatrix,
    localSphereRadius(primitive.positions), pixelTolerance!,
  );
  assert.ok(near.selection.levelIndex < far.selection.levelIndex);

  assert.deepEqual(primitive.positions, sourcePositions);
  assert.deepEqual(primitive.indices, sourceIndices);
  for (const [name, values] of Object.entries(sourceAttributes)) {
    assert.deepEqual(primitive.attributes[name]!.values, values);
  }
});
