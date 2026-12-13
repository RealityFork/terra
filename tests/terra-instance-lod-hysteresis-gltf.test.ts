import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { InstanceLodHysteresisSelector } from '../src/terra/geometry/instance-lod-hysteresis.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';

function sphereRadius(positions: Float32Array): number {
  let radius = 0;
  for (let offset = 0; offset < positions.length; offset += 3) {
    radius = Math.max(radius, Math.hypot(positions[offset]!, positions[offset + 1]!, positions[offset + 2]!));
  }
  return radius;
}

function placeAtDistance(node: { localMatrix: Float32Array; setLocalMatrix(value: ArrayLike<number>): unknown; getWorldMatrix(): Float32Array }, distance: number): Float32Array {
  const local = node.localMatrix;
  local[14] = -distance;
  node.setLocalMatrix(local);
  return node.getWorldMatrix();
}

test('actual imported GLB keeps hysteresis across threshold jitter, refines on hard error, and resets on camera cut', () => {
  const loaded = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 2);
  const primitive = loaded.primitives[0]!;
  const adapted = adaptAttributeAwareLodSet(prepareAttributeAwareLods(
    adaptStaticPrimitiveForAttributeAwareLod(primitive),
    { targetTriangleCounts: [180, 120, 60] },
  ));
  assert.equal(adapted.levels.length, 4);
  const radius = sphereRadius(primitive.positions);
  const meshNode = loaded.scene.meshInstances[0]!.node;
  const sceneIdentity = {};
  const cameraIdentity = {};
  const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 600, nearPlane: 0.1 };
  const context = {
    sceneIdentity,
    cameraIdentity,
    cameraDiscontinuityGeneration: 0,
    viewportWidth: 800,
    viewportHeight: 600,
  };
  const hysteresis = new InstanceLodHysteresisSelector();
  // At 46 the coarsest measured error is within 80 px but above the 72 px entry threshold.
  const jitterDistance = 46;
  const sequence = [jitterDistance, 49, jitterDistance, 44];
  const observed: number[] = [];
  const errors: number[] = [];
  for (const distance of sequence) {
    const modelView = placeAtDistance(meshNode, distance);
    const selected = hysteresis.select(
      adapted,
      { center: [0, 0, 0], radius },
      modelView,
      camera,
      context,
      { pixelTolerance: 80, hysteresisPixels: 8 },
    );
    observed.push(selected.selection.levelIndex);
    errors.push(selected.selection.screenSpaceErrorBound);
    assert.ok(selected.selection.screenSpaceErrorBound <= selected.selection.pixelTolerance);
  }

  assert.deepEqual(observed, [1, 3, 3, 1]);
  assert.ok(errors[1]! <= 72, 'coarsening enters only below tolerance minus the 8px margin');
  assert.ok(errors[2]! <= 80, 'retained coarse level still obeys the hard pixel bound');
  assert.equal(
    new PerInstancePositionLodSelector().select(
      adapted,
      { center: [0, 0, 0], radius },
      placeAtDistance(meshNode, jitterDistance),
      camera,
      { pixelTolerance: 80 },
    ).selection.levelIndex,
    3,
    'the stateless selector crosses the threshold during the same jitter interval',
  );

  const cut = hysteresis.select(
    adapted,
    { center: [0, 0, 0], radius },
    placeAtDistance(meshNode, jitterDistance),
    camera,
    { ...context, cameraDiscontinuityGeneration: 1 },
    { pixelTolerance: 80, hysteresisPixels: 8 },
  );
  assert.equal(cut.resetReason, 'camera');
  assert.equal(cut.selection.levelIndex, 1);
  assert.ok(cut.selection.screenSpaceErrorBound <= 80);
});
