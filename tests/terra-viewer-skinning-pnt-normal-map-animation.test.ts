import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { skinPntAttributesCpu } from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { prepareViewerSkinnedPntNormalMapPrimitive } from '../src/terra/viewer/animation/viewer-skinning-pnt-normal-map-adapter.ts';
import {
  buildPntAnimatedNormalMapGlbSample,
  buildPntAnimatedNormalMapViewerGlbSample,
} from './support/terra/fixtures/viewer-skinning-pnt-normal-map-animation-fixture.ts';

function assertClose(actual: number, expected: number, message: string, epsilon = 1e-6): void {
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= epsilon,
    message + ': expected ' + expected + ', got ' + actual);
}

test('animated PNT GLB imports embedded normal map and produces moving viewer skin poses with fail-closed parity endpoint', () => {
  const imported = parseSkinnedSceneGLB(buildPntAnimatedNormalMapGlbSample());
  assert.equal(imported.animations.length, 1);
  assert.equal(imported.meshInstances.length, 1);
  const instance = imported.meshInstances[0]!;
  const primitive = instance.primitives[0]!;
  assert.equal(primitive.tangents?.length, primitive.vertexCount * 4);
  assert.equal(primitive.material.textures.normal?.index, 0);
  const prepared = prepareViewerSkinnedPntNormalMapPrimitive(primitive, instance.skin.joints.length);
  assert.equal(prepared.plan.indexCount, 3);

  const pose = createViewerSkinPose(instance.skin, instance.node);
  const clip = imported.animations[0]!;
  clip.update(0);
  const firstMatrices = pose.update().slice();
  const first = skinPntAttributesCpu(prepared.pntSource, firstMatrices);
  clip.update(0.5);
  const middleMatrices = pose.update().slice();
  const middle = skinPntAttributesCpu(prepared.pntSource, middleMatrices);

  assertClose(firstMatrices[12]!, 0, 'initial joint translation x');
  assertClose(middleMatrices[12]!, 0.15, 'middle joint translation x');
  assertClose(middle.positions[0]!, first.positions[0]! + 0.15, 'vertex 0 follows animated joint');
  assertClose(middle.positions[3]!, first.positions[3]! + 0.15, 'vertex 1 follows animated joint');
  assertClose(middle.tangents[3]!, first.tangents[3]!, 'tangent handedness is retained');
  assert.deepEqual(Array.from(middle.normals), Array.from(first.normals));

  clip.update(1);
  const negativeParityMatrices = pose.update().slice();
  assert.ok(negativeParityMatrices[0]! < 0, 'endpoint animation should produce negative joint parity');
  assert.throws(
    () => skinPntAttributesCpu(prepared.pntSource, negativeParityMatrices),
    /negative joint transform parity/,
  );
});

test('viewer animated PNT GLB stays positive-parity at every sampled pose', () => {
  const imported = parseSkinnedSceneGLB(buildPntAnimatedNormalMapViewerGlbSample());
  assert.equal(imported.animations.length, 1);
  const instance = imported.meshInstances[0]!;
  const primitive = instance.primitives[0]!;
  assert.equal(primitive.material.textures.normal?.index, 0);
  const prepared = prepareViewerSkinnedPntNormalMapPrimitive(primitive, instance.skin.joints.length);
  const pose = createViewerSkinPose(instance.skin, instance.node);
  const clip = imported.animations[0]!;

  for (const time of [0, 0.125, 0.25, 0.5, 0.75, 0.875, 1]) {
    clip.update(time);
    const matrices = pose.update().slice();
    assert.ok(matrices[0]! > 0 && matrices[5]! > 0 && matrices[10]! > 0,
      'viewer pose at t=' + time + ' keeps positive joint scale');
    const deformed = skinPntAttributesCpu(prepared.pntSource, matrices);
    assert.ok([...deformed.positions, ...deformed.normals, ...deformed.tangents].every(Number.isFinite),
      'viewer pose at t=' + time + ' produces finite P/N/T');
    assertClose(matrices[12]!, 0.3 * time, 'viewer joint translation at t=' + time);
  }
});
