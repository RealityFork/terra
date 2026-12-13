import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { viewerAttributeAwareLodSphere, viewerAttributeAwareLodTargets } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { buildPublicGpuLodScaleGlb } from './terra-public-gpu-lod-scale-fixture.ts';

test('scale GLB has bounded shared geometry, 5.12M triangle-instances, and reducible levels', () => {
  const bytes = buildPublicGpuLodScaleGlb();
  const scene = parseStaticSceneGLB(bytes, undefined, { textureHandling: 'external' });
  assert.equal(scene.primitives.length, 1);
  assert.equal(scene.scene.meshInstances.length, 1024);
  const primitive = scene.primitives[0]!;
  assert.equal(primitive.positions.length / 3, 2601);
  assert.equal(primitive.indices.length / 3, 5000);
  assert.equal(scene.scene.meshInstances.reduce((sum, instance) => sum +
    scene.primitives.filter(item => item.meshIndex === instance.meshIndex)
      .reduce((count, item) => count + item.indices.length / 3, 0), 0), 5_120_000);
  const clustered = prepareGltfClusterScene(scene, { maxInstanceClusters: 65_536 });
  assert.equal(clustered.clusters.length, 40_960);
  const result = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive),
    { targetTriangleCounts: viewerAttributeAwareLodTargets(5000, 'public-coarse') });
  assert.equal(result.status, 'prepared');
  assert.deepEqual(result.levels.map(level => level.triangleCount), [5000, 4750, 4000, 2500, 1250]);
  assert.equal(result.levels.length, 5);
  for (let index = 1; index < result.levels.length; index++) {
    assert.ok(result.levels[index]!.objectSpaceErrorBound >= result.levels[index - 1]!.objectSpaceErrorBound);
  }
  const prepared = adaptAttributeAwareLodSet(result);
  const sphere = viewerAttributeAwareLodSphere(primitive.positions);
  const camera = { verticalFovRadians: 1, viewportHeightPixels: 256, nearPlane: 0.1 };
  const matrix = (depth: number) => new Float32Array([2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, -depth, 1]);
  const select = (depth: number) => new PerInstancePositionLodSelector().select(prepared, sphere, matrix(depth),
    camera, { pixelTolerance: 2, hysteresisPixels: 0 });
  const near = select(6), far = select(500);
  assert.equal(near.selection.levelIndex, 0, 'near-plane intersection retains source');
  assert.ok(far.selection.levelIndex > 0, 'far non-uniform instance can reduce');
  assert.ok(far.selection.screenSpaceErrorBound <= 2, 'selected geometric error respects tolerance');
});
