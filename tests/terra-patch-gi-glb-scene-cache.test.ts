import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { createTerraPatchGiGlbSceneController, type TerraPatchGiSurfaceSample } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import {
  snapshotTerraPatchGiGlbSceneFingerprint,
  TerraPatchGiGlbSceneGeometryCache,
  TERRA_PATCH_GI_GLB_SCENE_CACHE_MAX_SIGNATURE_BYTES,
} from '../src/terra/gi/patch/patch-gi-glb-scene-cache.ts';

function parsedScene(): StaticSceneGLB {
  return parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
}
function light(x = 0) {
  return { kind: 'point' as const, light: {
    position: [x, 0, 0] as const,
    intensity: [8, 6, 4] as const,
  } };
}
function makeController() {
  return createTerraPatchGiGlbSceneController({
    historyWeight: 0.7,
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });
}
function samplesFor(scene: StaticSceneGLB): TerraPatchGiSurfaceSample[] {
  return prepareViewerPatchGiScene(scene).patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ],
    normal: patch.normal,
  }));
}

test('real GLB geometry and direct-radiance snapshots are reused until their inputs change', () => {
  const scene = parsedScene();
  const samples = samplesFor(scene);
  const controller = makeController();
  try {
    const first = controller.evaluate(scene, samples, { directLight: light() });
    const stable = controller.evaluate(scene, samples, { directLight: light() });
    assert.deepEqual([...stable.sourcePatchRadiance], [...first.sourcePatchRadiance]);
    assert.deepEqual([...stable.currentOneBounceRadiance], [...first.currentOneBounceRadiance]);
    assert.equal(stable.usedTemporalHistory, true);
    assert.equal(stable.blockerCount, first.blockerCount);
    assert.deepEqual(controller.scenePreparationStats, {
      geometryPreparations: 1,
      geometryCacheHits: 1,
      uncachedPreparations: 0,
      revision: 1,
      directRadianceEvaluations: 1,
      directRadianceCacheHits: 1,
    });

    const movedLight = controller.evaluate(scene, samples, { directLight: light(0.4) });
    assert.equal(movedLight.usedTemporalHistory, false);
    assert.notDeepEqual([...movedLight.sourcePatchRadiance], [...stable.sourcePatchRadiance]);
    assert.deepEqual(controller.scenePreparationStats, {
      geometryPreparations: 1,
      geometryCacheHits: 2,
      uncachedPreparations: 0,
      revision: 1,
      directRadianceEvaluations: 2,
      directRadianceCacheHits: 1,
    });

    controller.invalidate();
    const resetSameGeometry = controller.evaluate(scene, samples, { directLight: light(0.4) });
    assert.equal(resetSameGeometry.usedTemporalHistory, false);
    assert.equal(controller.scenePreparationStats.geometryPreparations, 1);
    assert.equal(controller.scenePreparationStats.directRadianceEvaluations, 2);
    assert.equal(controller.scenePreparationStats.directRadianceCacheHits, 2);
  } finally {
    controller.dispose();
  }
});

test('in-place world transform, vertex position, and transport material edits rebuild geometry and invalidate history', () => {
  const scene = parsedScene();
  const samples = samplesFor(scene);
  const controller = makeController();
  try {
    controller.evaluate(scene, samples, { directLight: light() });
    const stable = controller.evaluate(scene, samples, { directLight: light() });
    assert.equal(stable.usedTemporalHistory, true);

    const node = scene.scene.meshInstances[0]!.node;
    const local = node.localMatrix;
    local[12] = Math.fround(local[12]! + 0.25);
    node.setLocalMatrix(local);
    node.updateWorldMatrix(true);
    const moved = controller.evaluate(scene, samples, { directLight: light() });
    assert.equal(moved.usedTemporalHistory, false);
    assert.notDeepEqual([...moved.blockerTriangles[0]!.a], [...stable.blockerTriangles[0]!.a]);

    const primitive = scene.primitives.find(item => item.indices.length >= 3)!;
    primitive.positions[0] = Math.fround(primitive.positions[0]! + 0.125);
    const movedVertex = controller.evaluate(scene, samples, { directLight: light() });
    assert.equal(movedVertex.usedTemporalHistory, false);

    const materialIndex = primitive.materialIndex;
    assert.notEqual(materialIndex, undefined);
    const material = scene.materials[materialIndex!]!;
    material.emissiveFactor[0] = Math.fround(material.emissiveFactor[0]! * 0.5);
    const changedMaterial = controller.evaluate(scene, samples, { directLight: light() });
    assert.equal(changedMaterial.usedTemporalHistory, false);
    assert.notDeepEqual([...changedMaterial.sourcePatchRadiance], [...movedVertex.sourcePatchRadiance]);

    const stats = controller.scenePreparationStats;
    assert.equal(stats.geometryPreparations, 4);
    assert.ok(stats.geometryCacheHits >= 1);
    assert.equal(stats.directRadianceEvaluations, 4);
    assert.equal(stats.revision, 4);
  } finally {
    controller.dispose();
  }
});

test('cached geometry and returned frame vectors are deeply immutable', () => {
  const scene = parsedScene();
  const cache = new TerraPatchGiGlbSceneGeometryCache();
  const cached = cache.prepare(scene);
  const patch = cached.geometry.patches[0]!;
  const blocker = cached.geometry.blockerTriangles[0]!;
  assert.ok(Object.isFrozen(cached.geometry.patches));
  assert.ok(Object.isFrozen(patch));
  assert.ok(Object.isFrozen(patch.center));
  assert.ok(Object.isFrozen(patch.radiance));
  assert.ok(Object.isFrozen(cached.geometry.blockerTriangles));
  assert.ok(Object.isFrozen(blocker.a));
  assert.equal(Reflect.set(patch.center as number[], 0, 999), false);
  assert.equal(Reflect.set(blocker.a as number[], 0, 999), false);
  assert.equal(cache.prepare(scene).geometry, cached.geometry);
  cache.dispose();

  const controller = makeController();
  try {
    const frame = controller.evaluate(scene, samplesFor(scene), { directLight: light() });
    assert.ok(Object.isFrozen(frame.patches[0]!.radiance));
    assert.equal(Reflect.set(frame.patches[0]!.radiance as number[], 0, 999), false);
  } finally {
    controller.dispose();
  }
});

test('cache fingerprint is exact for selected world geometry/material values and stays bounded', () => {
  const first = parsedScene();
  const cache = new TerraPatchGiGlbSceneGeometryCache();
  const a = snapshotTerraPatchGiGlbSceneFingerprint(first);
  assert.ok(a);
  assert.ok(a.byteLength <= TERRA_PATCH_GI_GLB_SCENE_CACHE_MAX_SIGNATURE_BYTES);
  const preparedA = cache.prepare(first);
  const identical = parsedScene();
  const preparedSame = cache.prepare(identical);
  assert.equal(preparedSame.geometry, preparedA.geometry);
  assert.equal(cache.stats.geometryPreparations, 1);
  assert.equal(cache.stats.geometryCacheHits, 1);

  const materialChanged = parsedScene();
  materialChanged.materials[0]!.roughnessFactor = Math.fround(materialChanged.materials[0]!.roughnessFactor * 0.5);
  const b = snapshotTerraPatchGiGlbSceneFingerprint(materialChanged);
  assert.ok(b);
  assert.notDeepEqual([...a], [...b]);
  assert.notEqual(cache.prepare(materialChanged).geometry, preparedA.geometry);
  assert.equal(cache.stats.geometryPreparations, 2);
  cache.dispose();
});

test('oversized fingerprints bypass caching without suppressing material-change invalidation', () => {
  const scene = parsedScene();
  const material = scene.materials[0]!;
  const oversizedBaseColor = new Float32Array(
    TERRA_PATCH_GI_GLB_SCENE_CACHE_MAX_SIGNATURE_BYTES / Float64Array.BYTES_PER_ELEMENT + 1,
  );
  oversizedBaseColor.set(material.baseColorFactor);
  material.baseColorFactor = oversizedBaseColor;
  const samples = samplesFor(scene);
  const controller = makeController();
  try {
    const first = controller.evaluate(scene, samples, { directLight: light() });
    assert.equal(controller.scenePreparationStats.uncachedPreparations, 1);

    material.emissiveFactor[0] = Math.fround(material.emissiveFactor[0]! * 0.25);
    const changed = controller.evaluate(scene, samples, { directLight: light() });

    assert.notDeepEqual([...changed.sourcePatchRadiance], [...first.sourcePatchRadiance]);
    assert.equal(controller.scenePreparationStats.geometryPreparations, 2);
    assert.equal(controller.scenePreparationStats.directRadianceEvaluations, 2);
    assert.equal(controller.scenePreparationStats.revision, 2);
  } finally {
    controller.dispose();
  }
});
