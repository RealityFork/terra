import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import {
  createTerraPatchGiGlbSceneController,
  type TerraPatchGiSurfaceSample,
} from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import { solveTerraDiffusePatchGiCpu, type TerraDiffusePatch } from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

function parsedScene(): StaticSceneGLB {
  return parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
}

function light(x = 0) {
  return {
    kind: 'point' as const,
    light: { position: [x, 0, 0] as const, intensity: [8, 6, 4] as const },
  };
}

function makeController() {
  return createTerraPatchGiGlbSceneController({
    historyWeight: 0.75,
    spatialFilter: { radius: 4, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 4, minNormalDot: -0.25 },
  });
}

function samplesFor(scene: StaticSceneGLB): TerraPatchGiSurfaceSample[] {
  const patches = prepareViewerPatchGiScene(scene).patches;
  return patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ],
    normal: patch.normal,
  }));
}

function energy(values: Float32Array): number {
  return values.reduce((sum, value) => sum + value, 0);
}

test('scene controller snapshots one selected GLB and runs full solve through surface interpolation', () => {
  const scene = parsedScene();
  const controller = makeController();
  try {
    const result = controller.evaluate(scene, samplesFor(scene), { directLight: light() });
    assert.equal(result.frameIndex, 0);
    assert.equal(result.sceneIndex, scene.scene.sceneIndex);
    assert.equal(result.patchCount, result.patches.length);
    assert.equal(result.blockerCount, result.blockerTriangles.length);
    assert.equal(result.sampling, 'full');
    assert.equal(result.usedTemporalHistory, false);
    assert.ok(result.patchCount > 0 && result.blockerCount > 0);
    assert.ok(result.hasOutgoingSource);
    assert.ok(result.currentOneBounceRadiance.every(Number.isFinite));
    assert.ok(result.filteredOneBounceRadiance.every(Number.isFinite));
    assert.equal(result.surfaceIndirectRadiance.length, result.surfaceSampleCount * 3);
    assert.ok(result.surfaceIndirectRadiance.every(Number.isFinite));
    assert.ok(energy(result.surfaceIndirectRadiance) > 0, 'real GLB samples should receive a nonzero indirect value');
    assert.ok(energy(result.currentOneBounceRadiance) > 0);
    assert.deepEqual(
      [...result.currentOneBounceRadiance],
      [...solveTerraDiffusePatchGiCpu(result.patches, result.blockerTriangles)],
      'all stages must use the same immutable world-space frame snapshot',
    );
  } finally {
    controller.dispose();
  }
});

test('light and selected geometry changes reject old temporal history; sample seed alone does not', () => {
  const scene = parsedScene();
  const controller = makeController();
  try {
    const first = controller.evaluate(scene, samplesFor(scene), {
      directLight: light(), samplesPerReceiver: 4, seed: 10,
    });
    const nextSeed = controller.evaluate(scene, samplesFor(scene), {
      directLight: light(), samplesPerReceiver: 4, seed: 11,
    });
    const movedLight = controller.evaluate(scene, samplesFor(scene), {
      directLight: light(0.5), samplesPerReceiver: 4, seed: 12,
    });
    assert.equal(first.usedTemporalHistory, false);
    assert.equal(nextSeed.usedTemporalHistory, true);
    assert.equal(movedLight.usedTemporalHistory, false);

    const original = parsedScene();
    const changedPrimitives = original.primitives.map((primitive, index) => {
      const positions = primitive.positions.slice();
      if (index === 0) positions[0] = Math.fround(positions[0]! + 0.125);
      return { ...primitive, positions };
    });
    const changedGeometry: StaticSceneGLB = { ...original, primitives: changedPrimitives };
    const movedGeometry = controller.evaluate(changedGeometry, samplesFor(changedGeometry), {
      directLight: light(0.5), samplesPerReceiver: 4, seed: 13,
    });
    assert.equal(movedGeometry.usedTemporalHistory, false);
  } finally {
    controller.dispose();
  }
});

test('point range and position changes invalidate history and recompute GLB patch light', () => {
  const scene = parsedScene();
  const controller = makeController();
  try {
    const source = light();
    const withRange = (range: number, x = 0) => ({ ...source, light: { ...source.light, position: [x, 0, 0] as const, range } });
    const first = controller.evaluate(scene, samplesFor(scene), { directLight: withRange(100) });
    const stable = controller.evaluate(scene, samplesFor(scene), { directLight: withRange(100) });
    const shorter = controller.evaluate(scene, samplesFor(scene), { directLight: withRange(0.01) });
    const moved = controller.evaluate(scene, samplesFor(scene), { directLight: withRange(100, 2) });
    assert.equal(first.usedTemporalHistory, false);
    assert.equal(stable.usedTemporalHistory, true);
    assert.equal(shorter.usedTemporalHistory, false);
    assert.equal(moved.usedTemporalHistory, false);
    assert.notDeepEqual([...first.sourcePatchRadiance], [...shorter.sourcePatchRadiance]);
    assert.notDeepEqual([...first.sourcePatchRadiance], [...moved.sourcePatchRadiance]);
  } finally { controller.dispose(); }
});

test('mixed bounded lights are snapshotted and changing only the second source invalidates history', () => {
  const scene = parsedScene();
  const controller = makeController();
  const sources = [light(), {
    kind: 'directional' as const,
    light: { directionToLight: [0, 1, 0] as const, irradiance: [2, 1, 0.5] as const },
  }];
  try {
    const first = controller.evaluate(scene, samplesFor(scene), { directLights: sources });
    const stable = controller.evaluate(scene, samplesFor(scene), { directLights: sources });
    const changedSecond = controller.evaluate(scene, samplesFor(scene), {
      directLights: [sources[0]!, {
        kind: 'directional',
        light: { directionToLight: [0, 1, 0], irradiance: [4, 1, 0.5] },
      }],
    });
    assert.equal(first.usedTemporalHistory, false);
    assert.equal(stable.usedTemporalHistory, true);
    assert.equal(changedSecond.usedTemporalHistory, false);
    assert.equal(first.directLights.length, 2);
    assert.ok(Object.isFrozen(first.directLights));
    assert.notDeepEqual([...first.sourcePatchRadiance], [...changedSecond.sourcePatchRadiance]);
    assert.throws(() => controller.evaluate(scene, samplesFor(scene), {
      directLight: sources[0], directLights: sources,
    }), /not both/);
    assert.equal(controller.evaluate(scene, samplesFor(scene), { directLights: sources }).usedTemporalHistory, false,
      'rejected mixed-option call invalidates history');
  } finally {
    controller.dispose();
  }
});

test('no outgoing source returns exact black instead of ambient/base-color fallback', () => {
  const parsed = parsedScene();
  const noEmission: StaticSceneGLB = {
    ...parsed,
    materials: parsed.materials.map(material => ({
      ...material,
      emissiveFactor: new Float32Array([0, 0, 0]),
      emissiveStrength: 1,
    })),
  };
  const controller = makeController();
  try {
    const result = controller.evaluate(noEmission, samplesFor(noEmission));
    assert.equal(result.hasOutgoingSource, false);
    assert.ok(result.sourcePatchRadiance.every(value => value === 0));
    assert.ok(result.currentOneBounceRadiance.every(value => value === 0));
    assert.ok(result.temporalOneBounceRadiance.every(value => value === 0));
    assert.ok(result.filteredOneBounceRadiance.every(value => value === 0));
    assert.ok(result.surfaceIndirectRadiance.every(value => value === 0));
  } finally {
    controller.dispose();
  }
});

test('over-cap surface inputs fail closed and invalidate temporal history', () => {
  const scene = parsedScene();
  const controller = makeController();
  const samples = samplesFor(scene);
  try {
    controller.evaluate(scene, samples, { directLight: light() });
    assert.throws(() => controller.evaluate(
      scene,
      Array.from({ length: 129 }, () => samples[0]!),
      { directLight: light() },
    ), /surfaceSamples/);
    const afterFailure = controller.evaluate(scene, samples, { directLight: light() });
    assert.equal(afterFailure.usedTemporalHistory, false);
  } finally {
    controller.dispose();
  }
});

test('controller disposal is terminal and explicit invalidate resets history', () => {
  const scene = parsedScene();
  const controller = makeController();
  const first = controller.evaluate(scene, samplesFor(scene), { directLight: light() });
  assert.equal(first.usedTemporalHistory, false);
  const stable = controller.evaluate(scene, samplesFor(scene), { directLight: light() });
  assert.equal(stable.usedTemporalHistory, true);
  controller.invalidate();
  const reset = controller.evaluate(scene, samplesFor(scene), { directLight: light() });
  assert.equal(reset.usedTemporalHistory, false);
  controller.dispose();
  assert.equal(controller.disposed, true);
  assert.throws(() => controller.evaluate(scene, samplesFor(scene)), /disposed/);
});
