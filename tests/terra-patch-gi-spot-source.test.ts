import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluatePunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';
import {
  evaluateTerraPatchGiSpotLightAtPatch,
  snapshotTerraPatchGiSpotLight,
  type TerraPatchGiSpotLight,
} from '../src/terra/gi/patch/patch-gi-punctual-source.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';
import { prepareViewerPatchGiScene, applyViewerPatchGiDirectLights } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

function spot(overrides: Partial<TerraPatchGiSpotLight> = {}): TerraPatchGiSpotLight {
  return {
    type: 'spot',
    position: [0, 2, 0],
    emissionDirection: [0, -1, 0],
    color: [1, 0.5, 0.25],
    intensity: 8,
    range: 3,
    innerConeAngle: 0.1,
    outerConeAngle: 0.5,
    ...overrides,
  };
}

const patch = {
  center: [0, 0, 0] as const,
  area: 1,
  normal: [0, 1, 0] as const,
  albedo: [0.8, 0.6, 0.4] as const,
  radiance: [0, 0, 0] as const,
};

test('spot source uses punctual inverse-square, range, cone, and Lambert response', () => {
  const light = snapshotTerraPatchGiSpotLight(spot({
    position: [0, 2, 0],
    emissionDirection: [0, -4, 0],
    innerConeAngle: 0.1,
    outerConeAngle: 0.5,
  }));
  assert.deepEqual(light.emissionDirection, [0, -1, 0]);
  const axis = evaluateTerraPatchGiSpotLightAtPatch(patch, light);
  const punctual = evaluatePunctualLighting(light, patch.center);
  const distanceToLight = Math.hypot(...light.position);
  const lambertCosine = patch.normal[1];
  const expected = [0, 1, 2].map((channel) =>
    Math.fround(patch.albedo[channel]! * punctual.incidentRgb[channel]! * lambertCosine / Math.PI),
  );
  for (let channel = 0; channel < 3; channel += 1) {
    assert.ok(axis[channel]! > 0);
    assert.ok(Math.abs(axis[channel]! - expected[channel]!) < 1e-6);
  }
  assert.equal(distanceToLight, 2);

  const offAxis = evaluateTerraPatchGiSpotLightAtPatch(patch, spot({
    position: [2, 2, 0],
    emissionDirection: [0, -1, 0],
    outerConeAngle: 0.5,
  }));
  assert.deepEqual(offAxis, [0, 0, 0]);

  const penumbra = evaluateTerraPatchGiSpotLightAtPatch(patch, spot({
    position: [Math.tan(0.25) * 2, 2, 0],
    emissionDirection: [0, -1, 0],
  }));
  assert.ok(penumbra.some((value) => value > 0));
  assert.ok(penumbra[0] < axis[0]);

  const outOfRange = evaluateTerraPatchGiSpotLightAtPatch(patch, spot({
    position: [0, 4, 0],
    range: 3,
  }));
  assert.deepEqual(outOfRange, [0, 0, 0]);
});

test('spot visibility uses the GI blocker segment contract', () => {
  const wall = [
    { a: [-2, 1, -2] as const, b: [2, 1, -2] as const, c: [2, 1, 2] as const },
    { a: [-2, 1, -2] as const, b: [2, 1, 2] as const, c: [-2, 1, 2] as const },
  ];
  assert.ok(evaluateTerraPatchGiSpotLightAtPatch(patch, spot()).some((value) => value > 0));
  assert.deepEqual(evaluateTerraPatchGiSpotLightAtPatch(patch, spot(), wall), [0, 0, 0]);
});

test('spot snapshots reject malformed direction, cone, range, nonfinite and oversized sources', () => {
  assert.throws(() => snapshotTerraPatchGiSpotLight(spot({ emissionDirection: [0, 0, 0] })), /nonzero/);
  assert.throws(() => snapshotTerraPatchGiSpotLight(spot({ outerConeAngle: 0.1 })), /angles/);
  assert.throws(() => snapshotTerraPatchGiSpotLight(spot({ range: 0 })), /range/);
  assert.throws(() => snapshotTerraPatchGiSpotLight(spot({ intensity: Number.NaN })), /intensity/);
  assert.throws(() => snapshotTerraPatchGiSpotLight(spot({ color: [1e30, 1, 1] })), /color/);
});

function parsedScene() {
  return parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
}

test('actual GLB spot source changes outgoing patch radiance and resets its temporal signature', () => {
  const scene = parsedScene();
  const base = prepareViewerPatchGiScene(scene);
  const source = spot({
    position: [4, 4, -4],
    emissionDirection: [0, -2, 0],
    color: [1, 0.5, 0.25],
    intensity: 16,
    range: 8,
    innerConeAngle: 0.08,
    outerConeAngle: 0.35,
  });
  const lit = applyViewerPatchGiDirectLights(base, {
    directLights: [{ kind: 'spot', light: source }],
  });
  assert.equal(lit.directRadianceSource, 'spot-light');
  assert.equal(lit.directLightCount, 1);
  assert.ok(lit.patches[0]!.radiance.some((value) => value > base.patches[0]!.radiance[0]!));

  const samples = base.patches.map((item) => ({
    position: [
      Math.fround(item.center[0] + item.normal[0] * 0.05),
      Math.fround(item.center[1] + item.normal[1] * 0.05),
      Math.fround(item.center[2] + item.normal[2] * 0.05),
    ] as const,
    normal: item.normal,
  }));
  const controller = createTerraPatchGiGlbSceneController({
    historyWeight: 0.7,
    spatialFilter: { radius: 5, minNormalDot: -0.25 },
    surfaceInterpolation: { radius: 5, minNormalDot: -0.25 },
  });
  try {
    const first = controller.evaluate(scene, samples, { directLights: [{ kind: 'spot', light: source }] });
    const stable = controller.evaluate(scene, samples, { directLights: [{ kind: 'spot', light: source }] });
    assert.equal(stable.usedTemporalHistory, true);
    assert.deepEqual([...stable.sourcePatchRadiance], [...first.sourcePatchRadiance]);

    const changed = controller.evaluate(scene, samples, {
      directLights: [{
        kind: 'spot',
        light: { ...source, emissionDirection: [0, 1, 0] },
      }],
    });
    assert.equal(changed.usedTemporalHistory, false);
    assert.notDeepEqual([...changed.sourcePatchRadiance], [...first.sourcePatchRadiance]);
    assert.ok(changed.directLights[0]?.kind === 'spot');
  } finally {
    controller.dispose();
  }
});
