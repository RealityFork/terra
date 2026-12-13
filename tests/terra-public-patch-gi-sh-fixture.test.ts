import test from 'node:test';
import assert from 'node:assert/strict';
import { patchGiShFixture } from './terra-public-patch-gi-sh-fixture.ts';
import { patchGiSample } from './support/terra/fixtures/patch-gi-sample.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { createTerraPatchGiGlbSceneController } from '../src/terra/gi/patch/patch-gi-glb-controller.ts';

for (const [name, build] of [['fixture', patchGiShFixture], ['production sample', patchGiSample]] as const) test(name + ' has nonzero light-dependent indirect source on CPU', () => {
  const scene = parseStaticSceneGLB(build());
  const prepared = prepareViewerPatchGiScene(scene);
  assert.equal(prepared.patches.length, 4);
  const samples = prepared.patches.map(patch => ({
    position: [patch.center[0] + patch.normal[0] * 0.05, patch.center[1] + patch.normal[1] * 0.05, patch.center[2] + patch.normal[2] * 0.05] as const,
    normal: patch.normal,
  }));
  const controller = createTerraPatchGiGlbSceneController({ historyWeight: 0,
    spatialFilter: { radius: 6, minNormalDot: -1 }, surfaceInterpolation: { radius: 6, minNormalDot: -1 } });
  const lights = (z: number) => [{ kind: 'point' as const, light: { position: [1.5,0,z] as const, intensity: [2,2,2] as const } }];
  const near = controller.evaluate(scene, samples, { directLights: lights(1) }).surfaceIndirectRadiance;
  const far = controller.evaluate(scene, samples, { directLights: lights(5) }).surfaceIndirectRadiance;
  assert.ok(near.some(value => value > 0.008), 'near light must induce measurable indirect source');
  assert.ok(near.some((value, i) => Math.abs(value - far[i]!) > 0.005), 'moving light must change indirect source');
  controller.dispose();
});
