import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  solveTerraDiffusePatchGiCpu,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

function parsedSample() {
  return parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
}

function energy(values: Float32Array): number {
  return values.reduce((sum, value) => sum + value, 0);
}

function evaluateAt(pointLightPosition: readonly [number, number, number]) {
  const prepared = prepareViewerPatchGiScene(parsedSample(), {
    directLight: {
      kind: 'point',
      light: { position: pointLightPosition, intensity: [1000, 1000, 1000] },
    },
  });
  return { prepared, indirect: solveTerraDiffusePatchGiCpu(prepared.patches, prepared.blockerTriangles) };
}

test('a real parsed static GLB produces one-bounce output that changes when its point emitter moves', () => {
  const first = evaluateAt([30, -5, 0]);
  const moved = evaluateAt([0, 20, 0]);
  const firstEnergy = energy(first.indirect);
  const movedEnergy = energy(moved.indirect);
  assert.ok(firstEnergy > 0);
  assert.ok(movedEnergy > 0);
  assert.ok(Math.abs(firstEnergy - movedEnergy) > 1e-5);
  assert.ok(first.prepared.patches.some(patch => patch.radiance.some(value => value > 0)));
  assert.equal(first.prepared.directRadianceSource, 'point-light');
});

test('a generated emissive GLB parses KHR strength into outgoing source radiance and a solver bounce', () => {
  const parsed = parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
  assert.equal(parsed.materials[0]!.emissiveStrength, 4);
  const prepared = prepareViewerPatchGiScene(parsed);
  assert.equal(prepared.directRadianceSource, 'none');
  assert.equal(prepared.emissivePatchCount, 2);
  assert.deepEqual([...prepared.patches[0]!.radiance], [2, 1, Math.fround(0.4)]);
  const indirect = solveTerraDiffusePatchGiCpu(prepared.patches, prepared.blockerTriangles);
  assert.ok(indirect.some(value => value > 0), 'linear emissive ground radiance reaches other GLB patches');
});

test('zero direct intensity preserves emissive bounce while moving an opaque blocker changes it', () => {
  const parsed = parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
  const prepared = prepareViewerPatchGiScene(parsed);
  const baseline = solveTerraDiffusePatchGiCpu(prepared.patches, prepared.blockerTriangles);
  const wall = (x: number): readonly TerraGiTriangle[] => [
    { a: [x, 3, -3], b: [x, 7, -3], c: [x, 7, 1] },
    { a: [x, 3, -3], b: [x, 7, 1], c: [x, 3, 1] },
  ];
  const blocked = solveTerraDiffusePatchGiCpu(prepared.patches, [...prepared.blockerTriangles, ...wall(7)]);
  const clear = solveTerraDiffusePatchGiCpu(prepared.patches, [...prepared.blockerTriangles, ...wall(24)]);
  const energy = (values: Float32Array) => values.reduce((sum, value) => sum + value, 0);

  assert.ok(energy(baseline) > 0);
  assert.ok(energy(blocked) > 0 && energy(blocked) < energy(baseline));
  assert.ok(energy(clear) > energy(blocked));
});

test('no direct emitter gives exactly zero one-bounce result', () => {
  const prepared = prepareViewerPatchGiScene(parsedSample());
  assert.equal(prepared.directRadianceSource, 'none');
  const indirect = solveTerraDiffusePatchGiCpu(prepared.patches, prepared.blockerTriangles);
  assert.ok(indirect.every(value => value === 0));
});

test('an explicit opaque blocker between GLB source/receiver patches attenuates indirect output', () => {
  const { prepared, indirect } = evaluateAt([30, -5, 0]);
  const radius = 3;
  const x = 5, y = 8, z = 4;
  const wall: readonly TerraGiTriangle[] = [
    { a: [x, y - radius, z - radius], b: [x, y + radius, z - radius], c: [x, y + radius, z + radius] },
    { a: [x, y - radius, z - radius], b: [x, y + radius, z + radius], c: [x, y - radius, z + radius] },
  ];
  const blocked = solveTerraDiffusePatchGiCpu(
    prepared.patches,
    [...prepared.blockerTriangles, ...wall],
  );
  const baseEnergy = energy(indirect);
  const blockedEnergy = energy(blocked);
  assert.ok(baseEnergy > 0);
  assert.ok(blockedEnergy > 0);
  assert.ok(blockedEnergy < baseEnergy);
});
