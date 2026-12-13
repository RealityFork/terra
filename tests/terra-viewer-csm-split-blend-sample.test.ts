import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  assertTerraCsmSplitBlendSampleSourceIsValid,
  buildTerraCsmSplitBlendSampleGlb,
  evaluateTerraCsmSplitBlendSampleCoverage,
  TERRA_CSM_SPLIT_BLEND_SAMPLE,
} from './support/terra/viewer/viewer-csm-split-blend-sample.ts';

test('generated self-authored sample GLB contains only the expected matte receiver and box caster', () => {
  const source = buildTerraCsmSplitBlendSampleGlb();
  assertTerraCsmSplitBlendSampleSourceIsValid(source);
  const parsed = parseStaticGLB(source, { sceneHandling: 'external' });
  assert.equal(parsed.primitives.length, 1);
  const primitive = parsed.primitives[0]!;
  assert.equal(primitive.mode, 4);
  assert.equal(primitive.positions.length / 3, 28);
  assert.equal(primitive.indices.length, 42);
  assert.ok(primitive.normals);
  assert.equal(parsed.materials.length, 1);
  assert.equal(parsed.materials[0]!.roughnessFactor, 0.86);
  assert.equal(parsed.materials[0]!.metallicFactor, 0);
});

test('fixed camera/light put a ground receiver and its box-caster ray in the overlap band', () => {
  const coverage = evaluateTerraCsmSplitBlendSampleCoverage();
  assert.ok(Math.abs(coverage.receiverDepth - coverage.splitDepth) <= coverage.halfBlendWidth,
    `receiver depth ${coverage.receiverDepth} should lie inside split band at ${coverage.splitDepth} ± ${coverage.halfBlendWidth}`);
  assert.ok(coverage.inBlendBand);
  assert.ok(coverage.bothMapsCoverReceiver);

  const [dx, dy, dz] = TERRA_CSM_SPLIT_BLEND_SAMPLE.lightRayDirection;
  const receiver: readonly [number, number, number] = [0, 0, -1.5];
  const casterTopY = 1.5;
  const rayDistance = (receiver[1] - casterTopY) / dy;
  const casterPoint = [
    receiver[0] - rayDistance * dx,
    receiver[1] - rayDistance * dy,
    receiver[2] - rayDistance * dz,
  ];
  assert.ok(Math.abs(casterPoint[0]) <= 0.65);
  assert.ok(casterPoint[1] >= 0 && casterPoint[1] <= casterTopY);
  assert.ok(Math.abs(casterPoint[2]) <= 0.5,
    'the fixed directional ray from the receiver intersects the centered box');
});

test('visual comparison parameters hold the scene, resolution and filter inputs fixed', () => {
  assert.equal(TERRA_CSM_SPLIT_BLEND_SAMPLE.cascadeCount, 3);
  assert.equal(TERRA_CSM_SPLIT_BLEND_SAMPLE.mapWidth, 1024);
  assert.equal(TERRA_CSM_SPLIT_BLEND_SAMPLE.mapHeight, 1024);
  assert.equal(TERRA_CSM_SPLIT_BLEND_SAMPLE.overlapFraction, 0.4);
  assert.equal(TERRA_CSM_SPLIT_BLEND_SAMPLE.logarithmicBlend, 0);
});
