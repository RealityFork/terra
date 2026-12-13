import assert from 'node:assert/strict';
import test from 'node:test';
import { solveTerraDiffusePatchGiCpu } from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import {
  makePatchGiVisualFramePatches,
  PATCH_GI_VISUAL_BLOCKERS,
} from './support/terra/fixtures/patch-diffuse-gi-visual-scene.ts';

test('visual scene produces changed indirect RGB when the point light moves', () => {
  const frameA = makePatchGiVisualFramePatches(0, 0.7, false);
  const frameB = makePatchGiVisualFramePatches(0, 2.6, false);
  const bounceA = solveTerraDiffusePatchGiCpu(frameA);
  const bounceB = solveTerraDiffusePatchGiCpu(frameB);
  assert.notDeepEqual([...bounceA], [...bounceB], 'the moved light must change at least one receiver bounce');
  assert.ok([...bounceA].some((value, i) => Math.abs(value - bounceB[i]!) > 1e-5));
});

test('visual blocker triangle removes at least one patch exchange', () => {
  const frame = makePatchGiVisualFramePatches(0, 0.7, false);
  const visible = solveTerraDiffusePatchGiCpu(frame, []);
  const blocked = solveTerraDiffusePatchGiCpu(frame, PATCH_GI_VISUAL_BLOCKERS);
  assert.ok(
    [...visible].some((value, i) => blocked[i]! < value - 1e-7),
    'the supplied blocker must reduce at least one patch receiver contribution',
  );
});
