import assert from 'node:assert/strict';
import test from 'node:test';
import {
  makePatchGiVisualFramePatches,
  makePatchGiVisualFramePatchesForSource,
  PATCH_GI_VISUAL_BASE_PATCHES,
  PATCH_GI_VISUAL_BLOCKERS,
} from './support/terra/fixtures/patch-diffuse-gi-visual-scene.ts';

test('point source mode preserves existing frame preparation exactly', () => {
  const existing = makePatchGiVisualFramePatches(0.12, 0.86, true);
  const selected = makePatchGiVisualFramePatchesForSource('point', 0.12, 0.86, true);
  assert.deepEqual(selected, existing);
});

test('directional source produces Lambert direct radiance and authored triangle blockers suppress it', () => {
  const visible = makePatchGiVisualFramePatchesForSource('directional', 0, 0.75, false);
  const blocked = makePatchGiVisualFramePatchesForSource('directional', 0, 0.75, true);
  assert.equal(visible.length, PATCH_GI_VISUAL_BASE_PATCHES.length);
  assert.equal(blocked.length, visible.length);

  assert.ok(visible[0]!.radiance.some((channel) => channel > 0), 'front-facing patch receives directional light without blocker');
  assert.deepEqual(blocked[0]!.radiance, [0, 0, 0], 'the triangle blocks the first patch along the directional ray');
  assert.deepEqual(visible[1]!.radiance, [0, 0, 0], 'back-facing patch remains dark');
  assert.ok(visible[2]!.radiance.some((channel) => channel > 0), 'side-facing patch receives the angled source');
  assert.deepEqual(blocked[2]!.radiance, visible[2]!.radiance, 'blocker does not hide the side-facing patch ray');
  assert.equal(PATCH_GI_VISUAL_BLOCKERS.length, 1);
});

test('source selector rejects unknown runtime values', () => {
  assert.throws(() => makePatchGiVisualFramePatchesForSource('spot' as 'point', 0, 0.75, false), /Unsupported/);
});
