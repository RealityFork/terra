import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createCascadedDirectionalShadowPcfBlendWgsl,
  evaluateTerraCascadedVisibilityBlend,
} from '../src/terra/lighting/shadows/cascaded-shadow-split-blend.ts';

const splits = [4, 7, 10] as const;

test('overlap blends only visibility across each split and preserves hard values outside bands', () => {
  const input = {
    splitFarDepths: splits,
    visibilities: [0, 1, 0],
    valid: [true, true, true],
    overlapFraction: 0.25,
  };
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 3.5 }), 0);
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 4 }), 0.5);
  assert.ok(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 4.2 }) > 0.5);
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 4.5 }), 1);
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 6.5 }), 1);
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 7 }), 0.5);
  assert.ok(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 7.15 }) < 0.5);
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...input, viewDepth: 7.5 }), 0);
});

test('zero overlap is an opt-in hard split and one cascade needs no blend', () => {
  const common = { splitFarDepths: [4, 7], visibilities: [0.2, 0.9], valid: [true, true] };
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...common, viewDepth: 4, overlapFraction: 0 }), Math.fround(0.2));
  assert.equal(evaluateTerraCascadedVisibilityBlend({ ...common, viewDepth: 4.001, overlapFraction: 0 }), Math.fround(0.9));
  assert.equal(evaluateTerraCascadedVisibilityBlend({
    splitFarDepths: [4], visibilities: [0.35], valid: [true], viewDepth: 2, overlapFraction: 0.5,
  }), Math.fround(0.35));
});

test('transition with missing projection coverage uses the available map and neither valid is lit', () => {
  assert.equal(evaluateTerraCascadedVisibilityBlend({
    splitFarDepths: [4, 7], visibilities: [0, 1], valid: [false, true], viewDepth: 4, overlapFraction: 0.25,
  }), 1);
  assert.equal(evaluateTerraCascadedVisibilityBlend({
    splitFarDepths: [4, 7], visibilities: [0, 1], valid: [true, false], viewDepth: 4, overlapFraction: 0.25,
  }), 0);
  assert.equal(evaluateTerraCascadedVisibilityBlend({
    splitFarDepths: [4, 7], visibilities: [0, 0], valid: [false, false], viewDepth: 4, overlapFraction: 0.25,
  }), 1);
});

test('bounds blend fraction to prevent overlapping transition bands and rejects malformed inputs', () => {
  assert.throws(() => evaluateTerraCascadedVisibilityBlend({
    splitFarDepths: [4, 7], visibilities: [0, 1], valid: [true, true], viewDepth: 4, overlapFraction: 0.5001,
  }), /overlapFraction/);
  assert.throws(() => evaluateTerraCascadedVisibilityBlend({
    splitFarDepths: [4, 4], visibilities: [0, 1], valid: [true, true], viewDepth: 4, overlapFraction: 0.25,
  }), /strictly increasing/);
  assert.throws(() => evaluateTerraCascadedVisibilityBlend({
    splitFarDepths: [4, 7], visibilities: [0, 1.1], valid: [true, true], viewDepth: 4, overlapFraction: 0.25,
  }), /visibility values/);
});

test('WGSL uses a bounded overlap, preserves hard routing, and mixes valid visibility only', () => {
  const source = createCascadedDirectionalShadowPcfBlendWgsl(3, 'box9', 0.25);
  assert.match(source, /TERRA_CSM_OVERLAP_FRACTION: f32 = 0\.25/);
  assert.match(source, /terraCascadeClipValid0/);
  assert.match(source, /terraCascadeClipValid1/);
  assert.match(source, /\(TERRA_CSM_OVERLAP_FRACTION \* 0\.5\) \* min\(splitFarDepths\[0\] - 0\.0, splitFarDepths\[1\] - splitFarDepths\[0\]\)/);
  assert.match(source, /return mix\(lowerVisibility, upperVisibility, t\)/);
  assert.match(source, /if \(lowerValid\) \{ return terraCascadeVisibility0/);
  assert.match(source, /fn terraCascadedDirectionalShadowBlended/);
  assert.match(source, /viewDepth <= splitFarDepths\[0\]/);
});
