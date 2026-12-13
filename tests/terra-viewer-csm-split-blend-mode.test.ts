import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveTerraViewerCsmSplitBlendSelection } from '../src/terra/viewer/lighting/viewer-csm-split-blend-mode.ts';

test('selects only a matching prepared overlap pipeline and returns the controller fraction', () => {
  const box9Hard = {};
  const cross5Hard = {};
  const box9Blend = {};
  const selected = resolveTerraViewerCsmSplitBlendSelection('box9', 0.5, {
    hardSplit: { box9: box9Hard, cross5: cross5Hard },
    overlap: { fraction: 0.5, byPattern: { box9: box9Blend } },
  });
  assert.equal(selected.pipeline, box9Blend);
  assert.equal(selected.activePattern, 'box9');
  assert.equal(selected.activeFraction, 0.5);
  assert.equal(selected.fellBack, false);
});

test('keeps the requested hard-split filter while overlap pipelines are unavailable', () => {
  const cross5Hard = {};
  const selected = resolveTerraViewerCsmSplitBlendSelection('cross5', 0.5, {
    hardSplit: { box9: {}, cross5: cross5Hard },
  });
  assert.equal(selected.pipeline, cross5Hard);
  assert.equal(selected.activePattern, 'cross5');
  assert.equal(selected.activeFraction, 0);
  assert.equal(selected.fellBack, true);
  assert.match(selected.fallbackReason ?? '', /matching overlap pipeline is not ready/);
});

test('fraction zero is byte-path selection for the existing hard split', () => {
  const box9Hard = {};
  const cross5Hard = {};
  const selected = resolveTerraViewerCsmSplitBlendSelection('cross5', 0, {
    hardSplit: { box9: box9Hard, cross5: cross5Hard },
    overlap: { fraction: 0.5, byPattern: { cross5: {} } },
  });
  assert.equal(selected.pipeline, cross5Hard);
  assert.equal(selected.activeFraction, 0);
  assert.equal(selected.fellBack, false);
});

test('falls back to box9 baseline if requested pattern has no hard pipeline', () => {
  const box9Hard = {};
  const selected = resolveTerraViewerCsmSplitBlendSelection('cross5', 0.5, {
    hardSplit: { box9: box9Hard },
    overlap: { fraction: 0.5, byPattern: { box9: {} } },
  });
  assert.equal(selected.pipeline, box9Hard);
  assert.equal(selected.activePattern, 'box9');
  assert.equal(selected.activeFraction, 0);
  assert.equal(selected.fellBack, true);
});

test('requires finite supported fractions and matches their Float32 representation', () => {
  const hard = {};
  const blend = {};
  assert.throws(() => resolveTerraViewerCsmSplitBlendSelection('box9', Number.NaN, { hardSplit: { box9: hard } }), /overlap fraction/);
  assert.throws(() => resolveTerraViewerCsmSplitBlendSelection('box9', 0.5001, { hardSplit: { box9: hard } }), /overlap fraction/);
  const selected = resolveTerraViewerCsmSplitBlendSelection('box9', 0.3, {
    hardSplit: { box9: hard },
    overlap: { fraction: Math.fround(0.3), byPattern: { box9: blend } },
  });
  assert.equal(selected.pipeline, blend);
  assert.equal(selected.activeFraction, Math.fround(0.3));
});

test('rejects malformed candidate metadata when its Float32 value exceeds the supported range', () => {
  const hard = {};
  const selected = resolveTerraViewerCsmSplitBlendSelection('box9', 0.5, {
    hardSplit: { box9: hard },
    overlap: { fraction: 0.500001, byPattern: { box9: {} } },
  });
  assert.equal(selected.pipeline, hard);
  assert.equal(selected.activeFraction, 0);
  assert.equal(selected.fellBack, true);
});
