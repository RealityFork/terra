import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveTerraViewerCsmPcfSelection } from '../src/terra/viewer/lighting/viewer-csm-pcf-mode.ts';

test('selects requested prepared pipeline and keeps baseline as default', () => {
  const box9 = { name: 'box9' };
  const cross5 = { name: 'cross5' };
  assert.deepEqual(resolveTerraViewerCsmPcfSelection('box9', box9, cross5), {
    requestedPattern: 'box9', activePattern: 'box9', pipeline: box9, fellBack: false,
  });
  assert.deepEqual(resolveTerraViewerCsmPcfSelection('cross5', box9, cross5), {
    requestedPattern: 'cross5', activePattern: 'cross5', pipeline: cross5, fellBack: false,
  });
});

test('unavailable experimental candidate resolves to the known baseline', () => {
  const box9 = { name: 'box9' };
  assert.deepEqual(resolveTerraViewerCsmPcfSelection('cross5', box9, undefined), {
    requestedPattern: 'cross5', activePattern: 'box9', pipeline: box9, fellBack: true,
  });
  assert.deepEqual(resolveTerraViewerCsmPcfSelection('box9', undefined, undefined), {
    requestedPattern: 'box9', activePattern: 'box9', pipeline: undefined, fellBack: false,
  });
});
