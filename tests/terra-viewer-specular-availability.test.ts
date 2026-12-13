import assert from 'node:assert/strict';
import test from 'node:test';
import { isViewerSpecularIblAvailable } from '../src/terra/viewer/effects/viewer-specular-availability.ts';

test('specular IBL becomes available when both pipelines and an HDR are ready, except for skin scenes', () => {
  assert.equal(isViewerSpecularIblAvailable(true, true, false), true);
  assert.equal(isViewerSpecularIblAvailable(true, false, false), false);
  assert.equal(isViewerSpecularIblAvailable(false, true, false), false);
  assert.equal(isViewerSpecularIblAvailable(true, true, true), false);
});
