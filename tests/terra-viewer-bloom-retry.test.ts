import assert from 'node:assert/strict';
import test from 'node:test';
import {
  shouldRetryViewerBloomSetupAfterResize,
  VIEWER_BLOOM_RESIZE_RETRY_LIMIT,
} from '../src/terra/viewer/effects/viewer-bloom-retry.ts';

test('viewer retries one failed bloom setup only when the current enabled request lost its source to resize', () => {
  assert.equal(VIEWER_BLOOM_RESIZE_RETRY_LIMIT, 1);
  assert.equal(shouldRetryViewerBloomSetupAfterResize(0, true, true, true, true), true);
  assert.equal(shouldRetryViewerBloomSetupAfterResize(1, true, true, true, true), false);
  assert.equal(shouldRetryViewerBloomSetupAfterResize(0, false, true, true, true), false);
  assert.equal(shouldRetryViewerBloomSetupAfterResize(0, true, false, true, true), false);
  assert.equal(shouldRetryViewerBloomSetupAfterResize(0, true, true, false, true), false);
  assert.equal(shouldRetryViewerBloomSetupAfterResize(0, true, true, true, false), false);
});
