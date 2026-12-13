import assert from 'node:assert/strict';
import test from 'node:test';
import {
  canPrepareViewerClusterScene,
  shouldEncodeViewerClusterDraw,
  shouldEncodeViewerCompactDraw,
} from '../src/terra/viewer/animation/viewer-skinning-render-gates.ts';

test('skinned scenes never prepare source-geometry cluster draws', () => {
  assert.equal(canPrepareViewerClusterScene(false), true);
  assert.equal(canPrepareViewerClusterScene(true), false);
});

test('cluster and compact encoders require a non-skinned scene, enabled mode, and resources', () => {
  for (const shouldEncode of [shouldEncodeViewerClusterDraw, shouldEncodeViewerCompactDraw]) {
    assert.equal(shouldEncode(false, true, true), true);
    assert.equal(shouldEncode(true, true, true), false);
    assert.equal(shouldEncode(false, false, true), false);
    assert.equal(shouldEncode(false, true, false), false);
  }
});
