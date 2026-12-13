import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerSkinnedPrimitiveState,
  createViewerSkinnedVertexBufferLayouts,
} from '../src/terra/viewer/animation/viewer-skinning-vertex-layout.ts';

test('skinned raster state disables culling for deformation-induced winding changes', () => {
  assert.deepEqual(createViewerSkinnedPrimitiveState(false), {
    topology: 'triangle-list',
    frontFace: 'ccw',
    cullMode: 'none',
  });
  assert.deepEqual(createViewerSkinnedPrimitiveState(true), {
    topology: 'triangle-list',
    frontFace: 'cw',
    cullMode: 'none',
  });
});

test('skinned vertex slots match the viewer interleaved tangent/color contract', () => {
  const layouts = createViewerSkinnedVertexBufferLayouts();
  assert.equal(layouts.length, 3);
  assert.deepEqual(layouts[0], {
    arrayStride: 16,
    attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
  });
  assert.deepEqual(layouts[1], {
    arrayStride: 16,
    attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
  });
  assert.deepEqual(layouts[2], {
    arrayStride: 64,
    attributes: [
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
      { shaderLocation: 3, offset: 32, format: 'float32x4' },
      { shaderLocation: 4, offset: 48, format: 'float32x4' },
    ],
  });
});
