import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  prepareViewerPatchGiScene,
  ViewerPatchGiSceneAdapterError,
} from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';

function scene() {
  return parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
}

test('constant OPAQUE emission is retained and direct illumination adds to it', () => {
  const input = scene();
  const materials = input.materials.map((material, index) => index === 0
    ? {
      ...material,
      emissiveFactor: new Float32Array([1, 0.25, 0]),
      emissiveStrength: 2,
    }
    : material);
  const withEmitter = { ...input, materials };
  const emissive = prepareViewerPatchGiScene(withEmitter);
  assert.equal(emissive.emissivePatchCount, 2);
  assert.deepEqual([...emissive.patches[0]!.radiance], [2, 0.5, 0]);

  const combined = prepareViewerPatchGiScene(withEmitter, {
    directLight: {
      kind: 'point',
      light: { position: [4, 10, -4], intensity: [100, 100, 100] },
    },
  });
  assert.equal(combined.directRadianceSource, 'point-light');
  assert.ok(combined.patches[0]!.radiance[0] > emissive.patches[0]!.radiance[0]);
  assert.ok(combined.patches[0]!.radiance[1] > emissive.patches[0]!.radiance[1]);
});

test('OPAQUE COLOR_0 fails closed instead of treating vertex-varying albedo as constant', () => {
  const input = scene();
  input.primitives[0]!.attributes.COLOR_0 = {
    values: new Float64Array([1, 0, 0, 1, 0, 0, 1, 0, 0]),
    count: 3,
    componentsPerElement: 3,
    componentType: 5126,
    normalized: false,
  };

  assert.throws(
    () => prepareViewerPatchGiScene(input),
    (error: unknown) => error instanceof ViewerPatchGiSceneAdapterError &&
      /COLOR_0|vertex/i.test(error.message),
  );
});
