import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { adaptSkinnedPrimitiveForViewerGeometry } from '../src/terra/gltf/animation/gltf-skinned-viewer-geometry.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerSkinningColorGlbFixture } from './support/terra/fixtures/viewer-skinning-color-fixture.ts';

test('generated color skin GLB imports COLOR_0 through skin adapter and viewer vertex packing', () => {
  const glb = createViewerSkinningColorGlbFixture();
  const scene = parseSkinnedSceneGLB(glb);
  assert.equal(scene.primitives.length, 2);
  for (const primitive of scene.primitives) {
    assert.ok(primitive.colors0 instanceof Float32Array);
    assert.equal(primitive.colors0.length, primitive.vertexCount * 4);
    const adapted = adaptSkinnedPrimitiveForViewerGeometry(primitive);
    const packed = createInterleavedGeometry(adapted);
    assert.equal(packed.vertices.length, primitive.vertexCount * 16);
    assert.deepEqual([...packed.vertices.subarray(12, 16)], [...primitive.colors0.subarray(0, 4)]);
  }
  assert.deepEqual([...scene.primitives[0]!.colors0!.subarray(0, 4)], [1, Math.fround(0.12), Math.fround(0.08), 1]);
  assert.deepEqual([...scene.primitives[1]!.colors0!.subarray(0, 4)], [Math.fround(0.12), Math.fround(0.7), 1, 1]);
});
