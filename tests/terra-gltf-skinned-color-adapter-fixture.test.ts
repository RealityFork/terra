import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { adaptSkinnedPrimitiveForViewerGeometry } from '../src/terra/gltf/animation/gltf-skinned-viewer-geometry.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { createViewerSkinningColorGlbFixture } from './terra-gltf-skinned-color-adapter.browser.ts';

test('self-authored colored skinned GLB survives production parser, adapter and geometry packing', () => {
  const imported = parseSkinnedSceneGLB(createViewerSkinningColorGlbFixture());
  const primitive = imported.primitives[0]!;
  assert.equal(imported.meshInstances.length, 2);
  assert.equal(primitive.vertexCount, 4);
  const expectedColor = [0.2, 0.6, 0.9, 1].map((value) => Math.fround(value));
  assert.deepEqual([...primitive.colors0!], [...expectedColor, ...expectedColor, ...expectedColor, ...expectedColor]);
  assert.equal(primitive.tangents, null);

  const adapted = adaptSkinnedPrimitiveForViewerGeometry(primitive);
  const packed = createInterleavedGeometry(adapted);
  assert.equal(packed.vertices.length, primitive.vertexCount * 16);
  for (let vertex = 0; vertex < primitive.vertexCount; vertex += 1) {
    assert.deepEqual([...packed.vertices.slice(vertex * 16 + 12, vertex * 16 + 16)], expectedColor);
  }
});
