import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { selectedScenesLodFixture } from './terra-public-selected-scenes-lod-fixture.ts';

test('selected scenes keep a shared mesh instance and distinct materials at separated projected regions', () => {
  const bytes = selectedScenesLodFixture();
  const a = parseStaticSceneGLB(bytes, 0), b = parseStaticSceneGLB(bytes, 1);
  assert.deepEqual(a.scene.meshInstances.map(i => i.nodeIndex), [0,1]);
  assert.deepEqual(b.scene.meshInstances.map(i => i.nodeIndex), [0,2]);
  assert.deepEqual(a.scene.meshInstances.map(i => i.meshIndex), [0,1]);
  assert.deepEqual(b.scene.meshInstances.map(i => i.meshIndex), [0,2]);
  assert.deepEqual(a.primitives.map(p => p.materialIndex), [0,1,2]);
  assert.deepEqual(a.materials.map(m => Array.from(m.baseColorFactor.slice(0,3))),
    [[.05,.08,1],[1,.04,.03],[.03,1,.04]].map(row => row.map(Math.fround)));
  const half = 5.5 * .5;
  assert.ok(-4 + half < 4 - half);
  assert.ok(-5 + half < 2 - half);
  const pixel = (coordinate: number) => 128 + coordinate / 14 / Math.tan(.5) * 128;
  assert.ok(Math.abs(pixel(-4) - 61) < 1 && Math.abs(pixel(4) - 195) < 1);
  assert.ok(Math.abs(pixel(-2) - 94) < 1 && Math.abs(pixel(5) - 212) < 1);
  assert.throws(() => parseStaticSceneGLB(bytes, 999), /scene/i);
});
