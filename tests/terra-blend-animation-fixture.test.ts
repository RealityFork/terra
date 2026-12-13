import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { sortTransparentBackToFront } from '../src/terra/materials/transparency-sort.ts';

test('animated BLEND fixture changes transparent back-to-front order as its red layer crosses blue', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test-blend-animation.glb', import.meta.url));
  const loaded = parseAnimatedSceneGLB(new Uint8Array(bytes));

  assert.equal(loaded.animations.length, 1);
  assert.equal(loaded.animations[0]!.duration, 2);
  assert.deepEqual(loaded.materials.map((material) => material.alphaMode), ['OPAQUE', 'BLEND', 'BLEND']);
  assert.equal(loaded.scene.meshInstances.length, 3);
  assert.ok(loaded.primitives.every((primitive) =>
    primitive.normals !== null &&
    primitive.attributes.TANGENT?.count === primitive.positions.length / 3 &&
    primitive.indices.length === 6,
  ));

  const byNodeName = (name: string) => loaded.scene.meshInstances.find((instance) => instance.node.name === name)!;
  const red = byNodeName('Animated red layer crosses through blue');
  const blue = byNodeName('Blue layer');
  const order = () => sortTransparentBackToFront([
    { id: 'red', localCenter: [0, 0, 0] as const, modelMatrix: red.node.worldMatrix, stableKey: 'red' },
    { id: 'blue', localCenter: [0, 0, 0] as const, modelMatrix: blue.node.worldMatrix, stableKey: 'blue' },
  ], [0, 0, 2], [0, 0, -1]).map((entry) => entry.id);

  loaded.animations[0]!.update(0);
  assert.deepEqual(order(), ['red', 'blue'], 'red starts behind blue');
  loaded.animations[0]!.update(0.5);
  assert.deepEqual(order(), ['red', 'blue'], 'the animated midpoint remains behind');
  loaded.animations[0]!.update(1.5);
  assert.deepEqual(order(), ['blue', 'red'], 'red moves in front, so sorting reverses the draw order');
});
