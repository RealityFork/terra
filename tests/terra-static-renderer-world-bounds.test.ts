import test from 'node:test';
import assert from 'node:assert/strict';
import { Node } from '../src/terra/scene/scene-graph.ts';
import { getTerraStaticRendererWorldBounds } from '../src/terra/renderer/static/static-renderer-world-bounds.ts';

function fixture() {
  const primitive = { positions: new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 2]) };
  const first = { node: new Node(), nodeIndex: 0, meshIndex: 0 };
  const second = { node: new Node(), nodeIndex: 1, meshIndex: 0 };
  const scene: any = { parsed: {}, scene: {}, worldOverrides: new Map(), draws: [
    { primitive, instance: first }, { primitive, instance: second },
  ] };
  return { scene, primitive, first, second };
}

test('world bounds include shared instances and effective mirrored, sheared transforms', () => {
  const { scene, second } = fixture();
  scene.worldOverrides.set(second, new Float32Array([-2, 0, 0, 0, 0.5, 3, 0, 0, 0, 0, 1, 0, 4, -2, 1, 1]));
  const bounds = getTerraStaticRendererWorldBounds(scene)!;
  assert.ok(bounds.min[0] <= -1 && bounds.max[0] >= 6.5);
  assert.ok(bounds.min[1] <= -5 && bounds.max[1] >= 1);
  assert.ok(bounds.min[2] <= 0 && bounds.max[2] >= 1);
  assert.ok(Object.isFrozen(bounds) && Object.isFrozen(bounds.min));
  scene.worldOverrides.delete(second);
  second.node.setLocalMatrix(new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 0, 0, 1]));
  assert.ok(getTerraStaticRendererWorldBounds(scene)!.max[0] >= 11);
});

test('bounds reject deformers, invalid transforms and oversized work without partial results', () => {
  assert.equal(getTerraStaticRendererWorldBounds(undefined), null);
  const { scene, second } = fixture();
  assert.throws(() => getTerraStaticRendererWorldBounds({ ...scene, morphSkin: {} }), /World bounds do not support morph/);
  scene.worldOverrides.set(second, new Float32Array([1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
  assert.throws(() => getTerraStaticRendererWorldBounds(scene), /affine/);
  scene.draws = Array(100_001).fill(scene.draws[0]);
  assert.throws(() => getTerraStaticRendererWorldBounds(scene), /draw limit/);
});
