import test from 'node:test';
import assert from 'node:assert/strict';
import { Node } from '../src/terra/scene/scene-graph.ts';
import { pickTerraStaticRendererScene } from '../src/terra/renderer/static/static-renderer-picking.ts';
import { rayPickIndexedMesh } from '../src/terra/interaction/ray-picking.ts';

function fixture(alphaMode = 'OPAQUE') {
  const vertices = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
  const primitive = { positions: vertices, indices: new Uint32Array([0, 1, 2]), materialIndex: 0 };
  const node = new Node(), instance = { node, nodeIndex: 7, meshIndex: 2 };
  const parsed = { materials: [{ alphaMode }], scene: { meshInstances: [instance] } };
  const scene: any = { parsed, scene: parsed.scene, worldOverrides: new Map(),
    draws: [{ instance, primitive, meshIndex: 2, primitiveIndex: 3, doubleSided: false, blend: alphaMode === 'BLEND' }] };
  return { scene, primitive, instance };
}
test('bounded source picking uses current world transforms, culling and stable hit identity', () => {
  const { scene, instance } = fixture();
  const hit = pickTerraStaticRendererScene(scene, [0, 0, 2], [0, 0, -5]);
  assert.equal(hit?.distance, 2); assert.equal(hit?.nodeIndex, 7); assert.equal(hit?.primitiveIndex, 3);
  assert.equal(pickTerraStaticRendererScene(scene, [0, 0, -2], [0, 0, 1]), null);
  const reflected = new Float32Array([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 4, 0, 0, 1]);
  scene.worldOverrides.set(instance, reflected);
  assert.equal(pickTerraStaticRendererScene(scene, [0, 0, 2], [0, 0, -1]), null);
  assert.equal(pickTerraStaticRendererScene(scene, [4, 0, 2], [0, 0, -1])?.nodeIndex, 7);
});
test('admission rejects alpha, deformation and oversized work before querying', () => {
  assert.throws(() => pickTerraStaticRendererScene(fixture('MASK').scene, [0, 0, 1], [0, 0, -1]), /OPAQUE/);
  assert.throws(() => pickTerraStaticRendererScene({ ...fixture().scene, morphSkin: {} }, [0, 0, 1], [0, 0, -1]), /morph\+skin/);
  const tooBig = fixture(); tooBig.primitive.indices = new Uint32Array(3_000_003);
  assert.throws(() => pickTerraStaticRendererScene(tooBig.scene, [0, 0, 1], [0, 0, -1]), /work limits/);
  assert.throws(() => pickTerraStaticRendererScene(undefined, [0, 0, 0], [0, 0, 0]), /nonzero/);
});

test('conservative bounds skip missed shared geometry and preserve exact hits under transforms', () => {
  const { scene, primitive, instance } = fixture();
  let indexReads = 0;
  const indices = primitive.indices;
  primitive.indices = new Proxy(indices, {
    get(target, property) {
      if (typeof property === 'string' && /^[0-9]+$/.test(property)) indexReads++;
      return Reflect.get(target, property, target);
    },
  });
  assert.equal(pickTerraStaticRendererScene(scene, [10, 0, 2], [0, 0, -1]), null);
  assert.equal(indexReads, 0);
  const matrices = [
    new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    new Float32Array([-2, 0, 0, 0, 0.5, 3, 0, 0, 0, 0, 0.25, 0, 4, -2, 1, 1]),
  ];
  for (const matrix of matrices) {
    scene.worldOverrides.set(instance, matrix);
    for (const [x, y] of [[0, 0], [4, -2], [5, 0], [20, 0], [-0.999999999, -0.999999999]]) {
      const origin = [x, y, 8], direction = [0, 0, -1];
      const expected = rayPickIndexedMesh({ positions: primitive.positions, indices, worldMatrix: matrix,
        origin, direction, backfaceCulling: true, frontFace: matrix[0]! < 0 ? 'cw' : 'ccw' });
      const actual = pickTerraStaticRendererScene(scene, origin, direction);
      assert.equal(actual?.triangleIndex, expected?.triangleIndex);
      assert.equal(actual?.distance, expected?.distance);
    }
  }
  assert.ok(indexReads > 0);
});
