import test from 'node:test';
import assert from 'node:assert/strict';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { calculateBounds, modelUniforms, prepareInstanceTransforms } from '../src/terra/viewer/viewer-scene-geometry.ts';

test('imported transformed and mirrored nodes preserve scene bounds and model uniforms', () => {
  const q = Math.SQRT1_2;
  const scene = importGltfScene({
    meshes: [{ primitives: [{}] }],
    nodes: [
      { mesh: 0, translation: [10, 20, 30], rotation: [0, 0, q, q], scale: [-2, 3, 1] },
      { mesh: 0, translation: [-5, 0, 0], scale: [0, 1, 1] },
    ],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
  });
  const primitive = { meshIndex: 0, positions: new Float32Array([0, 0, 0, 1, 2, 1]) } as StaticPrimitive;
  const { transforms, skippedSingular } = prepareInstanceTransforms({ scene, primitives: [primitive], materials: [], animations: [] });
  assert.equal(skippedSingular, 1);
  assert.equal(transforms[0]!.singular, false);
  assert.ok(transforms[0]!.determinant < 0);
  assert.equal(transforms[1]!.singular, true);
  const bounds = calculateBounds([primitive], [transforms[0]!]);
  for (const [actual, expected] of [...bounds.min, ...bounds.max].map((value, index) =>
    [value, [4, 18, 30, 10, 20, 31][index]!] as const)) {
    assert.ok(Math.abs(actual - expected) < 1e-5, `${actual} differs from ${expected}`);
  }
  const uniforms = modelUniforms(transforms[0]!);
  assert.deepEqual([...uniforms.slice(0, 16)], [...transforms[0]!.modelMatrix]);
  assert.equal(uniforms[32], -1);
  assert.ok([...modelUniforms(transforms[1]!)].every(value => value === 0));
});

test('empty imported scene cannot produce viewer bounds', () => {
  const scene = importGltfScene({ scenes: [{ nodes: [] }], scene: 0 });
  const prepared = prepareInstanceTransforms({ scene, primitives: [], materials: [], animations: [] });
  assert.equal(prepared.transforms.length, 0);
  assert.throws(() => calculateBounds([], prepared.transforms), /no visible mesh instances/);
});
