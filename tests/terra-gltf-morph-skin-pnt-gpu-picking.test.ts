import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  cropGltfMorphSkinPntPickViewProjection,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gpu-picking.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function mul(matrix: ArrayLike<number>, value: readonly number[]): number[] {
  return [0, 1, 2, 3].map(row =>
    matrix[row]! * value[0]! + matrix[4 + row]! * value[1]! +
    matrix[8 + row]! * value[2]! + matrix[12 + row]! * value[3]!,
  );
}

test('one-pixel crop maps the requested source pixel center to target center and preserves depth', () => {
  for (const [x, y, width, height] of [[0, 0, 64, 48], [31, 17, 64, 48], [63, 47, 64, 48]] as const) {
    const crop = cropGltfMorphSkinPntPickViewProjection(IDENTITY, x, y, width, height);
    const ndcX = ((x + 0.5) * 2) / width - 1;
    const ndcY = 1 - ((y + 0.5) * 2) / height;
    const cropped = mul(crop, [ndcX, ndcY, 0.375, 1]);
    assert.ok(Math.abs(cropped[0]!) < 1e-6, 'selected source pixel maps to crop center x');
    assert.ok(Math.abs(cropped[1]!) < 1e-6, 'selected source pixel maps to crop center y');
    assert.equal(cropped[2], 0.375, 'WebGPU depth is unchanged');
    assert.equal(cropped[3], 1);
  }
});

test('one-pixel crop maps all source pixel edges to target edges', () => {
  for (const [x, y, width, height] of [[0, 0, 1, 1], [0, 0, 64, 48], [4, 2, 11, 7], [63, 47, 64, 48]] as const) {
    const crop = cropGltfMorphSkinPntPickViewProjection(IDENTITY, x, y, width, height);
    const left = 2 * x / width - 1, right = 2 * (x + 1) / width - 1;
    const top = 1 - 2 * y / height, bottom = 1 - 2 * (y + 1) / height;
    for (const [sourceX, sourceY, expectedX, expectedY] of [
      [left, top, -1, 1], [right, top, 1, 1], [left, bottom, -1, -1], [right, bottom, 1, -1],
    ]) {
      const result = mul(crop, [sourceX!, sourceY!, 0.375, 1]);
      assert.ok(Math.abs(result[0]! - expectedX!) < 1e-5);
      assert.ok(Math.abs(result[1]! - expectedY!) < 1e-5);
      assert.equal(result[2], 0.375);
      assert.equal(result[3], 1);
    }
  }
});

test('one-pixel crop rejects nonfinite matrices and invalid viewport coordinates', () => {
  const nonfinite = new Float32Array(IDENTITY);
  nonfinite[0] = Number.NaN;
  assert.throws(() => cropGltfMorphSkinPntPickViewProjection(nonfinite, 0, 0, 1, 1), /finite Float32/);
  assert.throws(() => cropGltfMorphSkinPntPickViewProjection(IDENTITY, -1, 0, 2, 2), /inside a positive viewport/);
  assert.throws(() => cropGltfMorphSkinPntPickViewProjection(IDENTITY, 0, 2, 2, 2), /inside a positive viewport/);
  assert.throws(() => cropGltfMorphSkinPntPickViewProjection(IDENTITY, 0, 0, 0, 2), /inside a positive viewport/);
});

test('actual generated OPAQUE normal-mapped GLB provides a shared animation pose for the pick fixture', () => {
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const parsed = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const primitive = parsed.meshInstances[0]!.primitives[0]!;
  assert.equal(primitive.material.parameters.alphaMode, 'OPAQUE');
  assert.equal(primitive.material.textures.normal?.texCoord, 0);
  assert.equal(primitive.tangents?.length, primitive.vertexCount * 4);
  assert.equal(prepared.morph.targetCount, 2);
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  try {
    controller.selectClip(0);
    const pose = controller.sample(0.5);
    assert.equal(pose.targetCount, 2);
    assert.equal(pose.weights.length, 2);
    assert.equal(pose.jointMatrices.length, 16);
    assert.ok([...pose.weights, ...pose.jointMatrices].every(Number.isFinite));
  } finally {
    controller.dispose();
  }
});
