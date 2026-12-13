import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createViewerSkinningShowcaseGlbFixture } from './support/terra/fixtures/viewer-skinning-showcase-fixture.ts';

function close(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 1e-5): void {
  assert.equal(actual.length, expected.length, `${label}: array length`);
  for (let index = 0; index < actual.length; index += 1) {
    assert.ok(
      Math.abs(actual[index]! - expected[index]!) <= epsilon,
      `${label} component ${index}: expected ${expected[index]}, got ${actual[index]}`,
    );
  }
}

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function translated(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function worldPositions(
  node: { readonly worldMatrix: ArrayLike<number> },
  positions: ArrayLike<number>,
): Float32Array {
  const matrix = node.worldMatrix;
  const result = new Float32Array(positions.length);
  for (let index = 0; index < positions.length; index += 3) {
    const x = positions[index]!;
    const y = positions[index + 1]!;
    const z = positions[index + 2]!;
    result[index] = matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!;
    result[index + 1] = matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!;
    result[index + 2] = matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!;
  }
  return result;
}

test('two-object skin showcase stays in the supported GLB subset and has independent animated poses', () => {
  const bytes = createViewerSkinningShowcaseGlbFixture();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(view.getUint32(0, true), 0x46546c67, 'GLB magic');
  assert.equal(view.getUint32(4, true), 2, 'GLB version');
  assert.equal(view.getUint32(8, true), bytes.byteLength, 'GLB total length');
  const jsonLength = view.getUint32(12, true);
  const document = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength))) as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>>;
  assert.equal(materials.length, 2);
  assert.deepEqual(materials.map((material) => material.alphaMode), ['OPAQUE', 'OPAQUE']);
  assert.equal(document.textures, undefined);
  assert.equal(document.images, undefined);
  assert.equal(document.extensionsUsed, undefined);
  assert.equal(document.extensionsRequired, undefined);
  const skins = document.skins as unknown[];
  assert.equal(skins.length, 2);
  const meshes = document.meshes as Array<{ primitives: Array<{ attributes: Record<string, number>; targets?: unknown }> }>;
  assert.equal(meshes.length, 2);
  for (const mesh of meshes) {
    assert.deepEqual(
      Object.keys(mesh.primitives[0]!.attributes).sort(),
      ['JOINTS_0', 'NORMAL', 'POSITION', 'WEIGHTS_0'],
    );
    assert.equal(mesh.primitives[0]!.targets, undefined);
  }

  const imported = parseSkinnedSceneGLB(bytes);
  assert.equal(imported.meshInstances.length, 2);
  assert.equal(imported.primitives.length, 2);
  assert.equal(imported.animations.length, 1);
  const left = imported.meshInstances.find((instance) => instance.nodeIndex === 1)!;
  const right = imported.meshInstances.find((instance) => instance.nodeIndex === 4)!;
  assert.ok(left && right);
  assert.notEqual(left.skin, right.skin, 'the objects use separate skin definitions');
  assert.notEqual(left.skin.joints[0], right.skin.joints[0], 'the objects use separate skeleton nodes');
  assert.notEqual(left.primitives[0], right.primitives[0], 'the objects use separate mesh primitives');
  assert.deepEqual([left.skin.jointNodeIndices, right.skin.jointNodeIndices], [[2, 3], [5, 6]]);
  assert.equal(left.skin.inverseBindMatrices[1]![13], -0.5);
  assert.equal(right.skin.inverseBindMatrices[1]![13], -0.25);
  assert.equal(left.primitives[0]!.triangleCount, 2);
  assert.equal(right.primitives[0]!.triangleCount, 2);
  assert.deepEqual(left.primitives[0]!.material.parameters.pbrMetallicRoughness.baseColorFactor, [0.95, 0.22, 0.12, 1]);
  assert.deepEqual(right.primitives[0]!.material.parameters.pbrMetallicRoughness.baseColorFactor, [0.12, 0.38, 0.95, 1]);

  const leftPose = createViewerSkinPose(left.skin, left.node);
  const rightPose = createViewerSkinPose(right.skin, right.node);
  close(leftPose.matrices, new Float32Array([...IDENTITY, ...IDENTITY]), 'left bind palette');
  close(rightPose.matrices, new Float32Array([...IDENTITY, ...IDENTITY]), 'right bind palette');

  const leftRest = imported.skinPrimitiveCpu(left, 0);
  const rightRest = imported.skinPrimitiveCpu(right, 0);
  close(leftRest.positions, new Float32Array([
    -0.55, 0, 0, 0.55, 0, 0, -0.55, 1, 0, 0.55, 1, 0,
  ]), 'left rest local positions');
  close(rightRest.positions, new Float32Array([
    -0.42, 0, 0, 0.42, 0, 0, -0.42, 1.2, 0, 0.42, 1.2, 0,
  ]), 'right rest local positions');
  close(worldPositions(left.node, leftRest.positions), new Float32Array([
    -2.05, 0, 0, -0.95, 0, 0, -2.05, 1, 0, -0.95, 1, 0,
  ]), 'left rest world positions');
  close(worldPositions(right.node, rightRest.positions), new Float32Array([
    1.08, 0, 0, 1.92, 0, 0, 1.08, 1.2, 0, 1.92, 1.2, 0,
  ]), 'right rest world positions');

  imported.animations[0]!.update(1);
  const expectedLeftPalette = new Float32Array([...IDENTITY, ...translated(0, 0.5, 0)]);
  const expectedRightPalette = new Float32Array([...IDENTITY, ...translated(0.4, 0, 0)]);
  close(leftPose.update(), expectedLeftPalette, 'left animated palette');
  close(rightPose.update(), expectedRightPalette, 'right animated palette');

  const leftAnimated = imported.skinPrimitiveCpu(left, 0);
  const rightAnimated = imported.skinPrimitiveCpu(right, 0);
  close(leftAnimated.positions, new Float32Array([
    -0.55, 0, 0, 0.55, 0, 0, -0.55, 1.5, 0, 0.55, 1.5, 0,
  ]), 'left rising local positions');
  close(rightAnimated.positions, new Float32Array([
    -0.42, 0, 0, 0.42, 0, 0, -0.02, 1.2, 0, 0.82, 1.2, 0,
  ]), 'right sliding local positions');
  close(worldPositions(left.node, leftAnimated.positions), new Float32Array([
    -2.05, 0, 0, -0.95, 0, 0, -2.05, 1.5, 0, -0.95, 1.5, 0,
  ]), 'left animated world positions');
  close(worldPositions(right.node, rightAnimated.positions), new Float32Array([
    1.08, 0, 0, 1.92, 0, 0, 1.48, 1.2, 0, 2.32, 1.2, 0,
  ]), 'right animated world positions');

  imported.animations[0]!.reset();
  close(leftPose.update(), new Float32Array([...IDENTITY, ...IDENTITY]), 'left reset palette');
  close(rightPose.update(), new Float32Array([...IDENTITY, ...IDENTITY]), 'right reset palette');
});
