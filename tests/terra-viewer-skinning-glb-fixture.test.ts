import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { createViewerSkinPose } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';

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

function worldPositions(
  instance: { readonly node: { readonly worldMatrix: ArrayLike<number> } },
  positions: ArrayLike<number>,
): Float32Array {
  const matrix = instance.node.worldMatrix;
  const output = new Float32Array(positions.length);
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    const offset = vertex * 3;
    const x = positions[offset]!;
    const y = positions[offset + 1]!;
    const z = positions[offset + 2]!;
    output[offset] = matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!;
    output[offset + 1] = matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!;
    output[offset + 2] = matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!;
  }
  return output;
}

function fixtureDocument(bytes: Uint8Array): Record<string, unknown> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLength = view.getUint32(12, true);
  return JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength))) as Record<string, unknown>;
}

test('self-authored shared-skin GLB imports, animates and matches independent local/world expectations', () => {
  const bytes = createViewerSkinningGlbFixture();
  const document = fixtureDocument(bytes);
  const materials = document.materials as Array<Record<string, unknown>>;
  assert.equal(materials[0]?.alphaMode, 'OPAQUE');
  assert.equal(document.textures, undefined);
  assert.equal(document.images, undefined);
  assert.equal(document.extensionsUsed, undefined);
  assert.equal(document.extensionsRequired, undefined);
  const meshes = document.meshes as Array<{ primitives: Array<{ attributes: Record<string, number>; targets?: unknown }> }>;
  assert.deepEqual(Object.keys(meshes[0]!.primitives[0]!.attributes).sort(), ['JOINTS_0', 'NORMAL', 'POSITION', 'WEIGHTS_0']);
  assert.equal(meshes[0]!.primitives[0]!.targets, undefined);

  const imported = parseSkinnedSceneGLB(bytes);
  assert.equal(imported.meshInstances.length, 2);
  assert.equal(imported.primitives.length, 1);
  assert.equal(imported.animations.length, 1);

  const near = imported.meshInstances[0]!;
  const far = imported.meshInstances[1]!;
  const primitive = imported.primitives[0]!;
  assert.equal(near.primitives[0], primitive);
  assert.equal(far.primitives[0], primitive, 'instances should share one imported mesh primitive');
  assert.equal(near.skin, far.skin, 'instances should share the imported skin definition');
  assert.deepEqual([near.nodeIndex, far.nodeIndex], [3, 4]);
  assert.equal(instanceTransformX(near), 10);
  assert.equal(instanceTransformX(far), 20);
  assert.deepEqual(near.skin.jointNodeIndices, [1, 2]);
  assert.equal(near.skin.inverseBindMatrices.length, 2);
  assert.equal(near.skin.inverseBindMatrices[1]![13], -1, 'fixture must retain a non-identity inverse bind');
  assert.equal(primitive.vertexCount, 4);
  assert.equal(primitive.triangleCount, 2);
  assert.deepEqual([...primitive.indices], [0, 1, 2, 2, 1, 3]);
  assert.deepEqual(primitive.material.parameters.pbrMetallicRoughness.baseColorFactor, [0.25, 0.5, 0.75, 1]);
  assert.equal(primitive.material.parameters.pbrMetallicRoughness.metallicFactor, 0.2);
  assert.equal(primitive.material.parameters.pbrMetallicRoughness.roughnessFactor, 0.8);

  const nearPose = createViewerSkinPose(near.skin, near.node);
  const farPose = createViewerSkinPose(far.skin, far.node);
  close(nearPose.matrices, new Float32Array([...IDENTITY, ...IDENTITY]), 'near rest joint palette');
  close(farPose.matrices, new Float32Array([
    ...translation(-10, 0, 0),
    ...translation(-10, 0, 0),
  ]), 'far rest mesh-local joint palette');
  const nearRest = imported.skinPrimitiveCpu(near, 0);
  const farRest = imported.skinPrimitiveCpu(far, 0);
  close(nearRest.positions, new Float32Array([
    0, 0, 0,
    1, 0, 0,
    0, 1, 0,
    1, 1, 0,
  ]), 'independent near rest local positions');
  close(farRest.positions, new Float32Array([
    -10, 0, 0,
    -9, 0, 0,
    -10, 1, 0,
    -9, 1, 0,
  ]), 'independent far rest local positions');
  const restWorld = new Float32Array([
    10, 0, 0,
    11, 0, 0,
    10, 1, 0,
    11, 1, 0,
  ]);
  close(worldPositions(near, nearRest.positions), restWorld, 'near rest world positions');
  close(worldPositions(far, farRest.positions), restWorld, 'far rest world positions');

  imported.animations[0]!.update(1);
  const nearJoint1Lift = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 1, 0, 1,
  ]);
  const farJoint1Lift = new Float32Array([
    ...translation(-10, 0, 0),
    ...translation(-10, 1, 0),
  ]);
  close(nearPose.update(), new Float32Array([...IDENTITY, ...nearJoint1Lift]), 'near animated mesh-local palette');
  close(farPose.update(), farJoint1Lift, 'far animated mesh-local palette');
  const nearAnimated = imported.skinPrimitiveCpu(near, 0);
  const farAnimated = imported.skinPrimitiveCpu(far, 0);
  const animatedLocal = new Float32Array([
    0, 0, 0,
    1, 0.5, 0,
    0, 2, 0,
    1, 2, 0,
  ]);
  close(nearAnimated.positions, animatedLocal, 'independent near animated local positions');
  close(farAnimated.positions, new Float32Array([
    -10, 0, 0,
    -9, 0.5, 0,
    -10, 2, 0,
    -9, 2, 0,
  ]), 'independent far animated local positions');
  const animatedWorld = new Float32Array([
    10, 0, 0,
    11, 0.5, 0,
    10, 2, 0,
    11, 2, 0,
  ]);
  close(worldPositions(near, nearAnimated.positions), animatedWorld, 'near animated world positions');
  close(worldPositions(far, farAnimated.positions), animatedWorld, 'far animated world positions');
  close(nearAnimated.normals!, new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), 'animated normals');

  imported.animations[0]!.reset();
  close(nearPose.update(), new Float32Array([...IDENTITY, ...IDENTITY]), 'near reset palette');
  close(farPose.update(), new Float32Array([
    ...translation(-10, 0, 0),
    ...translation(-10, 0, 0),
  ]), 'far reset palette');
});

function translation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function instanceTransformX(instance: { readonly node: { readonly worldMatrix: ArrayLike<number> } }): number {
  return instance.node.worldMatrix[12]!;
}
