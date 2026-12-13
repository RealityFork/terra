import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerSkinPose, ViewerSkinPoseError } from '../src/terra/viewer/animation/viewer-skinning-pose.ts';
import { computeSkinJointMatrices, type GltfSkin } from '../src/terra/gltf/animation/gltf-skinning.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function translation(x: number, y = 0, z = 0): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
}

function skin(joints: readonly Node[], inverseBindMatrices?: readonly Float32Array[]): GltfSkin {
  return {
    skinIndex: 3,
    name: 'test',
    jointNodeIndices: joints.map((_, index) => index),
    joints,
    skeletonNodeIndex: undefined,
    skeleton: undefined,
    inverseBindMatrices: inverseBindMatrices ?? joints.map(() => identity()),
  };
}

function close(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance = 1e-5): void {
  assert.equal(actual.length, expected.length);
  for (let index = 0; index < actual.length; index += 1) {
    assert.ok(
      Math.abs(actual[index]! - expected[index]!) <= tolerance,
      `matrix component ${index}: expected ${expected[index]}, got ${actual[index]}`,
    );
  }
}

test('viewer pose is mesh-relative, includes inverse bind, and reuses its matrix palette across updates', () => {
  const root = new Node('root');
  const mesh = new Node('mesh', translation(10, 0, 0));
  const joint = new Node('joint', translation(12, 3, 0));
  root.add(mesh);
  root.add(joint);
  const bind = translation(-1, -3, 0);
  const pose = createViewerSkinPose(skin([joint], [bind]), mesh);

  assert.equal(pose.skinIndex, 3);
  assert.equal(pose.jointCount, 1);
  assert.equal(pose.byteLength, 64);
  const palette = pose.matrices;
  close(palette, translation(1, 0, 0));

  joint.setLocalMatrix(translation(15, 4, 0));
  const refreshed = pose.update();
  assert.equal(refreshed, palette);
  close(refreshed, translation(4, 1, 0));
});

test('failed update leaves the last complete palette intact', () => {
  const mesh = new Node('mesh');
  const first = new Node('first joint', translation(1, 0, 0));
  const second = new Node('second joint', translation(2, 0, 0));
  const pose = createViewerSkinPose(skin([first, second]), mesh);
  const previous = pose.matrices.slice();

  first.setLocalMatrix(translation(9, 0, 0));
  const invalidJoint = identity();
  invalidJoint[3] = 0.5;
  second.setLocalMatrix(invalidJoint);
  assert.throws(() => pose.update(), /must be affine/);
  close(pose.matrices, previous);
});

test('one shared skin produces distinct palettes for different mesh instances', () => {
  const root = new Node('root');
  const meshA = new Node('mesh A', translation(5, 0, 0));
  const meshB = new Node('mesh B', translation(20, 0, 0));
  const joint = new Node('joint', translation(8, 2, 0));
  root.add(meshA);
  root.add(meshB);
  root.add(joint);
  const sharedSkin = skin([joint]);

  const poseA = createViewerSkinPose(sharedSkin, meshA);
  const poseB = createViewerSkinPose(sharedSkin, meshB);
  close(poseA.matrices, translation(3, 2, 0));
  close(poseB.matrices, translation(-12, 2, 0));
});

test('supports exact caller-provided output and rejects wrong output length', () => {
  const mesh = new Node('mesh');
  const joint = new Node('joint', translation(2, 0, 0));
  const sourceSkin = skin([joint]);
  const out = new Float32Array(16);
  assert.equal(computeSkinJointMatrices(sourceSkin, mesh, out), out);
  close(out, translation(2, 0, 0));
  assert.throws(() => computeSkinJointMatrices(sourceSkin, mesh, new Float32Array(32)), /exactly 16/);
});

test('caller output cannot alias inverse binds and remains unchanged when a later joint fails', () => {
  const joint = new Node('joint');
  const backing = new ArrayBuffer(20 * Float32Array.BYTES_PER_ELEMENT);
  const inverseBind = new Float32Array(backing, 0, 16);
  inverseBind.set(translation(-2, 0, 0));
  const overlappingOutput = new Float32Array(backing, 4 * Float32Array.BYTES_PER_ELEMENT, 16);
  const input = skin([joint], [inverseBind]);
  const bindBefore = inverseBind.slice();
  assert.throws(
    () => computeSkinJointMatrices(input, new Node('mesh'), overlappingOutput),
    /overlaps inverse bind matrix/,
  );
  close(inverseBind, bindBefore);
  close(computeSkinJointMatrices(input, new Node('mesh')), translation(-2, 0, 0));

  const second = new Node('second joint', translation(4, 0, 0));
  const malformed = identity();
  malformed[3] = 0.25;
  second.setLocalMatrix(malformed);
  const batch = skin([joint, second]);
  const output = new Float32Array(32).fill(17);
  const before = output.slice();
  assert.throws(() => computeSkinJointMatrices(batch, new Node('mesh'), output), /must be affine/);
  close(output, before);

  const largeJoint = new Node('large joint', translation(3e38, 0, 0));
  const overflowBatch = skin(
    [joint, largeJoint],
    [identity(), translation(3e38, 0, 0)],
  );
  assert.throws(
    () => computeSkinJointMatrices(overflowBatch, new Node('mesh'), output),
    /outside finite Float32 range/,
  );
  close(output, before);
});

test('pose snapshots static skin order and inverse binds against caller mutation', () => {
  const originalJoint = new Node('original joint', translation(10, 0, 0));
  const replacementJoint = new Node('replacement joint', translation(90, 0, 0));
  const binds = [translation(-2, 0, 0)];
  const source = skin([originalJoint], binds);
  const pose = createViewerSkinPose(source, new Node('mesh'));
  (source.joints as Node[])[0] = replacementJoint;
  binds[0]![12] = 700;
  originalJoint.setLocalMatrix(translation(11, 0, 0));
  close(pose.update(), translation(9, 0, 0));
});

test('enforces configurable joint and packed-byte budgets before creating a pose', () => {
  const nodes = [new Node('j0'), new Node('j1')];
  const sourceSkin = skin(nodes);
  const exact = createViewerSkinPose(sourceSkin, new Node('mesh'), {
    maxJointCount: 2,
    maxMatrixBytes: 128,
  });
  assert.equal(exact.byteLength, 128);
  assert.equal(exact.persistentCpuBytes, 256, 'persistent CPU footprint is two per-buffer palettes');
  assert.throws(
    () => createViewerSkinPose(sourceSkin, new Node('mesh'), { maxJointCount: 1 }),
    /exceeds viewer limit/,
  );
  const oversizedBeforeValidation = {
    ...sourceSkin,
    joints: new Array<Node>(1025).fill(null as unknown as Node),
  } as GltfSkin;
  assert.throws(
    () => createViewerSkinPose(oversizedBeforeValidation, new Node('mesh')),
    /exceeds viewer limit/,
  );
  assert.throws(
    () => createViewerSkinPose(sourceSkin, new Node('mesh'), { maxMatrixBytes: 127 }),
    /exceeds viewer limit/,
  );
  assert.throws(
    () => createViewerSkinPose(sourceSkin, new Node('mesh'), { maxJointCount: 0 }),
    /positive safe integer/,
  );
});

test('rejects malformed skin palette, projective inverse bind, and singular mesh transforms', () => {
  const joint = new Node('joint');
  const mesh = new Node('mesh');
  const malformed = { ...skin([joint]), inverseBindMatrices: [] } as unknown as GltfSkin;
  assert.throws(() => createViewerSkinPose(malformed, mesh), /exactly one inverse bind/);

  const projective = identity();
  projective[3] = 0.25;
  assert.throws(
    () => createViewerSkinPose(skin([joint], [projective]), mesh),
    /must be affine/,
  );

  const singularMesh = new Node('singular mesh', new Float32Array([
    1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
  ]));
  assert.throws(
    () => createViewerSkinPose(skin([joint]), singularMesh),
    (error: unknown) => error instanceof ViewerSkinPoseError && /singular/.test(error.message),
  );
});

test('rejects nodes and options outside the viewer contract', () => {
  assert.throws(
    () => createViewerSkinPose(skin([new Node('joint')]), {} as Node),
    /meshNode must be a Terra Node/,
  );
  assert.throws(
    () => createViewerSkinPose(skin([new Node('joint')]), new Node(), { maxMatrixBytes: Number.NaN }),
    /positive safe integer/,
  );
});
