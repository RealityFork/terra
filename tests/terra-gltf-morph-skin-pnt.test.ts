import assert from 'node:assert/strict';
import test from 'node:test';
import {
  prepareGltfGpuMorphSkinPntGlb,
  GltfGpuMorphSkinPntAdapterError,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  skinMorphPntAttributesCpu,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import { GltfGpuSkinningPntError } from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';
import { buildMorphSkinPntGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-fixture.ts';

function prepare(options: Parameters<typeof buildMorphSkinPntGlb>[0] = {}) {
  return prepareGltfGpuMorphSkinPntGlb(
    buildMorphSkinPntGlb(options),
    { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
  );
}

function rz(degrees: 90 | -90, tx = 0, ty = 0): number[] {
  const positive = degrees === 90;
  return [
    0, positive ? 1 : -1, 0, 0,
    positive ? -1 : 1, 0, 0, 0,
    0, 0, 1, 0,
    tx, ty, 0, 1,
  ];
}

test('actual GLB adapter preserves targets and skin attributes for CPU morph→skin oracle', () => {
  const prepared = prepare({ twoJointBlend: true });
  assert.equal(prepared.morph.vertexCount, 3);
  assert.equal(prepared.morph.targetCount, 2);
  assert.equal(prepared.source.jointCount, 2);
  assert.deepEqual(Array.from(prepared.jointNodeIndices), [1, 2]);
  assert.deepEqual(Array.from(prepared.source.jointIndices0.slice(0, 4)), [0, 1, 0, 0]);
  assert.deepEqual(Array.from(prepared.source.weights0.slice(0, 4)), [0.25, 0.75, 0, 0]);

  const matrices = new Float32Array([
    ...rz(90, 2, 0),
    ...rz(-90, 0, 0),
  ]);
  const frame = skinMorphPntAttributesCpu(prepared, [0.5, 0.75], matrices);
  // v0 after morph is (-.275,-.2,0); the weighted skin transform is
  // [.5 0; 0 -.5] with x translation .5, yielding (.4,.1375,0).
  assert.ok(Math.abs(frame.positions[0]! - 0.4) < 2e-6);
  assert.ok(Math.abs(frame.positions[1]! - 0.1375) < 2e-6);
  assert.ok(Math.abs(frame.positions[2]!) < 1e-7);

  // Applying skin to the base first and adding untransformed morph deltas would
  // produce a visibly different answer; this assertion pins the operation order.
  const wrongOrderX = 0.35 + 0.075;
  const wrongOrderY = 0.175 + 0.1;
  assert.ok(Math.abs(frame.positions[0]! - wrongOrderX) > 0.02);
  assert.ok(Math.abs(frame.positions[1]! - wrongOrderY) > 0.02);
  for (let vertex = 0; vertex < 3; vertex += 1) {
    const at = vertex * 3;
    const tangent = vertex * 4;
    const dot = frame.normals[at]! * frame.tangents[tangent]! +
      frame.normals[at + 1]! * frame.tangents[tangent + 1]! +
      frame.normals[at + 2]! * frame.tangents[tangent + 2]!;
    assert.ok(Math.abs(dot) < 2e-6);
    assert.equal(frame.tangents[tangent + 3], 1);
  }
});

test('two frames use independent morph weights and joint poses', () => {
  const prepared = prepare({ twoJointBlend: true });
  const poseA = new Float32Array([...rz(90, 2, 0), ...rz(-90)]);
  const poseB = new Float32Array([...rz(90, 0, 1), ...rz(-90, 0, -1)]);
  const frameA = skinMorphPntAttributesCpu(prepared, [0.5, 0], poseA);
  const frameB = skinMorphPntAttributesCpu(prepared, [0, 1], poseB);
  assert.notDeepEqual(Array.from(frameA.positions), Array.from(frameB.positions));
  assert.notDeepEqual(Array.from(frameA.normals), Array.from(frameB.normals));
});

test('ordinary GLB input works when SharedArrayBuffer is not exposed globally', () => {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'SharedArrayBuffer');
  assert.ok(descriptor, 'runtime exposes a replaceable SharedArrayBuffer global for this test');
  try {
    Object.defineProperty(globalThis, 'SharedArrayBuffer', { ...descriptor, value: undefined });
    const prepared = prepareGltfGpuMorphSkinPntGlb(
      buildMorphSkinPntGlb(),
      { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
    );
    assert.equal(prepared.morph.vertexCount, 3);
  } finally {
    Object.defineProperty(globalThis, 'SharedArrayBuffer', descriptor);
  }
});

test('combined decoded and prepared caps are preflighted before adapter returns', () => {
  assert.throws(
    () => prepareGltfGpuMorphSkinPntGlb(
      buildMorphSkinPntGlb({ twoJointBlend: true }),
      { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
      { maxDecodedBytes: 743 },
    ),
    (error: unknown) => error instanceof GltfGpuMorphSkinPntAdapterError &&
      /combined morph\+skin accessor decoding/.test(error.message),
  );
  assert.throws(
    () => prepareGltfGpuMorphSkinPntGlb(
      buildMorphSkinPntGlb({ twoJointBlend: true }),
      { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
      { maxPreparedBytes: 365 },
    ),
    (error: unknown) => error instanceof GltfGpuMorphSkinPntAdapterError &&
      /combined morph\+skin prepared arrays/.test(error.message),
  );
  const exact = prepareGltfGpuMorphSkinPntGlb(
    buildMorphSkinPntGlb({ twoJointBlend: true }),
    { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 },
    { maxDecodedBytes: 744, maxPreparedBytes: 366 },
  );
  assert.equal(exact.preparedBytes, 366);
});

test('adapter rejects transparent material, tangent morph deltas and invalid joint streams', () => {
  assert.throws(() => prepare({ alphaMode: 'BLEND' }), GltfGpuMorphSkinPntAdapterError);
  assert.throws(() => prepare({ tangentMorph: true }), /unsupported for morph\+skin/);
  assert.throws(() => prepare({ invalidJointNode: true }), /outside glTF nodes/);

  const prepared = prepare();
  const invalid = {
    ...prepared,
    source: {
      ...prepared.source,
      weights0: new Float32Array(prepared.source.weights0.length),
    },
  };
  assert.throws(
    () => skinMorphPntAttributesCpu(invalid, [0, 0], rz(90)),
    GltfGpuSkinningPntError,
  );
});
