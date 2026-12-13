import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerSkinningBoundsUpdaterFromGltfInstance } from '../src/terra/viewer/animation/viewer-skinning-gltf-bounds-adapter.ts';
import { parseSkinnedSceneGLB, type GltfSkinnedMeshInstance, type GltfSkinnedPrimitive } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';

function parseFixture() {
  return parseSkinnedSceneGLB(createViewerSkinningGlbFixture());
}

function translation(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

test('adapts parsed shared geometry and skin arrays without copying vertex streams', () => {
  const scene = parseFixture();
  const [near, far] = scene.meshInstances;
  const primitive = scene.primitives[0]!;
  assert.ok(near && far);
  assert.equal(near!.primitives[0], primitive);
  assert.equal(far!.primitives[0], primitive);
  assert.equal(near!.skin, far!.skin);
  const references = {
    positions: primitive.positions,
    normals: primitive.normals,
    joints: primitive.jointIndices0,
    weights: primitive.weights0,
  };
  const nearUpdater = createViewerSkinningBoundsUpdaterFromGltfInstance(near!, primitive);
  const farUpdater = createViewerSkinningBoundsUpdaterFromGltfInstance(far!, primitive);
  assert.equal(nearUpdater.vertexCount, primitive.vertexCount);
  assert.equal(nearUpdater.jointCount, near!.skin.joints.length);
  assert.equal(farUpdater.vertexCount, primitive.vertexCount);
  assert.equal(farUpdater.jointCount, far!.skin.joints.length);
  assert.equal(primitive.positions, references.positions);
  assert.equal(primitive.normals, references.normals);
  assert.equal(primitive.jointIndices0, references.joints);
  assert.equal(primitive.weights0, references.weights);
  assert.equal(nearUpdater.persistentCpuBytes, 240,
    'only the two used joints and fixed-size workspaces are retained');

  const nearBounds = nearUpdater.update(scene.computeJointMatrices(near!), near!.node.worldMatrix);
  const nearMinX = nearBounds.min[0]!;
  const farBounds = farUpdater.update(scene.computeJointMatrices(far!), far!.node.worldMatrix);
  assert.ok(Math.abs(nearMinX - farBounds.min[0]!) <= 1e-4);
  assert.ok(Number.isFinite(farBounds.min[0]));
  assert.ok(Number.isFinite(farBounds.max[0]));
});

test('one updater can be reused for instances sharing the same primitive and skin', () => {
  const scene = parseFixture();
  const [near, far] = scene.meshInstances;
  const primitive = scene.primitives[0]!;
  assert.ok(near && far);
  const updater = createViewerSkinningBoundsUpdaterFromGltfInstance(near!, primitive);
  const first = updater.update(scene.computeJointMatrices(near!), near!.node.worldMatrix);
  const nearMinX = first.min[0]!;
  const nearMaxX = first.max[0]!;
  const second = updater.update(scene.computeJointMatrices(far!), far!.node.worldMatrix);
  assert.equal(first, second, 'updater intentionally reuses its output AABB');
  assert.ok(Math.abs(second.min[0]! - nearMinX) <= 1e-4);
  assert.ok(Math.abs(second.max[0]! - nearMaxX) <= 1e-4);
});

test('rejects foreign primitive, inconsistent instance skin ownership, count mismatch and caps', () => {
  const scene = parseFixture();
  const [instance] = scene.meshInstances;
  const primitive = scene.primitives[0]!;
  assert.ok(instance);
  const wrongMesh = { ...primitive, meshIndex: primitive.meshIndex + 1 } as GltfSkinnedPrimitive;
  assert.throws(() => createViewerSkinningBoundsUpdaterFromGltfInstance(instance!, wrongMesh), /not owned/);

  const wrongSkin = { ...instance!, skinIndex: instance!.skinIndex + 1 } as GltfSkinnedMeshInstance;
  assert.throws(() => createViewerSkinningBoundsUpdaterFromGltfInstance(wrongSkin, primitive), /skin index does not match/);

  const wrongCount = { ...primitive, vertexCount: primitive.vertexCount + 1 } as GltfSkinnedPrimitive;
  const malformedInstance = { ...instance!, primitives: [wrongCount] } as GltfSkinnedMeshInstance;
  assert.throws(() => createViewerSkinningBoundsUpdaterFromGltfInstance(malformedInstance, wrongCount), /counts are inconsistent/);

  assert.throws(
    () => createViewerSkinningBoundsUpdaterFromGltfInstance(instance!, primitive, { maxVertices: primitive.vertexCount - 1 }),
    /exceeds limit/,
  );
  assert.throws(() => createViewerSkinningBoundsUpdaterFromGltfInstance(instance!, primitive, { maxJoints: 1 }), /jointCount must be in/);
});

test('preserves JOINTS_0 ordinal semantics when shared geometry is used with another skin joint order', () => {
  const scene = parseFixture();
  const [instance] = scene.meshInstances;
  const primitive = scene.primitives[0]!;
  assert.ok(instance);
  const originalSkin = instance!.skin;
  assert.ok(originalSkin.joints.length >= 2);

  const reorderedSkin = {
    ...originalSkin,
    joints: [...originalSkin.joints].reverse(),
    jointNodeIndices: [...originalSkin.jointNodeIndices].reverse(),
    inverseBindMatrices: [...originalSkin.inverseBindMatrices].reverse(),
  };
  const reorderedInstance = { ...instance!, skin: reorderedSkin } as GltfSkinnedMeshInstance;
  const updater = createViewerSkinningBoundsUpdaterFromGltfInstance(reorderedInstance, primitive);
  const palette = new Float32Array(updater.jointCount * 16);
  for (let joint = 0; joint < updater.jointCount; joint += 1) {
    palette.set(translation(joint * 7, joint * -3, joint * 2), joint * 16);
  }
  const bounds = updater.update(palette, translation(0, 0, 0));

  for (let vertex = 0; vertex < primitive.vertexCount; vertex += 1) {
    const p = vertex * 3;
    const j = vertex * 4;
    let expectedX = 0;
    let expectedY = 0;
    let expectedZ = 0;
    for (let influence = 0; influence < 4; influence += 1) {
      const joint = primitive.jointIndices0[j + influence]!;
      const weight = primitive.weights0[j + influence]!;
      const matrix = joint * 16;
      expectedX += (primitive.positions[p]! + palette[matrix + 12]!) * weight;
      expectedY += (primitive.positions[p + 1]! + palette[matrix + 13]!) * weight;
      expectedZ += (primitive.positions[p + 2]! + palette[matrix + 14]!) * weight;
    }
    assert.ok(expectedX >= bounds.min[0]! && expectedX <= bounds.max[0]!, `vertex ${vertex} X`);
    assert.ok(expectedY >= bounds.min[1]! && expectedY <= bounds.max[1]!, `vertex ${vertex} Y`);
    assert.ok(expectedZ >= bounds.min[2]! && expectedZ <= bounds.max[2]!, `vertex ${vertex} Z`);
  }
});

test('bounds summary is an input snapshot and must be rebuilt after source mutation', () => {
  const scene = parseFixture();
  const [instance] = scene.meshInstances;
  const primitive = scene.primitives[0]!;
  assert.ok(instance);
  const updater = createViewerSkinningBoundsUpdaterFromGltfInstance(instance!, primitive);
  const originalX = primitive.positions[0]!;
  const before = updater.update(scene.computeJointMatrices(instance!), instance!.node.worldMatrix);
  const beforeMaxX = before.max[0]!;
  try {
    primitive.positions[0] = originalX + 100;
    const unchangedSummary = updater.update(scene.computeJointMatrices(instance!), instance!.node.worldMatrix);
    assert.equal(unchangedSummary.max[0], beforeMaxX,
      'the updater retains summarized source extrema and does not follow later array mutation');

    const rebuilt = createViewerSkinningBoundsUpdaterFromGltfInstance(instance!, primitive);
    const rebuiltBounds = rebuilt.update(scene.computeJointMatrices(instance!), instance!.node.worldMatrix);
    assert.ok(rebuiltBounds.max[0]! > beforeMaxX + 50,
      'rebuilding after mutation captures the changed source POSITION');
  } finally {
    primitive.positions[0] = originalX;
  }
});

test('rejects out-of-range joints and invalid weights before returning bounds updater', () => {
  const scene = parseFixture();
  const [instance] = scene.meshInstances;
  const primitive = scene.primitives[0]!;
  assert.ok(instance);
  const previousJoint = primitive.jointIndices0[0]!;
  primitive.jointIndices0[0] = instance!.skin.joints.length;
  try {
    assert.throws(
      () => createViewerSkinningBoundsUpdaterFromGltfInstance(instance!, primitive),
      /outside \[0,/,
    );
  } finally {
    primitive.jointIndices0[0] = previousJoint;
  }

  const previousWeight = primitive.weights0[0]!;
  primitive.weights0[0] = -0.25;
  try {
    assert.throws(
      () => createViewerSkinningBoundsUpdaterFromGltfInstance(instance!, primitive),
      /invalid weight/,
    );
  } finally {
    primitive.weights0[0] = previousWeight;
  }
});
