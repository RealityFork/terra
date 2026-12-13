import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import {
  prepareViewerSkinnedPntNormalMapPrimitive,
  ViewerSkinnedPntNormalMapAdapterError,
} from '../src/terra/viewer/animation/viewer-skinning-pnt-normal-map-adapter.ts';
import { buildPntSkinningGlb } from './support/terra/fixtures/viewer-skinning-pnt-normal-map-fixture.ts';

test('GLB adapter separates deformed tangent source from UV/color geometry and keeps the normal material contract', () => {
  const imported = parseSkinnedSceneGLB(buildPntSkinningGlb({ normalMap: true }));
  const meshInstance = imported.meshInstances[0]!;
  const primitive = meshInstance.primitives[0]!;
  const prepared = prepareViewerSkinnedPntNormalMapPrimitive(primitive, meshInstance.skin.joints.length);

  assert.equal(prepared.plan.materialIndex, 0);
  assert.deepEqual(prepared.plan.normalTexture, {
    index: 0,
    texCoord: 0,
    scale: 0.65,
    colorSpace: 'linear',
  });
  assert.equal(prepared.drawArgs.indexCount, primitive.indices.length);
  assert.equal(prepared.pntSource.positions, primitive.positions);
  assert.equal(prepared.pntSource.normals, primitive.normals);
  assert.equal(prepared.pntSource.tangents, primitive.tangents);
  assert.equal(prepared.pntSource.jointIndices0, primitive.jointIndices0);
  assert.equal(prepared.pntSource.weights0, primitive.weights0);
  assert.equal(prepared.pntSource.jointCount, meshInstance.skin.joints.length);

  assert.equal(prepared.geometry.materialIndex, primitive.materialIndex ?? undefined);
  assert.equal(prepared.geometry.attributes.TEXCOORD_0?.componentsPerElement, 2);
  assert.equal(prepared.geometry.attributes.TANGENT, undefined);
  assert.equal(prepared.vertexBufferLayouts.length, 4);
  assert.deepEqual(prepared.vertexBufferLayouts.map((layout) => layout.arrayStride), [16, 16, 64, 16]);
  assert.deepEqual(prepared.vertexBufferLayouts[2]!.attributes.map((attribute) => attribute.shaderLocation), [2, 4]);
  assert.deepEqual(prepared.vertexBufferLayouts[3]!.attributes.map((attribute) => attribute.shaderLocation), [3]);
});

test('adapter fails closed for unsupported alpha modes and invalid tangent handedness', () => {
  const imported = parseSkinnedSceneGLB(buildPntSkinningGlb({ normalMap: true }));
  const primitive = imported.meshInstances[0]!.primitives[0]!;
  (primitive.material.parameters as { alphaMode: string }).alphaMode = 'MASK';
  assert.throws(
    () => prepareViewerSkinnedPntNormalMapPrimitive(primitive, 1),
    /OPAQUE materials only/,
  );
  (primitive.material.parameters as { alphaMode: string }).alphaMode = 'OPAQUE';
  (primitive.tangents as Float32Array)[3] = 0;
  assert.throws(
    () => prepareViewerSkinnedPntNormalMapPrimitive(primitive, 1),
    /TANGENT.w must be exactly/,
  );
});

test('adapter rejects invalid joint count and mismatched joint streams before creating a draw bundle', () => {
  const imported = parseSkinnedSceneGLB(buildPntSkinningGlb({ normalMap: true }));
  const primitive = imported.meshInstances[0]!.primitives[0]!;
  assert.throws(
    () => prepareViewerSkinnedPntNormalMapPrimitive(primitive, 0),
    ViewerSkinnedPntNormalMapAdapterError,
  );

  const broken = { ...primitive, jointIndices0: new Uint32Array(4) };
  assert.throws(
    () => prepareViewerSkinnedPntNormalMapPrimitive(broken, imported.meshInstances[0]!.skin.joints.length),
    /JOINTS_0 and WEIGHTS_0/,
  );
});
