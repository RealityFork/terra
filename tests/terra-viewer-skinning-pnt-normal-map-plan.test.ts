import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import {
  createViewerSkinnedPntNormalMapVertexBufferLayouts,
  planViewerSkinnedPntNormalMap,
} from '../src/terra/viewer/animation/viewer-skinning-pnt-normal-map-plan.ts';
import { buildPntSkinningGlb } from './support/terra/fixtures/viewer-skinning-pnt-normal-map-fixture.ts';

test('real GLB material and streams plan the PNT tangent slot and normal texture', () => {
  const imported = parseSkinnedSceneGLB(buildPntSkinningGlb({ normalMap: true }));
  const primitive = imported.meshInstances[0]!.primitives[0]!;
  const plan = planViewerSkinnedPntNormalMap(primitive);

  assert.equal(plan.meshIndex, 0);
  assert.equal(plan.primitiveIndex, 0);
  assert.equal(plan.vertexCount, 3);
  assert.equal(plan.indexCount, 3);
  assert.equal(plan.materialIndex, 0);
  assert.deepEqual(plan.normalTexture, {
    index: 0,
    texCoord: 0,
    scale: 0.65,
    colorSpace: 'linear',
  });
  assert.deepEqual(plan.vertexSlots, {
    positions: 0,
    normals: 1,
    sourceUvAndColor: 2,
    deformedTangents: 3,
  });

  const layouts = createViewerSkinnedPntNormalMapVertexBufferLayouts();
  assert.equal(layouts.length, 4);
  assert.deepEqual(layouts.map((layout) => layout.arrayStride), [16, 16, 64, 16]);
  assert.deepEqual(layouts[2]!.attributes, [
    { shaderLocation: 2, offset: 24, format: 'float32x2' },
    { shaderLocation: 4, offset: 48, format: 'float32x4' },
  ]);
  assert.deepEqual(layouts[3]!.attributes, [
    { shaderLocation: 3, offset: 0, format: 'float32x4' },
  ]);
});

test('planner rejects normal maps without explicit tangents, TEXCOORD_0, or a normal texture', () => {
  const noTangent = parseSkinnedSceneGLB(buildPntSkinningGlb({ normalMap: true, tangent: false }));
  assert.throws(
    () => planViewerSkinnedPntNormalMap(noTangent.meshInstances[0]!.primitives[0]!),
    /requires explicit FLOAT TANGENT/,
  );

  const noUv = parseSkinnedSceneGLB(buildPntSkinningGlb({ texcoord: false }));
  const noUvPrimitive = noUv.meshInstances[0]!.primitives[0]!;
  noUvPrimitive.material.textures.normal = {
    index: 0,
    texCoord: 0,
    colorSpace: 'linear',
    scale: 1,
  };
  assert.throws(() => planViewerSkinnedPntNormalMap(noUvPrimitive), /requires matching TEXCOORD_0/);

  const noNormalMap = parseSkinnedSceneGLB(buildPntSkinningGlb());
  assert.throws(
    () => planViewerSkinnedPntNormalMap(noNormalMap.meshInstances[0]!.primitives[0]!),
    /has no normalTexture/,
  );
});

test('planner fails closed on unsupported UV set or non-Float32 normal scale', () => {
  const imported = parseSkinnedSceneGLB(buildPntSkinningGlb({ normalMap: true }));
  const primitive = imported.meshInstances[0]!.primitives[0]!;
  const normal = primitive.material.textures.normal!;
  normal.texCoord = 1;
  assert.throws(() => planViewerSkinnedPntNormalMap(primitive), /TEXCOORD_0/);

  normal.texCoord = 0;
  normal.scale = Number.POSITIVE_INFINITY;
  assert.throws(() => planViewerSkinnedPntNormalMap(primitive), /Float32 scale/);
});

test('planner fails closed if prepared UV values become non-finite after import', () => {
  const imported = parseSkinnedSceneGLB(buildPntSkinningGlb({ normalMap: true }));
  const primitive = imported.meshInstances[0]!.primitives[0]!;
  (primitive.texcoords0 as Float32Array).fill(Number.NaN);
  assert.throws(() => planViewerSkinnedPntNormalMap(primitive), /finite Float32/);
});
