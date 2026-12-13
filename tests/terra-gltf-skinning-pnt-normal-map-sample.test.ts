import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { prepareViewerSkinnedPntNormalMapPrimitive } from '../src/terra/viewer/animation/viewer-skinning-pnt-normal-map-adapter.ts';
import {
  buildPntNormalMapGlbSample,
  PNT_NORMAL_MAP_PNG_BYTES,
} from './support/terra/fixtures/viewer-skinning-pnt-normal-map-fixture.ts';

test('synthetic sample is a self-contained GLB with skinned triangle, TANGENT, UV and embedded normal PNG payload', () => {
  const bytes = buildPntNormalMapGlbSample();
  const container = parseGLB(bytes);
  const document = container.json;
  const meshes = document.meshes as Array<{ primitives: Array<{ attributes: Record<string, number>; material: number }> }>;
  const attributes = meshes[0]!.primitives[0]!.attributes;
  assert.ok(Number.isSafeInteger(attributes.POSITION));
  assert.ok(Number.isSafeInteger(attributes.NORMAL));
  assert.ok(Number.isSafeInteger(attributes.TANGENT));
  assert.ok(Number.isSafeInteger(attributes.TEXCOORD_0));
  assert.ok(Number.isSafeInteger(attributes.JOINTS_0));
  assert.ok(Number.isSafeInteger(attributes.WEIGHTS_0));

  const materials = document.materials as Array<{ normalTexture: { index: number; scale: number } }>;
  assert.deepEqual(materials[0]!.normalTexture, { index: 0, scale: 0.65 });
  const images = document.images as Array<{ bufferView: number; mimeType: string }>;
  assert.equal(images[0]!.mimeType, 'image/png');
  const views = document.bufferViews as Array<{ byteOffset?: number; byteLength: number }>;
  const imageView = views[images[0]!.bufferView]!;
  const imageBytes = container.bin!.subarray(
    imageView.byteOffset ?? 0,
    (imageView.byteOffset ?? 0) + imageView.byteLength,
  );
  assert.deepEqual(imageBytes, PNT_NORMAL_MAP_PNG_BYTES);
  assert.deepEqual(Array.from(imageBytes.subarray(0, 8)), [137, 80, 78, 71, 13, 10, 26, 10]);

  const scene = parseSkinnedSceneGLB(bytes);
  const meshInstance = scene.meshInstances[0]!;
  const primitive = meshInstance.primitives[0]!;
  const prepared = prepareViewerSkinnedPntNormalMapPrimitive(primitive, meshInstance.skin.joints.length);
  assert.equal(prepared.plan.vertexCount, 3);
  assert.equal(prepared.plan.indexCount, 3);
  assert.equal(prepared.plan.normalTexture.scale, 0.65);
  assert.equal(prepared.pntSource.tangents.length, 12);
  assert.equal(prepared.geometry.attributes.TEXCOORD_0?.values.length, 6);
  assert.equal(prepared.geometry.attributes.TANGENT, undefined);
});
