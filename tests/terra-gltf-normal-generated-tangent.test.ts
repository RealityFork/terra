import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { generateGltfTangents } from '../src/terra/gltf/gltf-tangents.ts';

test('generated-tangent normal fixture has no TANGENT and yields a valid cluster-indexed frame', async () => {
  const bytes = new Uint8Array(await readFile(
    new URL('./fixtures/public/terra-test-normal-generated-tangent.glb', import.meta.url),
  ));
  const document = parseGLB(bytes).json;
  const primitiveJson = (document.meshes as Array<{ primitives: Array<{ attributes: Record<string, number>; indices: number }> }>)[0]
    .primitives[0];
  assert.equal(primitiveJson.attributes.TANGENT, undefined);
  assert.ok(primitiveJson.attributes.NORMAL !== undefined);
  assert.ok(primitiveJson.attributes.TEXCOORD_0 !== undefined);

  let closeCount = 0;
  const bitmap = { width: 2, height: 2, close() { closeCount += 1; } } as unknown as ImageBitmap;
  const textured = await parseTexturedSceneGLB(bytes, {
    async createImageBitmap(blob) {
      assert.equal(blob.type, 'image/png');
      return bitmap;
    },
  });
  const primitive = textured.primitives[0]!;
  const uv = primitive.attributes.TEXCOORD_0!;
  const tangents = generateGltfTangents({
    positions: primitive.positions,
    normals: primitive.normals!,
    texcoords: uv.values,
    indices: primitive.indices,
  });
  assert.equal(tangents.length, primitive.positions.length / 3 * 4);
  for (let vertex = 0; vertex < primitive.positions.length / 3; vertex += 1) {
    const offset = vertex * 4;
    assert.ok(Math.abs(tangents[offset]! - 1) < 1e-6);
    assert.ok(Math.abs(tangents[offset + 1]!) < 1e-6);
    assert.ok(Math.abs(tangents[offset + 2]!) < 1e-6);
    assert.equal(tangents[offset + 3], 1);
  }

  const staticData = parseStaticGLB(bytes, {
    sceneHandling: 'external',
    textureHandling: 'external',
  });
  const clustered = prepareGltfClusterScene({
    scene: textured.scene,
    primitives: textured.primitives,
    materials: staticData.materials,
  });
  assert.deepEqual(Array.from(clustered.primitives[0]!.indices), Array.from(primitive.indices));
  assert.equal(clustered.primitives[0]!.indices.length, 6);
  assert.ok(clustered.clusters.every((cluster) => cluster.primitive.indices.every((index) => index < primitive.positions.length / 3)));

  textured.dispose();
  assert.equal(closeCount, 1);
});
