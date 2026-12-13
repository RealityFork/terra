import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { determinant3x3 } from '../src/terra/geometry/normal-transform.ts';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';

test('normal-map comparison GLB uses the same PBR surface with flat and tilted linear normal maps', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test-normal.glb', import.meta.url));
  const decodedPngs: Uint8Array[] = [];
  let closeCount = 0;
  const bitmaps: ImageBitmap[] = [];
  const scene = await parseTexturedSceneGLB(bytes, {
    createImageBitmap: async (blob) => {
      assert.equal(blob.type, 'image/png');
      decodedPngs.push(new Uint8Array(await blob.arrayBuffer()));
      const bitmap = {
        width: 2,
        height: 2,
        close() { closeCount += 1; },
      } as unknown as ImageBitmap;
      bitmaps.push(bitmap);
      return bitmap;
    },
  });

  assert.equal(scene.primitives.length, 2, 'fixture contains adjacent reference and comparison planes');
  assert.equal(scene.textureImages.textures.length, 2);
  assert.equal(bitmaps.length, 2);
  assert.equal(scene.textureImages.textures[0]?.image, bitmaps[0]);
  assert.equal(scene.textureImages.textures[1]?.image, bitmaps[1]);
  assert.notDeepEqual(decodedPngs[0], decodedPngs[1], 'only the embedded normal image data differs');
  assert.equal(decodedPngs[0]?.length, decodedPngs[1]?.length);

  const flatMaterial = scene.materialDescriptors.materials[0]!;
  const tiltedMaterial = scene.materialDescriptors.materials[1]!;
  assert.deepEqual(
    Array.from(flatMaterial.parameters.pbrMetallicRoughness.baseColorFactor),
    Array.from(tiltedMaterial.parameters.pbrMetallicRoughness.baseColorFactor),
  );
  assert.equal(flatMaterial.parameters.pbrMetallicRoughness.metallicFactor,
    tiltedMaterial.parameters.pbrMetallicRoughness.metallicFactor);
  assert.equal(flatMaterial.parameters.pbrMetallicRoughness.roughnessFactor,
    tiltedMaterial.parameters.pbrMetallicRoughness.roughnessFactor);
  assert.deepEqual(flatMaterial.textures.normal, {
    index: 0, texCoord: 0, colorSpace: 'linear', scale: 1,
  });
  assert.deepEqual(tiltedMaterial.textures.normal, {
    index: 1, texCoord: 0, colorSpace: 'linear', scale: 1,
  });
  assert.equal(flatMaterial.textures.baseColor, null);
  assert.equal(tiltedMaterial.textures.baseColor, null);
  assert.equal(flatMaterial.textures.metallicRoughness, null);
  assert.equal(tiltedMaterial.textures.metallicRoughness, null);

  const [flatPrimitive, tiltedPrimitive] = scene.primitives;
  assert.ok(flatPrimitive && tiltedPrimitive);
  for (const primitive of [flatPrimitive, tiltedPrimitive]) {
    assert.equal(primitive.attributes.POSITION?.count, 4);
    assert.equal(primitive.attributes.NORMAL?.componentType, 5126);
    assert.equal(primitive.attributes.NORMAL?.componentsPerElement, 3);
    assert.equal(primitive.attributes.TANGENT?.componentType, 5126);
    assert.equal(primitive.attributes.TANGENT?.componentsPerElement, 4);
    assert.equal(primitive.attributes.TANGENT?.count, 4);
    assert.deepEqual(Array.from(primitive.attributes.TANGENT!.values), [
      1, 0, 0, 1,
      1, 0, 0, 1,
      1, 0, 0, 1,
      1, 0, 0, 1,
    ]);
    assert.equal(primitive.attributes.TEXCOORD_0?.count, 4);
  }
  assert.deepEqual(Array.from(flatPrimitive.positions), Array.from(tiltedPrimitive.positions),
    'both mesh primitives use the same local plane geometry');
  assert.deepEqual(Array.from(flatPrimitive.attributes.TEXCOORD_0!.values),
    Array.from(tiltedPrimitive.attributes.TEXCOORD_0!.values));
  const [flatNode, tiltedNode] = scene.scene.meshInstances;
  assert.ok(flatNode && tiltedNode);
  assert.ok(determinant3x3(flatNode.node.worldMatrix) > 0);
  assert.ok(determinant3x3(tiltedNode.node.worldMatrix) < 0,
    'the tilted comparison plane keeps a mirrored instance to exercise determinant handedness');

  scene.dispose();
  scene.dispose();
  assert.equal(closeCount, 2, 'each decoded bitmap is owned and closed exactly once');
});
