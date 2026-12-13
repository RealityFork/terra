import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseAnimatedTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';

test('emissive fixture shares one sRGB texture with base color and preserves animation', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test-emissive.glb', import.meta.url));
  let decoded = 0;
  let closed = 0;
  const bitmap = {
    width: 2,
    height: 2,
    close() { closed += 1; },
  } as unknown as ImageBitmap;

  const scene = await parseAnimatedTexturedSceneGLB(new Uint8Array(bytes), {
    createImageBitmap: async (blob) => {
      decoded += 1;
      assert.equal(blob.type, 'image/png');
      return bitmap;
    },
  });
  const material = scene.materialDescriptors.materials[0]!;

  assert.equal(scene.primitives.length, 1);
  assert.equal(scene.primitives[0]!.attributes.TEXCOORD_0!.count, 4);
  assert.equal(material.textures.baseColor?.index, 0);
  assert.equal(material.textures.baseColor?.colorSpace, 'srgb');
  assert.equal(material.textures.emissive?.index, 0);
  assert.equal(material.textures.emissive?.colorSpace, 'srgb');
  assert.equal(material.textures.metallicRoughness?.colorSpace, 'linear');
  assert.deepEqual(Array.from(material.parameters.emissiveFactor), [1, 0.65, 0.35]);
  assert.equal(scene.textureImages.textures[0]!.image, scene.textureImages.textures[1]!.image);
  assert.equal(decoded, 1, 'baseColor, emissive and MR links resolve one embedded images[] bitmap');

  assert.equal(scene.animations.length, 1);
  assert.equal(scene.animations[0]!.duration, 2);
  scene.animations[0]!.update(1);
  assert.ok(Math.abs(scene.scene.meshInstances[0]!.node.worldMatrix[12]! - 0.16) < 1e-6);

  scene.dispose();
  scene.dispose();
  assert.equal(closed, 1);
});
