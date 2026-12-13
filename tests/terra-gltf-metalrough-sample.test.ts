import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';

test('metallic-roughness fixture maps the shared PNG as sRGB and linear without extra decode', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test-metalrough.glb', import.meta.url));
  let decoded = 0;
  let closed = 0;
  const bitmap = {
    width: 2,
    height: 2,
    close() { closed += 1; },
  } as unknown as ImageBitmap;

  const scene = await parseTexturedSceneGLB(new Uint8Array(bytes), {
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
  assert.equal(material.textures.metallicRoughness?.index, 1);
  assert.equal(material.textures.metallicRoughness?.colorSpace, 'linear');
  assert.equal(material.parameters.pbrMetallicRoughness.metallicFactor, 0.85);
  assert.equal(material.parameters.pbrMetallicRoughness.roughnessFactor, 0.72);
  assert.equal(scene.textureImages.textures.length, 2);
  assert.equal(scene.textureImages.textures[0]!.image, scene.textureImages.textures[1]!.image);
  assert.equal(decoded, 1, 'two texture color-space uses share one decoded image');
  scene.dispose();
  scene.dispose();
  assert.equal(closed, 1);
});
