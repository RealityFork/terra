import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';

test('generated embedded occlusion GLB resolves linear R, strength, sampler, UV and one owned bitmap', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test-occlusion.glb', import.meta.url));
  const raw = parseGLB(bytes);
  assert.equal(raw.json.asset.version, '2.0');
  assert.equal(raw.json.images[0].mimeType, 'image/png');
  assert.deepEqual(raw.json.samplers[0], {
    magFilter: 9728,
    minFilter: 9728,
    wrapS: 33071,
    wrapT: 33071,
  });

  let decodes = 0;
  let closes = 0;
  const resolved = await parseTexturedSceneGLB(bytes, {
    createImageBitmap: async (blob) => {
      decodes += 1;
      assert.equal(blob.type, 'image/png');
      const bitmap = {
        width: 1,
        height: 1,
        close() { closes += 1; },
      };
      return bitmap as ImageBitmap;
    },
  });

  try {
    const material = resolved.materialDescriptors.materials[0];
    assert.deepEqual(material.textures.occlusion, {
      index: 0,
      texCoord: 0,
      colorSpace: 'linear',
      strength: 1,
    });
    assert.equal(resolved.textureImages.textures.length, 1);
    assert.equal(resolved.textureImages.textures[0].sampler.effective.magFilter, 9728);
    assert.equal(resolved.textureImages.textures[0].sampler.effective.minFilter, 9728);
    assert.equal(resolved.textureImages.textures[0].sampler.effective.wrapS, 33071);
    assert.equal(resolved.textureImages.textures[0].image.width, 1);
    assert.deepEqual(Array.from(resolved.primitives[0].attributes.TEXCOORD_0.values), [
      0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    ]);
    assert.equal(resolved.primitives[0].attributes.TANGENT.count, 3);
    assert.equal(decodes, 1);
  } finally {
    resolved.dispose();
    resolved.dispose();
  }
  assert.equal(closes, 1);
});
