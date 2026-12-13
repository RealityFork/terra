import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { retainTextureUploadForRequest } from '../src/terra/materials/texture.ts';

function decoderFixture() {
  let decodes = 0;
  let closes = 0;
  const bitmap = {
    width: 8,
    height: 8,
    close() { closes += 1; },
  } as unknown as ImageBitmap;
  return {
    bitmap,
    get decodes() { return decodes; },
    get closes() { return closes; },
    async createImageBitmap(blob: Blob) {
      decodes += 1;
      assert.equal(blob.type, 'image/png');
      assert.ok(blob.size > 32, 'fixture embeds real compressed PNG bytes');
      return bitmap;
    },
  };
}

test('mipmap GLB fixture carries high-frequency UVs and minFilter 9987 end to end', async () => {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-mipmap.glb', import.meta.url)));
  const parsed = parseGLB(bytes);
  const texture = (parsed.json.textures as Array<{ sampler: number; source: number }>)[0];
  const sampler = (parsed.json.samplers as Array<{ magFilter: number; minFilter: number }>)[texture.sampler];
  assert.equal(sampler.minFilter, 9987);
  assert.equal(sampler.magFilter, 9729);
  const attributes = (parsed.json.meshes as Array<{ primitives: Array<{ attributes: { NORMAL: number; TEXCOORD_0: number } }> }>)[0]
    .primitives[0].attributes;
  const accessors = parsed.json.accessors as Array<{ bufferView: number; componentType: number; count: number; min?: number[]; max?: number[]; type: string }>;
  const normalAccessor = accessors[attributes.NORMAL];
  assert.equal(normalAccessor.componentType, 5126);
  assert.equal(normalAccessor.type, 'VEC3');
  assert.equal(normalAccessor.count, 4, 'one explicit normal per plane vertex enables cluster culling');
  const normalBufferView = (parsed.json.bufferViews as Array<{ byteOffset: number; byteLength: number }>)[normalAccessor.bufferView];
  const bin = parsed.bin;
  assert.ok(bin);
  const normalView = new DataView(bin.buffer, bin.byteOffset + normalBufferView.byteOffset, normalBufferView.byteLength);
  assert.deepEqual(Array.from({ length: 12 }, (_, index) => normalView.getFloat32(index * 4, true)),
    [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 'all vertex normals face the same direction');
  const uvAccessor = accessors[attributes.TEXCOORD_0];
  assert.deepEqual(uvAccessor.min, [0, 0]);
  assert.deepEqual(uvAccessor.max, [64, 64], 'repeated high-frequency UV range produces real minification');

  const decoder = decoderFixture();
  const scene = await parseTexturedSceneGLB(bytes, { createImageBitmap: decoder.createImageBitmap });
  assert.equal(scene.textureImages.textures[0].sampler.effective.minFilter, 9987);
  assert.equal(scene.textureImages.textures[0].image, decoder.bitmap);
  assert.equal(decoder.decodes, 1);
  scene.dispose();
  assert.equal(decoder.closes, 1);
});

test('stale async texture uploads are destroyed and never transferred to request ownership', () => {
  let destroyCount = 0;
  const texture = { destroy() { destroyCount += 1; } };
  const owned = new Set<typeof texture>();
  assert.throws(
    () => retainTextureUploadForRequest(texture, () => false, owned),
    /discarded because a newer GLB request replaced it/,
  );
  assert.equal(destroyCount, 1);
  assert.equal(owned.size, 0);
});

test('current async texture uploads enter request ownership for later cleanup', () => {
  let destroyCount = 0;
  const texture = { destroy() { destroyCount += 1; } };
  const owned = new Set<typeof texture>();
  assert.equal(retainTextureUploadForRequest(texture, () => true, owned), texture);
  assert.equal(owned.has(texture), true);
  for (const resource of owned) resource.destroy();
  assert.equal(destroyCount, 1);
});
