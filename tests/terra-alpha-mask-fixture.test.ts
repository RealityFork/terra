import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';

test('alpha-mask fixture encodes below, above, and factor-adjusted cutoffs with mip filtering', async () => {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-alpha-mask.glb', import.meta.url)));
  const document = parseGLB(bytes).json;
  const materials = document.materials as Array<{
    alphaMode: string;
    alphaCutoff?: number;
    pbrMetallicRoughness: { baseColorFactor: number[]; baseColorTexture: { index: number } };
  }>;
  assert.equal(materials.length, 3);
  assert.ok(materials.every((material) => material.alphaMode === 'MASK'));
  assert.equal(materials[0]!.alphaCutoff, undefined, 'first two materials exercise the glTF default');
  assert.equal(materials[1]!.alphaCutoff, undefined);
  assert.equal(materials[2]!.alphaCutoff, 0.5);
  assert.equal(materials[0]!.pbrMetallicRoughness.baseColorFactor[3], 1);
  assert.equal(materials[2]!.pbrMetallicRoughness.baseColorFactor[3], 0.5);
  assert.equal(materials[0]!.pbrMetallicRoughness.baseColorTexture.index, 0);
  assert.equal(materials[1]!.pbrMetallicRoughness.baseColorTexture.index, 1);
  assert.equal((document.samplers as Array<{ minFilter: number }>)[0]!.minFilter, 9987);

  let closes = 0;
  const resolved = await parseTexturedSceneGLB(bytes, {
    async createImageBitmap(blob) {
      assert.equal(blob.type, 'image/png');
      return { width: 2, height: 2, close() { closes += 1; } } as unknown as ImageBitmap;
    },
  });
  assert.equal(resolved.materialDescriptors.materials[0]!.parameters.alphaCutoff, 0.5);
  assert.equal(resolved.materialDescriptors.materials[1]!.parameters.alphaCutoff, 0.5);
  assert.equal(resolved.materialDescriptors.materials[2]!.parameters.alphaCutoff, 0.5);
  assert.deepEqual(resolved.materialDescriptors.materials.map((material) =>
    material.parameters.pbrMetallicRoughness.baseColorFactor[3]), [1, 1, 0.5]);
  assert.equal(resolved.textureImages.textures[0]!.sampler.effective.minFilter, 9987);
  resolved.dispose();
  assert.equal(closes, 2, 'two image entries each own one decoded bitmap');
});
