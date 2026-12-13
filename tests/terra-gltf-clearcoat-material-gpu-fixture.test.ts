import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfClearcoatMaterialDescriptors } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { prepareGltfClearcoatGpuMaterialInputs } from '../src/terra/gltf/materials/gltf-clearcoat-gpu-input.ts';
import { resolveGltfTextureImages, type GltfImageDocument } from '../src/terra/gltf/gltf-images.ts';
import { createGltfClearcoatMaterialGpuFixtureGlb } from './terra-gltf-clearcoat-material-gpu.browser.ts';

test('self-authored embedded-image GLB feeds parser, image refs, and channel-aware adapter inputs', async () => {
  const parsed = parseGLB(createGltfClearcoatMaterialGpuFixtureGlb());
  assert.ok(parsed.bin);
  const json = parsed.json as Record<string, unknown>;
  assert.equal((json.images as unknown[]).length, 3);
  assert.equal((json.textures as unknown[]).length, 3);
  const descriptors = resolveGltfClearcoatMaterialDescriptors(json);
  const descriptor = descriptors.materials[0]!;
  const prepared = prepareGltfClearcoatGpuMaterialInputs(descriptor, 3);

  assert.deepEqual(prepared.uniforms, {
    clearcoatFactor: Math.fround(0.68),
    clearcoatRoughnessFactor: Math.fround(0.4),
    clearcoatNormalScale: Math.fround(0.75),
  });
  assert.deepEqual(prepared.textures, {
    clearcoat: { textureIndex: 0, texCoord: 0, colorSpace: 'linear', channel: 'r' },
    roughness: { textureIndex: 1, texCoord: 0, colorSpace: 'linear', channel: 'g' },
    normal: { textureIndex: 2, texCoord: 0, colorSpace: 'linear', channel: 'rgb', scale: Math.fround(0.75) },
  });
  const imageResolution = await resolveGltfTextureImages(json as unknown as GltfImageDocument, [parsed.bin!], {
    createImageBitmap: async () => ({
      width: 1,
      height: 1,
      close() {},
    }) as unknown as ImageBitmap,
  });
  try {
    assert.deepEqual(imageResolution.textures.map((texture) => [texture.textureIndex, texture.imageIndex]), [
      [0, 0], [1, 1], [2, 2],
    ]);
  } finally {
    imageResolution.dispose();
  }
});
