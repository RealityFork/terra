import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { readAccessor } from '../src/terra/gltf/gltf-accessor.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import { prepareGltfUnlitGpuMaterialInputs } from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';
import { createGltfUnlitMaterialGpuFixtureGlb } from './terra-gltf-unlit-material-gpu.browser.ts';

test('unlit browser fixture is a parseable GLB with actual texture, vertex color, and alpha-mode materials', () => {
  const parsed = parseGLB(createGltfUnlitMaterialGpuFixtureGlb());
  assert.ok(parsed.bin);
  const document = parsed.json as Record<string, unknown>;
  assert.equal((document.images as unknown[]).length, 1);
  assert.equal((document.textures as unknown[]).length, 1);
  const colors = readAccessor(document, [parsed.bin!], 2);
  assert.equal(colors.count, 3);
  assert.equal(colors.componentsPerElement, 4);
  assert.equal(colors.normalized, true);
  assert.deepEqual(Array.from(colors.values.slice(0, 4)), [128 / 255, 192 / 255, 64 / 255, 128 / 255]);

  const parsedMaterials = resolveGltfUnlitMaterialDescriptors(document);
  assert.equal(parsedMaterials.materials.length, 4);
  const materials = parsedMaterials.materials.map((descriptor) => {
    assert.ok(descriptor);
    return prepareGltfUnlitGpuMaterialInputs(descriptor, 1);
  });
  assert.deepEqual(materials.map((material) => material.alphaMode), ['MASK', 'MASK', 'OPAQUE', 'BLEND']);
  assert.deepEqual(materials.map((material) => material.doubleSided), [true, true, false, true]);
  assert.ok(materials.every((material) => material.baseColorTexture?.colorSpace === 'srgb'));
});

test('embedded baseColor PNG is accepted by the production image resolver', async () => {
  const parsed = parseGLB(createGltfUnlitMaterialGpuFixtureGlb());
  assert.ok(parsed.bin);
  let closed = false;
  const images = await resolveGltfTextureImages(
    parsed.json as unknown as Parameters<typeof resolveGltfTextureImages>[0],
    [parsed.bin!],
    {
      createImageBitmap: async () => ({
        width: 1,
        height: 1,
        close() { closed = true; },
      }) as unknown as ImageBitmap,
    },
  );
  try {
    assert.equal(images.textures.length, 1);
    assert.equal(images.textures[0]?.imageIndex, 0);
    assert.equal(images.textures[0]?.image.width, 1);
  } finally {
    images.dispose();
  }
  assert.equal(closed, true);
});
