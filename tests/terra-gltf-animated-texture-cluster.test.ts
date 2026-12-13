import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseAnimatedTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import type { StaticMaterial } from '../src/terra/gltf/gltf-static-mesh.ts';

test('animated-texture cluster fixture preserves animation/texture and prepares explicit normals for culling', async () => {
  const bytes = new Uint8Array(await readFile(
    new URL('./fixtures/public/terra-test-animated-texture-cluster.glb', import.meta.url),
  ));
  let closed = 0;
  const bitmap = {
    width: 2,
    height: 2,
    close() { closed += 1; },
  } as unknown as ImageBitmap;
  const imported = await parseAnimatedTexturedSceneGLB(bytes, {
    createImageBitmap: async (blob) => {
      assert.equal(blob.type, 'image/png');
      return bitmap;
    },
  });

  try {
    assert.equal(imported.animations.length, 1);
    assert.equal(imported.primitives.length, 1);
    const primitive = imported.primitives[0]!;
    assert.ok(primitive.normals instanceof Float32Array);
    assert.equal(primitive.attributes.NORMAL?.componentType, 5126);
    assert.equal(primitive.attributes.NORMAL?.componentsPerElement, 3);
    assert.equal(primitive.attributes.NORMAL?.count, primitive.positions.length / 3);
    assert.equal(imported.materialDescriptors.materials[0]?.textures.baseColor?.index, 0);

    const descriptor = imported.materialDescriptors.materials[0]!;
    const pbr = descriptor.parameters.pbrMetallicRoughness;
    const material: StaticMaterial = {
      baseColorFactor: new Float32Array(pbr.baseColorFactor),
      metallicFactor: pbr.metallicFactor,
      roughnessFactor: pbr.roughnessFactor,
      emissiveFactor: new Float32Array(descriptor.parameters.emissiveFactor),
      alphaMode: descriptor.parameters.alphaMode,
      alphaCutoff: descriptor.parameters.alphaCutoff,
      doubleSided: descriptor.parameters.doubleSided,
    };
    const prepared = prepareGltfClusterScene({
      scene: imported.scene,
      primitives: imported.primitives,
      materials: [material],
    });
    assert.equal(prepared.clusters.length, 1, 'the fixture can use the cluster path');
    assert.equal(prepared.clusters[0]!.indexCount, 3);

    const initialCenter = [...prepared.clusters[0]!.center];
    imported.animations[0]!.update(imported.animations[0]!.duration * 0.25);
    prepared.updateWorldBounds();
    assert.notDeepEqual(Array.from(prepared.clusters[0]!.center), initialCenter,
      'the prepared world sphere follows the animated node');
  } finally {
    imported.dispose();
  }
  assert.equal(closed, 1, 'the test releases its decoded embedded image exactly once');
});
