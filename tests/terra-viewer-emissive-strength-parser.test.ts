import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH, resolveGltfEmissiveStrengthDescriptors } from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { buildViewerEmissiveStrengthFixtureGlb } from './support/terra/fixtures/viewer-emissive-strength-fixture.ts';

function fakeBitmap(): ImageBitmap {
  return { width: 4, height: 4, close() {} } as unknown as ImageBitmap;
}

test('emissive-strength parser path remains fail-closed by default and accepts explicit shader opt-in', async () => {
  const bytes = buildViewerEmissiveStrengthFixtureGlb();
  const parsed = parseGLB(bytes);
  assert.equal(resolveGltfEmissiveStrengthDescriptors(parsed.json).materials[0]!.emissiveStrength, 4);
  assert.throws(
    () => parseStaticGLB(bytes, { textureHandling: 'external' }),
    /unsupported material extension/,
  );
  const staticData = parseStaticGLB(bytes, {
    textureHandling: 'external',
    emissiveStrengthHandling: 'external',
  });
  assert.ok(Math.abs(staticData.materials[0]!.emissiveFactor[0]! - 0.8) < 1e-6);

  let closed = 0;
  await assert.rejects(
    parseTexturedSceneGLB(bytes, {
      createImageBitmap: async () => fakeBitmap(),
    }),
    /unsupported material extension/,
  );
  const scene = await parseTexturedSceneGLB(bytes, {
    emissiveStrengthHandling: 'external',
    createImageBitmap: async () => {
      const bitmap = fakeBitmap();
      return {
        ...bitmap,
        close() { closed += 1; },
      } as unknown as ImageBitmap;
    },
  });
  assert.equal(scene.materialDescriptors.materials[0]!.textures.emissive?.colorSpace, 'srgb');
  assert.equal(scene.materialDescriptors.materials[0]!.sourceIndex, 0);
  scene.dispose();
  assert.equal(closed, 1);
  assert.ok((parsed.json.extensionsUsed as string[]).includes(KHR_MATERIALS_EMISSIVE_STRENGTH));
});
