import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { prepareGltfTextureTransformBinding } from '../src/terra/gltf/materials/gltf-texture-transform-binding.ts';
import { buildViewerTextureTransformFixtureGlb } from './support/terra/fixtures/viewer-texture-transform-fixture.ts';
import { packViewerBaseColorUvTransform } from '../src/terra/viewer/materials/viewer-base-color-uv.ts';

test('generated viewer sample is a self-contained GLB with an opt-in base-color transform on TEXCOORD_0', () => {
  const bytes = buildViewerTextureTransformFixtureGlb();
  const parsed = parseGLB(bytes);
  const document = parsed.json as Record<string, unknown>;
  assert.ok(parsed.bin);
  assert.deepEqual(document.extensionsUsed, ['KHR_texture_transform']);
  assert.throws(() => parseStaticGLB(bytes, { textureHandling: 'external' }), /KHR_texture_transform/);

  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  assert.equal(imported.primitives.length, 1);
  const primitive = imported.primitives[0]!;
  const info = imported.materials[0]!.textureInfos?.baseColor;
  assert.ok(info);
  const binding = prepareGltfTextureTransformBinding(document, info, primitive);
  assert.ok(binding);
  assert.equal(binding.texCoord, 0);
  assert.equal(binding.vertexCount, 4);
  assert.deepEqual(binding.transform.offset, [0.25, 0.25]);
  assert.deepEqual(binding.transform.scale, [0.5, 0.5]);
  assert.equal(binding.transform.rotation, Math.fround(Math.PI / 2));
  const rows = packViewerBaseColorUvTransform(binding.transform);
  assert.equal(rows.length, 8);
  assert.ok(bytes.byteLength < 4096);
});
