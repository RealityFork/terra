import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  createTerraStaticGlbRenderer,
  estimateTerraStaticGlbRendererSceneBytes,
  prepareTerraStaticGlbRendererIorClearcoatMaterialRows,
} from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';
import { buildStaticRendererIorClearcoatGlb } from './terra-static-glb-renderer-ior-clearcoat-fixture.ts';

function parseIorClearcoat(glb: Uint8Array) {
  return parseStaticSceneGLB(glb, undefined, {
    textureHandling: 'external',
    emissiveStrengthHandling: 'external',
    iorClearcoatHandling: 'external',
  });
}

test('actual GLB routes selected IOR+clearcoat material into a 192-byte row under explicit opt-in', () => {
  const glb = buildStaticRendererIorClearcoatGlb({
    ior: 1.33,
    clearcoatFactor: 0.65,
    clearcoatRoughnessFactor: 0.3,
  });
  assert.throws(() => parseStaticSceneGLB(glb), /Unsupported required glTF extension/);
  const parsed = parseIorClearcoat(glb);
  const rows = prepareTerraStaticGlbRendererIorClearcoatMaterialRows(parsed, parseGLB(glb).json, true);
  assert.throws(
    () => prepareTerraStaticGlbRendererIorClearcoatMaterialRows(parsed, parseGLB(glb).json, false),
    /explicit factor-only-direct/,
  );
  assert.equal(rows.size, 1);
  assert.equal(rows.get(0)!.byteLength, 192);
  assert.equal(rows.get(0)![40], Math.fround(((1.33 - 1) / (1.33 + 1)) ** 2));
  assert.equal(rows.get(0)![44], Math.fround(0.65));
  assert.equal(rows.get(0)![45], Math.fround(0.3));
  const estimate = estimateTerraStaticGlbRendererSceneBytes(parsed, rows.size);
  const baselineEstimate = estimateTerraStaticGlbRendererSceneBytes(parsed);
  assert.equal(estimate.gpuBytes, baselineEstimate.gpuBytes + 32);
  assert.ok(estimate.maxBufferBytes >= 192);
});

test('ordinary PBR texture materials remain on the 160-byte route when capability is enabled', () => {
  const glb = buildStaticRendererGlb({ texture: true });
  const parsed = parseStaticSceneGLB(glb, undefined, {
    textureHandling: 'external',
    emissiveStrengthHandling: 'external',
    iorClearcoatHandling: 'external',
  });
  const rows = prepareTerraStaticGlbRendererIorClearcoatMaterialRows(parsed, parseGLB(glb).json, true);
  assert.equal(rows.size, 0);
  assert.equal(estimateTerraStaticGlbRendererSceneBytes(parsed, rows.size).gpuBytes, estimateTerraStaticGlbRendererSceneBytes(parsed).gpuBytes);
});

test('factor-only material gate rejects texture, alpha, double-sided and IOR=0 before GPU allocation', () => {
  const cases = [
    { options: { texture: true }, message: /textures are unsupported/ },
    { options: { alphaMode: 'MASK' as const }, message: /OPAQUE/ },
    { options: { doubleSided: true }, message: /single-sided/ },
    { options: { ior: 0 }, message: /IOR=0 specular-glossiness/ },
  ];
  for (const { options, message } of cases) {
    const glb = buildStaticRendererIorClearcoatGlb(options);
    const parsed = parseIorClearcoat(glb);
    assert.throws(
      () => prepareTerraStaticGlbRendererIorClearcoatMaterialRows(parsed, parseGLB(glb).json, true),
      message,
    );
  }
});

test('emissive strength stays in the existing material prefix beside the 192-byte IOR/clearcoat tail', () => {
  const glb = buildStaticRendererIorClearcoatGlb({ ior: 1.6, emissiveStrength: 12 });
  const document = parseGLB(glb).json;
  resolveGltfMaterialDescriptors(document, Array.isArray(document.textures) ? document.textures.length : 0, {
    emissiveStrengthHandling: 'external',
    iorClearcoatHandling: 'external',
  });
  const parsed = parseIorClearcoat(glb);
  const rows = prepareTerraStaticGlbRendererIorClearcoatMaterialRows(parsed, parseGLB(glb).json, true);
  assert.equal(rows.get(0)!.byteLength, 192);
  assert.equal(rows.get(0)![7], 12);
  assert.equal(rows.get(0)![40], Math.fround(((1.6 - 1) / (1.6 + 1)) ** 2));
});

test('public renderer rejects incompatible GI capability before requesting WebGPU', async () => {
  const canvas = { getContext() { return null; } } as unknown as HTMLCanvasElement;
  await assert.rejects(
    createTerraStaticGlbRenderer(canvas, { iorClearcoat: 'factor-only-direct', patchGi: { radius: 1 } }),
    /cannot be combined with patch GI/,
  );
});

test('default parser remains fail-closed for IOR/clearcoat and unknown required extensions', () => {
  const glb = buildStaticRendererIorClearcoatGlb();
  assert.throws(() => parseStaticSceneGLB(glb), /Unsupported required glTF extension/);
  assert.throws(
    () => parseIorClearcoat(buildStaticRendererIorClearcoatGlb({ extraExtension: 'KHR_materials_specular' })),
    /Unsupported required glTF extension|unsupported/i,
  );
});
