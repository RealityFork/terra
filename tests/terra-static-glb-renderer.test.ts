import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfTextureImages, type GltfImageDocument } from '../src/terra/gltf/gltf-images.ts';
import { StaticMeshError } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  estimateTerraStaticGlbRendererSceneBytes,
  validateTerraStaticGlbRendererScene,
  validateTerraStaticGlbRendererFormat,
  terraStaticRendererLinearToSrgbCpu,
} from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';
import { determinant3x3 } from '../src/terra/geometry/normal-transform.ts';
import { prepareTerraStaticRendererEmissiveMaterial, TERRA_STATIC_RENDERER_MAX_EMISSIVE_STRENGTH } from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';
import { createTerraPatchGiPbrRasterShader } from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import { assertTerraStaticRendererEmissiveGiShader } from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';
import { buildTerraStaticRendererEmissiveFixture } from './terra-static-glb-renderer-emissive-strength-fixture.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { rendererShader } from '../src/terra/renderer/static/static-renderer-extension-pipelines.ts';
import { terraViewerShadowShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { packMaterial } from '../src/terra/renderer/static/static-renderer-material-rows.ts';

test('double-sided shading reverses the final mapped normal on back faces', () => {
  const shader = rendererShader();
  const mapped = shader.indexOf('  normal = safeNormalize(\n    tangent * tangentNormal.x');
  const flip = shader.indexOf('  if (material.factors.z > 0.5 && !frontFacing)');
  const direct = shader.indexOf('  let direct = terraPbrDirectLighting(');
  assert.ok(mapped >= 0 && mapped < flip && flip < direct);
  assert.equal(shader.indexOf('  if (material.factors.z > 0.5 && !frontFacing)', flip + 1), -1);
});

test('directional visibility affects direct light before emission and output encoding', () => {
  const shader = rendererShader(terraViewerShadowShader);
  const shadowed = shader.indexOf('linearRadiance = directionalDirect * terraDirectionalShadow(');
  const emission = shader.indexOf('linearRadiance + emissiveLinear');
  const encoded = shader.indexOf('terraStaticLinearToSrgb(linearColor)');
  assert.ok(shadowed >= 0 && shadowed < emission && emission < encoded);
  assert.ok(shader.includes('@group(3) @binding(0)'));
  assert.ok(shader.includes('@group(3) @binding(1)'));
});

test('static renderer accepts only paired SDR canvas formats and exposes the shader transfer oracle', () => {
  assert.doesNotThrow(() => validateTerraStaticGlbRendererFormat('rgba8unorm'));
  assert.doesNotThrow(() => validateTerraStaticGlbRendererFormat('bgra8unorm'));
  for (const format of ['rgba16float', 'rgba8unorm-srgb', 'rgba32float']) {
    assert.throws(() => validateTerraStaticGlbRendererFormat(format), /clamped SDR sRGB/);
  }

  assert.equal(terraStaticRendererLinearToSrgbCpu(0), 0);
  const knee = 0.0031308;
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(knee) - 12.92 * knee) < 1e-12);
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(0.18) - 0.46135612950044164) < 1e-12);
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(1) - 1) < 1e-12);
  assert.equal(terraStaticRendererLinearToSrgbCpu(-1), 0);
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(2) - 1) < 1e-12);
  assert.throws(() => terraStaticRendererLinearToSrgbCpu(Number.NaN), /finite/);
});

test('static renderer accepts a factor-only OPAQUE GLB with two instances of one mesh', () => {
  const parsed = parseStaticSceneGLB(buildStaticRendererGlb());
  validateTerraStaticGlbRendererScene(parsed);
  assert.equal(parsed.scene.meshInstances.length, 2);
  assert.equal(parsed.scene.meshInstances[0]!.meshIndex, parsed.scene.meshInstances[1]!.meshIndex);
  assert.notDeepEqual(
    Array.from(parsed.scene.meshInstances[0]!.node.worldMatrix),
    Array.from(parsed.scene.meshInstances[1]!.node.worldMatrix),
  );
  assert.ok(determinant3x3(parsed.scene.meshInstances[1]!.node.worldMatrix) < 0, 'fixture covers mirrored winding');
});

test('scene budgets charge geometry once, model rows per draw and unselected meshes for import', () => {
  const parsed = parseStaticSceneGLB(buildStaticRendererGlb());
  const triangle = parsed.primitives[0]!;
  const flat = { ...triangle, primitiveIndex: 1, normals: null, indices: new Uint32Array([0, 1, 2, 2, 1, 0]) };
  const unused = { ...triangle, meshIndex: triangle.meshIndex + 1 };
  const scene = { ...parsed, primitives: [triangle, flat, unused] };
  const selected = new Set([triangle.meshIndex]);
  const estimate = () => estimateTerraStaticGlbRendererSceneBytes(scene, 0, 0, 1, true, true, true, selected);
  // Two instances of two primitives, plus one unreferenced triangle. Flat shading expands each index.
  assert.deepEqual(estimate(), {
    drawCount: 4, maxBufferBytes: 6 * 64,
    gpuBytes: 12 * (64 + 8 + 4) + 4 * 144 + (160 + 64 + 48),
  });
  assert.throws(() => estimateTerraStaticGlbRendererSceneBytes(scene, 2), /iorClearcoatMaterialCount/);
  unused.indices = new Uint32Array([0, 1, 99]);
  assert.throws(estimate, /out-of-range index/);
});

test('each material variant contributes to the total while the largest row bounds one buffer', () => {
  const parsed = parseStaticSceneGLB(buildStaticRendererGlb());
  const scene = { ...parsed, materials: Array(3).fill(parsed.materials[0]!) };
  const baseline = estimateTerraStaticGlbRendererSceneBytes(scene);
  const extended = estimateTerraStaticGlbRendererSceneBytes(scene, 1, 1, 1);
  assert.equal(extended.gpuBytes, baseline.gpuBytes + 32 + 16 + 48);
  assert.equal(extended.maxBufferBytes, 160 + 48);
  assert.equal(extended.drawCount, baseline.drawCount);
});

test('static renderer accepts baseColor and linear PBR TEXCOORD_0 slots, while rejecting unsupported texture slots', async () => {
  const texturedGlb = buildStaticRendererGlb({ texture: true });
  assert.throws(() => parseStaticSceneGLB(texturedGlb), /textureHandling to external/);
  const parsed = parseStaticSceneGLB(texturedGlb, undefined, { textureHandling: 'external' });
  assert.doesNotThrow(() => validateTerraStaticGlbRendererScene(parsed));

  const container = parseGLB(texturedGlb);
  let decoded = 0;
  const resolved = await resolveGltfTextureImages(container.json as unknown as GltfImageDocument, container.bin ? [container.bin] : [], {
    createImageBitmap: async (blob) => {
      assert.equal(blob.type, 'image/png');
      const bytes = new Uint8Array(await blob.arrayBuffer());
      assert.deepEqual(Array.from(bytes.slice(0, 8)), [137, 80, 78, 71, 13, 10, 26, 10]);
      decoded += 1;
      return { width: 2, height: 2, close() {} } as unknown as ImageBitmap;
    },
  });
  assert.equal(decoded, 1, 'embedded image is decoded through the production image resolver');
  resolved.dispose();

  const wrongUv = parseStaticSceneGLB(buildStaticRendererGlb({ texture: true, texCoord: 1 }), undefined, { textureHandling: 'external' });
  assert.throws(() => validateTerraStaticGlbRendererScene(wrongUv), /TEXCOORD_0/);
  const normalSlot = parseStaticSceneGLB(buildStaticRendererGlb({ texture: true, textureSlot: 'normal' }), undefined, { textureHandling: 'external' });
  assert.doesNotThrow(() => validateTerraStaticGlbRendererScene(normalSlot));
  const emissiveSlot = parseStaticSceneGLB(buildStaticRendererGlb({ texture: true, textureSlot: 'emissive' }), undefined, { textureHandling: 'external' });
  assert.doesNotThrow(() => validateTerraStaticGlbRendererScene(emissiveSlot));
  const wrongEmissiveUv = parseStaticSceneGLB(buildStaticRendererGlb({ texture: true, textureSlot: 'emissive', texCoord: 1 }), undefined, { textureHandling: 'external' });
  assert.throws(() => validateTerraStaticGlbRendererScene(wrongEmissiveUv), /TEXCOORD_0/);
  const maskedTexture = parseStaticSceneGLB(buildStaticRendererGlb({ texture: true, alphaMode: 'MASK' }), undefined, { textureHandling: 'external' });
  assert.doesNotThrow(() => validateTerraStaticGlbRendererScene(maskedTexture));
});

test('static renderer opts into required emissiveStrength, defaults to one, and enforces its HDR cap', () => {
  const requiredGlb = buildTerraStaticRendererEmissiveFixture({ strength: 8, required: true });
  assert.throws(() => parseStaticSceneGLB(requiredGlb), /emissive_strength/);
  const parsed = parseStaticSceneGLB(requiredGlb, undefined, { emissiveStrengthHandling: 'external' });
  assert.equal(parsed.materials[0]!.emissiveStrength, 8);
  assert.doesNotThrow(() => validateTerraStaticGlbRendererScene(parsed));
  const prepared = prepareTerraStaticRendererEmissiveMaterial(parsed.materials[0]!);
  assert.deepEqual([...prepared.uniform], [Math.fround(0.03), Math.fround(0.08), Math.fround(0.12), 8]);
  assert.deepEqual([...prepared.evaluate()], [Math.fround(0.24), Math.fround(0.64), Math.fround(0.96)]);
  const giScene = prepareViewerPatchGiScene(parsed);
  assert.ok(giScene.emissivePatchCount > 0);
  for (const patch of giScene.patches) {
    assert.deepEqual(patch.radiance, [Math.fround(0.24), Math.fround(0.64), Math.fround(0.96)]);
  }
  const defaultParsed = parseStaticSceneGLB(buildTerraStaticRendererEmissiveFixture(), undefined, { emissiveStrengthHandling: 'external' });
  assert.equal(prepareTerraStaticRendererEmissiveMaterial(defaultParsed.materials[0]!).strength, 1);
  const overCap = parseStaticSceneGLB(buildTerraStaticRendererEmissiveFixture({ strength: TERRA_STATIC_RENDERER_MAX_EMISSIVE_STRENGTH + 1 }), undefined, { emissiveStrengthHandling: 'external' });
  assert.throws(() => validateTerraStaticGlbRendererScene(overCap), /HDR cap/);
  assertTerraStaticRendererEmissiveGiShader(createTerraPatchGiPbrRasterShader());
});

test('static renderer accepts MASK and BLEND and rejects animated GLBs before GPU setup', () => {
  const masked = parseStaticSceneGLB(buildStaticRendererGlb({ alphaMode: 'MASK', doubleSided: true }));
  assert.doesNotThrow(() => validateTerraStaticGlbRendererScene(masked));
  const row = packMaterial(masked.materials[0]!);
  assert.equal(row[10], 1, 'the shader must reverse mapped normals on back faces');
  assert.equal(row[12], 1, 'the same material retains alpha-cutout behavior');
  const blended = parseStaticSceneGLB(buildStaticRendererGlb({ alphaMode: 'BLEND' }));
  assert.doesNotThrow(() => validateTerraStaticGlbRendererScene(blended));
  assert.throws(
    () => parseStaticSceneGLB(buildStaticRendererGlb({ animation: true })),
    (error: unknown) => error instanceof StaticMeshError && /animations are unsupported/.test(error.message),
  );
});

test('static renderer rejects non-finite or structurally invalid imported data before allocation', () => {
  const parsed = parseStaticSceneGLB(buildStaticRendererGlb());
  const mutated = {
    ...parsed,
    primitives: parsed.primitives.map((primitive) => ({ ...primitive, indices: new Uint32Array([0, 1, 99]) })),
  };
  assert.throws(() => validateTerraStaticGlbRendererScene(mutated), /out-of-range index/);
  const invalidSided = { ...parsed, materials: parsed.materials.map(material => ({ ...material, doubleSided: 1 as unknown as boolean })) };
  assert.throws(() => validateTerraStaticGlbRendererScene(invalidSided), /doubleSided must be boolean/);
  for (const cutoff of [-Number.MIN_VALUE, Number.NaN, Infinity]) {
    const invalidCutoff = { ...parsed, materials: parsed.materials.map(material => ({ ...material, alphaCutoff: cutoff })) };
    assert.throws(() => validateTerraStaticGlbRendererScene(invalidCutoff), /alphaCutoff/);
  }
});
