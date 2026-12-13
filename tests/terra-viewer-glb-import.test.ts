import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildMorphAnimationDemoGLB } from './support/terra/fixtures/gltf-morph-demo.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';

const options = { gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: false,
  pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: 1 << 20 };
const buffer = (bytes: Uint8Array) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;

test('viewer importer retains selected static and animated scene data from real GLBs', async () => {
  const staticScene = await importViewerGlb(buffer(await readFile(new URL('./fixtures/public/terra-test-instances.glb', import.meta.url))), options);
  assert.ok(staticScene.parsed.scene.meshInstances.length > 1);
  assert.equal(staticScene.sceneHasSkins, false);
  assert.equal(staticScene.sceneHasMorphTargets, false);
  const animated = await importViewerGlb(buffer(await readFile(new URL('./fixtures/public/terra-test-animation.glb', import.meta.url))), options);
  assert.ok(animated.hasAnimations);
  assert.ok(animated.parsed.animations.length > 0);
  assert.ok(animated.parsed.primitives.length > 0);
});

test('viewer imports textured materials through the shared descriptor conversion', async () => {
  const previous = globalThis.createImageBitmap;
  (globalThis as any).createImageBitmap = async () => ({ width: 2, height: 2, close() {} });
  try {
    const bytes = buffer(await readFile(new URL('./fixtures/public/terra-test-texture.glb', import.meta.url)));
    const scene = await importViewerGlb(bytes, options);
    assert.ok(scene.textureScene);
    assert.ok(scene.parsed.materials.length > 0);
    assert.ok(scene.textureDescriptors.some(material => material.textures.baseColor));
    assert.equal(scene.parsed.materials[0]?.alphaMode, scene.textureDescriptors[0]?.parameters.alphaMode);
    scene.textureScene.dispose();
  } finally {
    (globalThis as any).createImageBitmap = previous;
  }
});

test('public morph+skin CSM sample passes the actual viewer importer and releases decoded images', async () => {
  const previous = globalThis.createImageBitmap;
  let closed = 0;
  (globalThis as any).createImageBitmap = async () => ({ width: 1, height: 1, close() { closed += 1; } });
  try {
    const bytes = buffer(await readFile(new URL('./fixtures/public/terra-test-morph-skin-csm.glb', import.meta.url)));
    const scene = await importViewerGlb(bytes, { ...options, gpuMorphEnabled: true, gpuSkinningEnabled: true });
    assert.equal(scene.sceneHasMorphSkin, true);
    assert.equal(scene.skinnedPntPreparedByStatic.size, 1);
    assert.ok(scene.skinnedTextureImages);
    scene.skinnedTextureImages!.dispose();
    assert.equal(closed, 1);
  } finally {
    (globalThis as any).createImageBitmap = previous;
  }
});

test('viewer importer closes decoded textures if later PNT preparation fails', async () => {
  const previous = globalThis.createImageBitmap;
  let closed = 0;
  (globalThis as any).createImageBitmap = async () => ({ width: 1, height: 1, close() { closed += 1; } });
  try {
    const bytes = buffer(await readFile(new URL('./fixtures/public/terra-test-morph-skin-csm.glb', import.meta.url)));
    const glb = parseGLB(bytes);
    const document = glb.json as any;
    document.materials[0].alphaMode = 'BLEND';
    const json = new TextEncoder().encode(JSON.stringify(document));
    const jsonLength = (json.length + 3) & ~3;
    const binLength = (glb.bin!.length + 3) & ~3;
    const modified = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
    const header = new DataView(modified.buffer);
    header.setUint32(0, 0x46546c67, true); header.setUint32(4, 2, true);
    header.setUint32(8, modified.length, true); header.setUint32(12, jsonLength, true);
    header.setUint32(16, 0x4e4f534a, true);
    modified.fill(0x20, 20, 20 + jsonLength); modified.set(json, 20);
    header.setUint32(20 + jsonLength, binLength, true);
    header.setUint32(24 + jsonLength, 0x004e4942, true);
    modified.set(glb.bin!, 28 + jsonLength);
    await assert.rejects(importViewerGlb(buffer(modified), { ...options, gpuMorphEnabled: true, gpuSkinningEnabled: true }), /OPAQUE/);
    assert.equal(closed, 1, 'decoded bitmap must be released before import rejects');
  } finally {
    (globalThis as any).createImageBitmap = previous;
  }
});

test('morph selection does not bypass validation of original skin indices', async () => {
  const invalid = buildMorphSkinPntAnimatedGlb();
  const text = new TextDecoder().decode(invalid);
  const index = text.indexOf('"skin":0');
  assert.ok(index >= 0, 'fixture must contain a skinned node');
  invalid[index + '"skin":'.length] = '9'.charCodeAt(0);
  await assert.rejects(
    importViewerGlb(buffer(invalid), { ...options, gpuMorphEnabled: true, gpuSkinningEnabled: true }),
    /skin|index/i,
  );
});

test('viewer importer keeps skin and morph opt-in gates and returns prepared source mappings', async () => {
  const morph = buffer(buildMorphAnimationDemoGLB());
  await assert.rejects(importViewerGlb(morph, options), /Enable experimental GPU morphing/);
  const morphScene = await importViewerGlb(morph, { ...options, gpuMorphEnabled: true });
  assert.equal(morphScene.sceneHasMorphTargets, true);
  assert.equal(morphScene.sceneHasSkins, false);
  assert.ok(morphScene.parsed.primitives.length > 0);

  const skin = buffer(createViewerSkinningGlbFixture());
  await assert.rejects(importViewerGlb(skin, options), /Enable experimental GPU skinning/);
  const skinScene = await importViewerGlb(skin, { ...options, gpuSkinningEnabled: true });
  assert.equal(skinScene.sceneHasSkins, true);
  assert.ok(skinScene.skinBudget);
  assert.equal(skinScene.skinnedPrimitiveByStatic.size, skinScene.parsed.primitives.length);
  await assert.rejects(importViewerGlb(skin, { ...options, gpuSkinningEnabled: true, maxStorageBufferBindingSize: 1 }), /maxStorageBufferBindingSize/);

  const combined = buffer(buildMorphSkinPntAnimatedGlb());
  await assert.rejects(importViewerGlb(combined, { ...options, gpuMorphEnabled: true }), /Enable both experimental GPU morphing and GPU skinning/);
  const combinedScene = await importViewerGlb(combined, { ...options, gpuMorphEnabled: true, gpuSkinningEnabled: true });
  assert.equal(combinedScene.sceneHasMorphSkin, true);
  assert.equal(combinedScene.sceneHasMorphTargets, true);
  assert.equal(combinedScene.sceneHasSkins, true);
});
