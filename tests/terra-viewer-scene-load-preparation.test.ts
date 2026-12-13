import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { prepareViewerSceneLoad } from '../src/terra/viewer/viewer-scene-load-preparation.ts';
import { buildViewerNormalOcclusionTextureUvFixtureGlb } from './support/terra/fixtures/viewer-normal-occlusion-texture-uv-fixture.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';

const importerOptions = { gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: true,
  pbrUv1Enabled: true, normalOcclusionUvEnabled: true, maxStorageBufferBindingSize: 1 << 20 };
const buffer = (bytes: Uint8Array) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
function options(imported: Awaited<ReturnType<typeof importViewerGlb>>) {
  return { parsed: imported.parsed, gltfDocument: imported.gltfDocument, hasAnimations: imported.hasAnimations,
    sceneHasSkins: imported.sceneHasSkins, sceneHasMorphTargets: imported.sceneHasMorphTargets,
    unlitDescriptors: imported.unlitDescriptors, textureTransformEnabled: false,
    pbrUv1Enabled: false, normalOcclusionUvEnabled: false,
    normalOcclusionPipelineReady: true, normalOcclusionPipelineUnavailableReason: '',
    pbrUv1PipelineReady: true, pbrUv1PipelineUnavailableReason: '' };
}

test('scene preparation retains selected instances, unique primitives and world bounds', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test-instances.glb', import.meta.url));
  const imported = await importViewerGlb(buffer(bytes), importerOptions);
  const result = prepareViewerSceneLoad(options(imported));
  assert.equal(result.prepared.transforms.length, imported.parsed.scene.meshInstances.length);
  assert.ok(result.prepared.transforms.length > 1);
  assert.ok(result.usedPrimitives.size > 0);
  for (const instance of result.prepared.transforms) {
    const primitives = result.primitivesByMesh.get(instance.meshIndex)!;
    assert.ok(primitives.length > 0);
    assert.ok(primitives.every(primitive => result.usedPrimitives.has(primitive)));
  }
  assert.ok(result.bounds.radius > 0);
  assert.ok([...result.bounds.min, ...result.bounds.max].every(Number.isFinite));
});

test('initial animation pose is sampled before viewer bounds and transforms', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test-animation.glb', import.meta.url));
  const imported = await importViewerGlb(buffer(bytes), importerOptions);
  const clip = imported.parsed.animations[0]!;
  const original = clip.update.bind(clip);
  let called = 0;
  const wrapped = { ...clip, update: (time: number, settings: any) => {
    called += 1; assert.equal(time, 0); assert.equal(settings.loop, true); return original(time, settings);
  } };
  const result = prepareViewerSceneLoad({ ...options(imported), parsed: { ...imported.parsed, animations: [wrapped] } });
  assert.equal(called, 1);
  assert.equal(result.firstClip, wrapped);
  assert.ok(result.prepared.transforms.length > 0);
});

test('static scene with only singular instances is rejected', async () => {
  const bytes = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const imported = await importViewerGlb(buffer(bytes), importerOptions);
  for (const instance of imported.parsed.scene.meshInstances) instance.node.setLocalMatrix(new Float32Array(16));
  assert.throws(() => prepareViewerSceneLoad(options(imported)), /singular transform/);
});

test('standalone normal/occlusion UV1 uses its own sidecar and remains opt-in', async () => {
  const previous = globalThis.createImageBitmap;
  (globalThis as any).createImageBitmap = async () => ({ width: 2, height: 2, close() {} });
  let imported: Awaited<ReturnType<typeof importViewerGlb>> | undefined;
  try {
    const bytes = buildViewerNormalOcclusionTextureUvFixtureGlb({ normalUv1: true, occlusionUv1: true });
    imported = await importViewerGlb(buffer(bytes), importerOptions);
    const base = { ...options(imported), textureTransformEnabled: true, normalOcclusionUvEnabled: true };
    const result = prepareViewerSceneLoad(base);
    assert.equal(result.sceneHasNormalOcclusionUv, true);
    assert.equal(result.sceneHasPbrUv1, false);
    assert.ok(result.normalOcclusionUv1Preparation!.streams.has(imported.parsed.primitives[0]!));
    assert.throws(() => prepareViewerSceneLoad({ ...base, normalOcclusionUvEnabled: false }),
      /normalTexture.*KHR_texture_transform/);
  } finally {
    imported?.textureScene?.dispose();
    (globalThis as any).createImageBitmap = previous;
  }
});

test('standalone PBR UV1 uses its packed geometry and remains opt-in', async () => {
  const previous = globalThis.createImageBitmap;
  (globalThis as any).createImageBitmap = async () => ({ width: 2, height: 2, close() {} });
  let imported: Awaited<ReturnType<typeof importViewerGlb>> | undefined;
  try {
    const bytes = buildViewerPbrTextureUvFixtureGlb({ metallicRoughnessTexCoord: 1 });
    imported = await importViewerGlb(buffer(bytes), importerOptions);
    const base = { ...options(imported), textureTransformEnabled: true, pbrUv1Enabled: true };
    const result = prepareViewerSceneLoad(base);
    assert.equal(result.sceneHasPbrUv1, true);
    assert.ok(result.pbrTextureUv1Preparation!.streams.has(imported.parsed.primitives[0]!));
    assert.throws(() => prepareViewerSceneLoad({ ...base, pbrUv1Enabled: false }), /TEXCOORD_1/);
  } finally {
    imported?.textureScene?.dispose();
    (globalThis as any).createImageBitmap = previous;
  }
});

test('UV1 opt-ins reject unsupported alpha and unlit materials before GPU staging', async () => {
  const previous = globalThis.createImageBitmap;
  (globalThis as any).createImageBitmap = async () => ({ width: 2, height: 2, close() {} });
  try {
    for (const entry of [
      { fixture: { normalUv1: true, alphaMode: 'MASK' as const }, reason: /OPAQUE/ },
      { fixture: { normalUv1: true, unlit: true }, reason: /KHR_materials_unlit/ },
    ]) {
      const imported = await importViewerGlb(buffer(buildViewerNormalOcclusionTextureUvFixtureGlb(entry.fixture)), importerOptions);
      try {
        assert.throws(() => prepareViewerSceneLoad({
          ...options(imported), textureTransformEnabled: true, normalOcclusionUvEnabled: true,
        }), entry.reason);
      } finally {
        imported.textureScene?.dispose();
      }
    }
  } finally {
    (globalThis as any).createImageBitmap = previous;
  }
});

test('combined UV1 preparation shares packed geometry and enforces pipeline and animation gates', async () => {
  const previous = globalThis.createImageBitmap;
  let closed = 0;
  (globalThis as any).createImageBitmap = async () => ({ width: 2, height: 2, close() { closed += 1; } });
  let imported: Awaited<ReturnType<typeof importViewerGlb>> | undefined;
  try {
    const bytes = buildViewerNormalOcclusionTextureUvFixtureGlb({ normalUv1: true, occlusionUv1: true, metallicRoughnessUv1: true });
    imported = await importViewerGlb(buffer(bytes), importerOptions);
    const base = { ...options(imported), textureTransformEnabled: true, pbrUv1Enabled: true, normalOcclusionUvEnabled: true };
    const result = prepareViewerSceneLoad(base);
    const primitive = imported.parsed.primitives[0]!;
    assert.equal(result.sceneHasPbrUv1, true);
    assert.equal(result.sceneHasNormalOcclusionUv, true);
    assert.ok(result.pbrTextureUv1Preparation!.streams.has(primitive));
    assert.equal(result.normalOcclusionUv1Preparation!.streams.has(primitive), false, 'one UV1 sidecar is shared');
    assert.throws(() => prepareViewerSceneLoad({ ...base, pbrUv1PipelineReady: false,
      pbrUv1PipelineUnavailableReason: 'missing PBR pipeline' }), /missing PBR pipeline/);
    assert.throws(() => prepareViewerSceneLoad({ ...base, normalOcclusionPipelineReady: false,
      normalOcclusionPipelineUnavailableReason: 'missing normal pipeline' }), /missing normal pipeline/);
    assert.throws(() => prepareViewerSceneLoad({ ...base, hasAnimations: true }), /static|animation/i);
    const invalidUv2 = structuredClone(imported.gltfDocument) as any;
    invalidUv2.materials[0].normalTexture.extensions.KHR_texture_transform.texCoord = 2;
    assert.throws(() => prepareViewerSceneLoad({ ...base, gltfDocument: invalidUv2 }), /TEXCOORD_2/);
    const invalidBaseUv = structuredClone(imported.gltfDocument) as any;
    invalidBaseUv.materials[0].pbrMetallicRoughness.baseColorTexture = { index: 0, texCoord: 1 };
    assert.throws(() => prepareViewerSceneLoad({ ...base, gltfDocument: invalidBaseUv }), /baseColorTexture.*TEXCOORD_1/);
  } finally {
    imported?.textureScene?.dispose();
    (globalThis as any).createImageBitmap = previous;
  }
  assert.equal(closed, 2);
});
