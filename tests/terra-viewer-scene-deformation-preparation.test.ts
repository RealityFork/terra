import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { prepareViewerSceneLoad } from '../src/terra/viewer/viewer-scene-load-preparation.ts';
import { prepareViewerSceneDeformation } from '../src/terra/viewer/viewer-scene-deformation-preparation.ts';

async function load(name: string, deformation: boolean) {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/' + name, import.meta.url)));
  const fileBytes = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const imported = await importViewerGlb(fileBytes, {
    gpuMorphEnabled: deformation, gpuSkinningEnabled: deformation, textureTransformEnabled: false,
    pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: 1 << 24,
  });
  const sceneLoad = prepareViewerSceneLoad({
    parsed: imported.parsed, gltfDocument: imported.gltfDocument, hasAnimations: imported.hasAnimations,
    sceneHasSkins: imported.sceneHasSkins, sceneHasMorphTargets: imported.sceneHasMorphTargets,
    unlitDescriptors: imported.unlitDescriptors, textureTransformEnabled: false, pbrUv1Enabled: false,
    normalOcclusionUvEnabled: false, normalOcclusionPipelineReady: false,
    normalOcclusionPipelineUnavailableReason: '', pbrUv1PipelineReady: false, pbrUv1PipelineUnavailableReason: '',
  });
  return { fileBytes, imported, sceneLoad };
}

test('static scene with no deformation returns empty plans without allocations', async () => {
  const input = await load('terra-test.glb', false);
  const result = prepareViewerSceneDeformation({ ...input, pntPipelinesReady: false });
  assert.equal(result.morphPlanEntries.size, 0);
  assert.equal(result.morphWeightChannels.size, 0);
  assert.equal(result.morphSkinPlanEntry, undefined);
  assert.equal(result.morphSkinCsmScenePlan, undefined);
  assert.equal(result.morphAnimationDuration, undefined);
  input.imported.textureScene?.dispose();
});

test('real morph+skin GLB preserves CSM plans and rejects missing PNT pipelines', async () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true,
    value: async () => ({ width: 1, height: 1, close() {} }) });
  try {
    const input = await load('terra-test-morph-skin-csm.glb', true);
    assert.throws(() => prepareViewerSceneDeformation({ ...input, pntPipelinesReady: false }), /pipelines are unavailable/);
    const result = prepareViewerSceneDeformation({ ...input, pntPipelinesReady: true });
    assert.ok(result.morphSkinPlanEntry);
    assert.ok(result.morphSkinCsmScenePlan);
    assert.ok(result.morphSkinCsmDirectionalPlan);
    assert.ok(result.morphSkinCsmMaterialPlan);
    assert.equal(result.morphSkinCsmScenePlan!.entries[0], result.morphSkinPlanEntry);
    assert.ok(result.skinBudget);
    input.imported.skinnedTextureImages?.dispose();
  } finally {
    if (previous) Object.defineProperty(globalThis, 'createImageBitmap', previous);
    else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  }
});
