import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createViewerSceneDrawStage } from '../src/terra/viewer/viewer-scene-draw-stage.ts';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { prepareInstanceTransforms } from '../src/terra/viewer/viewer-scene-geometry.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { planGltfMorphSkinPntViewerScene } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';

const importOptions = { gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: false,
  pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: 1 << 20 };
const buffer = (bytes: Uint8Array) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
async function scene(skinned = false) {
  const fileBytes = skinned ? buffer(createViewerSkinningGlbFixture())
    : buffer(await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url)));
  const imported = await importViewerGlb(fileBytes, { ...importOptions, gpuSkinningEnabled: skinned });
  const transform = prepareInstanceTransforms(imported.parsed).transforms[0]!;
  const primitive = imported.parsed.primitives.find(item => item.meshIndex === transform.meshIndex)!;
  const instance: any = { node: transform.node, nodeIndex: transform.nodeIndex, visible: true,
    skinPose: skinned ? { matrices: new Float32Array(16) } : undefined };
  const geometry: any = { indexCount: primitive.indices.length };
  const material: any = {};
  return { fileBytes, imported, transform, primitive, instance, geometry, material };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function stageOptions(fileBytes: ArrayBuffer, extra: any = {}) {
  return { device: { limits: { maxStorageBufferBindingSize: 1 << 20 } } as any, fileBytes,
    morphPlanEntries: new Map(), morphWeightChannels: new Map(), isCurrentRequest: () => true, ...extra };
}

test('static draw uses the imported geometry and its local POSITION bounds', async () => {
  const input = await scene();
  const stage = createViewerSceneDrawStage(stageOptions(input.fileBytes));
  const draw = await stage.prepareDraw(input);
  assert.equal(draw.primitive, input.primitive);
  assert.equal(draw.geometry, input.geometry);
  assert.equal(draw.instance, input.instance);
  const values = input.primitive.positions;
  for (let axis = 0; axis < 3; axis += 1) {
    const axisValues = Array.from(values).filter((_, index) => index % 3 === axis);
    assert.equal(draw.localCenter[axis], (Math.min(...axisValues) + Math.max(...axisValues)) / 2);
  }
  const resources = stage.transferOwnership();
  stage.rollback();
  assert.equal(resources.morphDeformers.length, 0);
  assert.equal(stage.state, 'transferred');
});

test('initial skin pose failure rolls back a newly allocated deformer once', async () => {
  const input = await scene(true);
  const skinnedInstance = input.imported.skinnedScene!.meshInstances.find(item => item.nodeIndex === input.transform.nodeIndex)!;
  const skinnedSource = input.imported.skinnedPrimitiveByStatic.get(input.primitive)!;
  let disposed = 0;
  const stage = createViewerSceneDrawStage(stageOptions(input.fileBytes), {
    createSkin: async () => ({ updatePose() { throw new Error('pose failed'); }, dispose() { disposed += 1; } }),
  } as any);
  await assert.rejects(stage.prepareDraw({ ...input, skinnedInstance, skinnedSource }), /pose failed/);
  stage.rollback();
  stage.rollback();
  assert.equal(disposed, 1);
});

test('late morph allocation is destroyed when its request is cancelled before completion', async () => {
  const input = await scene();
  const pending = deferred<any>();
  let current = true, disposed = 0;
  const key = `${input.primitive.meshIndex}/${input.primitive.primitiveIndex}/${input.transform.nodeIndex}`;
  const stage = createViewerSceneDrawStage(stageOptions(input.fileBytes, {
    isCurrentRequest: () => current,
    morphPlanEntries: new Map([[key, { source: {}, initialWeights: new Float32Array([0.5]) }]]),
  }), { createMorph: () => pending.promise } as any);
  const result = stage.prepareDraw(input);
  current = false;
  stage.rollback();
  pending.resolve({ dispose() { disposed += 1; } });
  await assert.rejects(result, /cancelled or closed/);
  assert.equal(disposed, 1);
});

test('morph+skin controller selection failure is rolled back before a GPU instance exists', async () => {
  const input = await scene(true);
  const skinnedInstance = input.imported.skinnedScene!.meshInstances.find(item => item.nodeIndex === input.transform.nodeIndex)!;
  const skinnedSource = input.imported.skinnedPrimitiveByStatic.get(input.primitive)!;
  let controllerDisposed = 0, gpuAllocations = 0;
  const plan: any = { key: { meshIndex: input.primitive.meshIndex, primitiveIndex: input.primitive.primitiveIndex,
    nodeIndex: input.transform.nodeIndex }, prepared: {} };
  const stage = createViewerSceneDrawStage(stageOptions(input.fileBytes, { morphSkinPlanEntry: plan }), {
    createController: () => ({ selectClip() { throw new Error('clip rejected'); }, dispose() { controllerDisposed += 1; } }),
    createMorphSkin() { gpuAllocations += 1; },
  } as any);
  await assert.rejects(stage.prepareDraw({ ...input, skinnedInstance, skinnedSource }), /clip rejected/);
  stage.rollback();
  assert.equal(controllerDisposed, 1);
  assert.equal(gpuAllocations, 0);
});

test('public morph+skin CSM sample retains one combined draw and transfers all three owners', async () => {
  const previous = globalThis.createImageBitmap;
  (globalThis as any).createImageBitmap = async () => ({ width: 1, height: 1, close() {} });
  try {
    const fileBytes = buffer(await readFile(new URL('./fixtures/public/terra-test-morph-skin-csm.glb', import.meta.url)));
    const imported = await importViewerGlb(fileBytes, { ...importOptions, gpuSkinningEnabled: true, gpuMorphEnabled: true });
    const skinnedScene = imported.skinnedScene!;
    const transform = prepareInstanceTransforms(imported.parsed).transforms[0]!;
    const primitive = imported.parsed.primitives[0]!;
    const prepared = prepareGltfGpuMorphSkinPntGlb(fileBytes, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
    const plan = planGltfMorphSkinPntViewerScene(skinnedScene, [prepared], [{
      meshIndex: 0, primitiveIndex: 0, nodeIndex: 0, renderPath: 'direct-pnt-normal-map',
    }], { maxSceneGpuBufferBytes: 4096 });
    const entry = plan.entries[0]!;
    const calls: string[] = [];
    const controller: any = { selectClip(index: number) { calls.push('clip:' + index); }, dispose() { calls.push('dispose-controller'); } };
    const crossfade: any = { selectClip(index: number, time: number) { calls.push('crossfade:' + index + ':' + time); },
      dispose() { calls.push('dispose-crossfade'); } };
    const deformer: any = { dispose() { calls.push('dispose-deformer'); } };
    const stage = createViewerSceneDrawStage(stageOptions(fileBytes, { morphSkinPlanEntry: entry }), {
      createController: () => controller,
      createCrossfade: () => crossfade,
      createMorphSkin: async (_device: any, actual: any) => { assert.equal(actual, entry.prepared); return deformer; },
      createSkin() { throw new Error('combined draw must not create rigid skinning'); },
      createSkinPnt() { throw new Error('combined draw must not create standalone PNT skinning'); },
    } as any);
    const draw = await stage.prepareDraw({
      transform, primitive, geometry: { indexCount: primitive.indices.length } as any, material: {} as any,
      instance: { node: transform.node, nodeIndex: transform.nodeIndex, skinPose: { matrices: new Float32Array(16) } } as any,
      skinnedInstance: skinnedScene.meshInstances[0], skinnedSource: imported.skinnedPrimitiveByStatic.get(primitive),
      pntPrepared: imported.skinnedPntPreparedByStatic.get(primitive),
    });
    const owners = stage.transferOwnership();
    assert.equal(draw.morphSkinPntPlan, entry);
    assert.equal(draw.morphSkinPntInstance, deformer);
    assert.deepEqual(calls, ['clip:0', 'crossfade:0:0']);
    assert.deepEqual(owners.morphSkinPntControllers, [controller]);
    assert.deepEqual(owners.morphSkinPntCrossfadeControllers, [crossfade]);
    assert.deepEqual(owners.morphSkinPntInstances, [deformer]);
    imported.skinnedTextureImages?.dispose();
  } finally {
    (globalThis as any).createImageBitmap = previous;
  }
});

test('successful morph draw transfers its deformer and initial weights to the viewer', async () => {
  const input = await scene();
  const key = `${input.primitive.meshIndex}/${input.primitive.primitiveIndex}/${input.transform.nodeIndex}`;
  let disposed = 0;
  const deformer: any = { dispose() { disposed += 1; } };
  const weights = new Float32Array([0.25, 0.75]);
  const stage = createViewerSceneDrawStage(stageOptions(input.fileBytes, {
    morphPlanEntries: new Map([[key, { source: {}, initialWeights: weights }]]),
  }), { createMorph: async () => deformer } as any);
  const draw = await stage.prepareDraw(input);
  const resources = stage.transferOwnership();
  stage.rollback();
  assert.equal(draw.morphDeformer, deformer);
  assert.equal(draw.morphInitialWeights, weights);
  assert.deepEqual(resources.morphDeformers, [deformer]);
  assert.equal(disposed, 0);
});
