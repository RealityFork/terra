import test from 'node:test';
import assert from 'node:assert/strict';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { prepareViewerSceneLoad } from '../src/terra/viewer/viewer-scene-load-preparation.ts';
import { createViewerSceneMaterialStage } from '../src/terra/viewer/materials/viewer-scene-material-stage.ts';
import { prepareGltfTextureTransformBinding } from '../src/terra/gltf/materials/gltf-texture-transform-binding.ts';
import { quantizedTexturedFixture } from './terra-quantized-textured-fixture.ts';

const options = { gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: true,
  pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: 1 << 20 };
const buffer = (bytes: Uint8Array) => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;

test('quantized textured GLB retains transformed texture binding, decoded geometry and cleanup', async () => {
  const previousBitmap = globalThis.createImageBitmap, previousUsage = globalThis.GPUBufferUsage;
  let closed = 0;
  (globalThis as any).createImageBitmap = async () => ({ width: 4, height: 4, close() { closed++; } });
  (globalThis as any).GPUBufferUsage = { UNIFORM: 64 };
  try {
    const bytes = buffer(quantizedTexturedFixture());
    await assert.rejects(parseTexturedSceneGLB(bytes, { textureTransformHandling: 'external' }), /quantization/i);
    await assert.rejects(importViewerGlb(bytes, { ...options, textureTransformEnabled: false }), /texture_transform/i);
    const imported = await importViewerGlb(bytes, options);
    assert.ok(imported.textureScene);
    try {
      const primitive = imported.parsed.primitives[0]!;
      assert.deepEqual([...primitive.positions], [-1, 0, 0, 1, 0, 0, 0, 1, 0]);
      assert.equal(primitive.attributes.POSITION!.componentType, 5122);
      assert.equal(primitive.attributes.POSITION!.normalized, true);
      const material = (imported.gltfDocument as any).materials[0];
      const textureInfo = material.pbrMetallicRoughness.baseColorTexture;
      assert.throws(() => prepareGltfTextureTransformBinding(imported.gltfDocument, textureInfo, { ...primitive }), /POSITION/);
      const previousPosition = primitive.positions[0]!;
      primitive.positions[0] = 0;
      assert.throws(() => prepareGltfTextureTransformBinding(imported.gltfDocument, textureInfo, primitive), /must match/);
      primitive.positions[0] = previousPosition;
      const prepared = prepareViewerSceneLoad({ parsed: imported.parsed, gltfDocument: imported.gltfDocument,
        hasAnimations: imported.hasAnimations, sceneHasSkins: imported.sceneHasSkins, sceneHasMorphTargets: imported.sceneHasMorphTargets,
        textureTransformEnabled: true, pbrUv1Enabled: false, normalOcclusionUvEnabled: false,
        normalOcclusionPipelineReady: false, normalOcclusionPipelineUnavailableReason: '',
        pbrUv1PipelineReady: false, pbrUv1PipelineUnavailableReason: '' });
      assert.deepEqual(prepared.bounds.center, [10, 1.5, 0]);
      const groups: any[] = [], buffers: any[] = [], texture = { view: {}, sampler: {} };
      const device: any = { createBuffer(desc: any) { const storage = new ArrayBuffer(desc.size);
        return { storage, getMappedRange: () => storage, unmap() {}, destroy() {} }; },
        createBindGroup(desc: any) { groups.push(desc); return {}; } };
      const stage = createViewerSceneMaterialStage({ device, materials: imported.parsed.materials,
        textureDescriptors: imported.textureDescriptors, getTexture: async () => texture as any,
        fallbackTexture: texture as any, fallbackNormalTexture: texture as any,
        baseColorUvTransforms: prepared.baseColorUvTransforms, pbrTextureUvTransforms: prepared.pbrTextureUvTransforms,
        defaultEmissiveStrength: 1, emissiveStrengthF32: imported.emissiveStrengthF32,
        materialLayout: {} as any, trackBuffer(value) { buffers.push(value); return value; }, isCurrentRequest: () => true });
      await stage.getMaterial(imported.parsed.primitives[0]!);
      assert.equal(groups[0].entries[1].resource, texture.view);
      const rows = new Float32Array(buffers[0].storage).slice(16, 24);
      const expected = [0, -0.5, 0.25, 0, 0.5, 0, 0.25, 0];
      expected.forEach((value, index) => assert.ok(Math.abs(rows[index]! - value) < 1e-6));
      assert.equal(primitive.attributes.POSITION!.componentType, 5122);
      assert.equal(primitive.attributes.POSITION!.normalized, true);
      stage.rollback();
    } finally { imported.textureScene!.dispose(); }
    assert.equal(closed, 1);
  } finally {
    (globalThis as any).createImageBitmap = previousBitmap;
    (globalThis as any).GPUBufferUsage = previousUsage;
  }
});
