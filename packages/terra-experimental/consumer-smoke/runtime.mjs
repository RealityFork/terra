import assert from 'node:assert/strict';
import * as terra from '@realityfork/terra';
import { createTerraVfxPlayer } from '@realityfork/terra/vfx';

assert.equal(terra.createTerraVfxPlayer, undefined);
assert.equal(createTerraVfxPlayer({ recipes: {}, textures: new Map() }).activeCount, 0);

for (const name of [
  'Node',
  'parseGLB',
  'parseStaticSceneGLB',
  'createTerraStaticGlbRenderer',
  'validateTerraStaticGlbRendererFormat',
  'terraStaticRendererLinearToSrgbCpu',
  'resolveLocalGltfFilesToGlb',
  'resolveGltfFileListPackage',
  'createTerraMaskAlphaMipChain',
  'clusterTriangleMesh',
  'createClusterCullGpuResources',
  'createClusterIndexCompactionResources',
  'createClusterIndexWorkgroupCompactionResources',
  'createGltfGpuSkinningDeformer',
  'createGltfIndirectSkinningDeformer',
  'morphVertexAttributesCpu',
  'createGltfGpuMorphDeformer',
  'prepareGltfGpuMorphPrimitive',
  'prepareGltfMorphWeightsChannel',
  'createCursorWorldRay',
  'rayPickIndexedMesh',
  'pickStaticScene',
  'buildIndexedMeshBvh',
  'intersectIndexedMeshBvh',
  'rayPickBvhInstance',
  'pickBvhSceneAtCursor',
  'createTerraWorldCollision',
  'encodeTerraWorldCollisionMesh',
  'terraBloomCpu',
  'validateTerraBloom',
  'parseGltfPunctualLights',
  'inspectGltfExtensionSupport',
  'transformPunctualLightNode',
  'evaluatePunctualLighting',
  'createGltfPunctualLightGpuBuffer',
  'prepareGltfPunctualLightGpuData',
  'evaluateGltfPunctualPbrDirectSum',
  'SsaoGpuPass',
  'validateSsaoGpuSize',
  'createTerraBloomGpuResources',
  'createEdgeAaGpuPass',
  'validateEdgeAaGpuConfig',
  'validateEdgeAaLdrPixels',
  'createGpuTimingProfiler',
  'createTerraPatchDiffuseGiGpuPass',
  'validateTerraPatchGiGpuCapacity',
  'createTerraTemporalHistoryGpu',
  'accumulateTerraTemporalRadiance',
  'createTerraParticleSimulation',
  'createTerraParticleEmitterSimulation',
  'validateTerraParticleConfig',
  'validateTerraParticleStep',
  'createTerraParticleCompactor',
  'validateTerraParticleCompactionCapacity',
  'createTerraParticleEmitter',
  'sampleTerraParticleSpawn',
  'validateTerraParticleEmitterConfig',
]) {
  assert.equal(typeof terra[name], 'function', name + ' should be exported by the built ESM entry');
}
assert.equal(typeof terra.TERRA_PBR_LIGHTING_WGSL, 'string');
assert.equal(terra.TERRA_STATIC_GLB_RENDERER_MAX_SCENE_TEXTURE_BYTES, 128 * 1024 * 1024);
assert.equal(typeof terra.TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX, 'string');

function makeTranslationGlb(translation) {
  const document = {
    asset: { version: '2.0', generator: 'Terra two-scene package smoke' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ translation }],
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const totalLength = 20 + jsonLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, totalLength);
  bytes.set(json, 20);
  return bytes;
}
const firstScene = terra.parseStaticSceneGLB(makeTranslationGlb([1, 0, 0]));
const secondScene = terra.parseStaticSceneGLB(makeTranslationGlb([7, 0, 0]));
assert.equal(firstScene.scene.nodes.length, 1);
assert.equal(secondScene.scene.nodes.length, 1);
assert.equal(firstScene.scene.getNode(0)?.worldMatrix[12], 1);
assert.equal(secondScene.scene.getNode(0)?.worldMatrix[12], 7);
assert.notEqual(firstScene.scene, secondScene.scene);
console.log('PASS package ESM import resolves built output; two distinct GLB scenes load through public parseStaticSceneGLB');
