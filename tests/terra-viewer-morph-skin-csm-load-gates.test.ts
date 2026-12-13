import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { prepareGltfMaterialCsmPlan } from '../src/terra/gltf/lighting/gltf-material-csm-plan.ts';
import type { GltfMaterialDrawPlan } from '../src/terra/gltf/materials/gltf-material-pipeline.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import {
  planGltfMorphSkinPntViewerScene,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { planGltfMorphSkinDirectionalShadow } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import {
  planGltfMorphSkinPntViewerCsmCascades,
  type GltfMorphSkinPntViewerCsmCascadeInput,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-csm-cascade-plan.ts';
import { createViewerCsmMorphPntCasterPipeline } from '../src/terra/viewer/lighting/viewer-csm-morph-pnt-caster.ts';

const samplePath = new URL('./fixtures/public/terra-test-morph-skin-csm.glb', import.meta.url);

function mockDepthDevice() {
  const events: string[] = [];
  let pipelineDescriptor: Record<string, unknown> | undefined;
  const pipeline = {} as GPURenderPipeline;
  const device = {
    pushErrorScope(filter: string) { events.push('push:' + filter); },
    popErrorScope: async () => { events.push('pop'); return null; },
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createPipelineLayout(descriptor: Record<string, unknown>) {
      events.push('layout');
      return descriptor as unknown as GPUPipelineLayout;
    },
    createRenderPipeline(descriptor: Record<string, unknown>) {
      events.push('pipeline');
      pipelineDescriptor = descriptor;
      return pipeline;
    },
  } as unknown as GPUDevice;
  return { device, events, pipeline, get descriptor() { return pipelineDescriptor; } };
}

test('public morph+skin sample reaches viewer CSM caster admission only after depth pipeline initialization', async () => {
  const glb = new Uint8Array(await readFile(samplePath));
  const imported = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  });
  const scenePlan = planGltfMorphSkinPntViewerScene(imported, [prepared], [{
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
    renderPath: 'direct-pnt-normal-map',
  }], { maxSceneGpuBufferBytes: 4096 });
  assert.equal(scenePlan.entries.length, 1);

  const entry = scenePlan.entries[0]!;
  const draw: GltfMaterialDrawPlan = {
    meshIndex: entry.key.meshIndex,
    primitiveIndex: entry.key.primitiveIndex,
    materialIndex: entry.primitive.materialIndex,
    pipeline: 'pbr',
    alphaMode: 'OPAQUE',
    doubleSided: entry.material.parameters.doubleSided,
    pipelineKey: 'pbr:OPAQUE:' + (entry.material.parameters.doubleSided ? 'double' : 'single'),
  };
  const materialCsmPlan = prepareGltfMaterialCsmPlan([draw], { maskCasterReady: false });
  const key = entry.key.meshIndex + '/' + entry.key.primitiveIndex + '/' + entry.key.nodeIndex;
  const directionalShadowPlan = planGltfMorphSkinDirectionalShadow(true, [{
    key,
    kind: 'morph-skin-pnt-opaque',
    alphaMode: 'OPAQUE',
  }]);

  const mock = mockDepthDevice();
  const lightLayout = {} as GPUBindGroupLayout;
  const modelLayout = {} as GPUBindGroupLayout;
  let depthPipeline: GPURenderPipeline | undefined;
  const gates = {
    resourcesReady: true,
    shadowsEnabled: true,
    csmEnabled: true,
    hasSingularInstances: false,
    ssao: false,
    specularIbl: false,
    cluster: false,
    compact: false,
    lod: false,
  } as const;
  const input = (readiness: GltfMorphSkinPntViewerCsmCascadeInput['readiness'], gateOverride = gates) => ({
    scenePlan,
    directionalShadowPlan,
    materialCsmPlan,
    cascadeCount: 3,
    gates: gateOverride,
    readiness,
  });

  const beforeDepthInit = planGltfMorphSkinPntViewerCsmCascades(input({
    activeCascadeMapCount: 3,
    morphDepthCascadePipelineCount: 0,
    morphColorPipelineReady: true,
    csmReceiverPipelineReady: true,
    staticCasterPathReady: true,
  }));
  assert.equal(beforeDepthInit.enabled, false, 'missing dynamic depth pipeline must deny CSM');

  depthPipeline = await createViewerCsmMorphPntCasterPipeline(
    mock.device,
    lightLayout,
    modelLayout,
    { depthBias: 2, depthBiasSlopeScale: 1.5 },
  );
  assert.equal(depthPipeline, mock.pipeline);
  assert.deepEqual(mock.events, [
    'push:out-of-memory', 'push:validation', 'layout', 'pipeline', 'pop', 'pop',
  ]);
  const descriptor = mock.descriptor!;
  assert.deepEqual(
    (descriptor.layout as { bindGroupLayouts: GPUBindGroupLayout[] }).bindGroupLayouts,
    [lightLayout, modelLayout],
  );
  assert.deepEqual(descriptor.depthStencil, {
    format: 'depth32float',
    depthWriteEnabled: true,
    depthCompare: 'less',
    depthBias: 2,
    depthBiasSlopeScale: 1.5,
  });

  const admitted = planGltfMorphSkinPntViewerCsmCascades(input({
    activeCascadeMapCount: 3,
    morphDepthCascadePipelineCount: depthPipeline ? 3 : 0,
    morphColorPipelineReady: true,
    csmReceiverPipelineReady: true,
    staticCasterPathReady: true,
  }));
  assert.equal(admitted.enabled, true);
  assert.deepEqual(admitted.morphKeys, [key]);

  for (const [name, gateOverride] of [
    ['directional shadows off', { ...gates, shadowsEnabled: false }],
    ['CSM off', { ...gates, csmEnabled: false }],
    ['SSAO on', { ...gates, ssao: true }],
    ['LOD on', { ...gates, lod: true }],
    ['scene resources unavailable', { ...gates, resourcesReady: false }],
  ] as const) {
    const blocked = planGltfMorphSkinPntViewerCsmCascades(input({
      activeCascadeMapCount: 3,
      morphDepthCascadePipelineCount: 3,
      morphColorPipelineReady: true,
      csmReceiverPipelineReady: true,
      staticCasterPathReady: true,
    }, gateOverride));
    assert.equal(blocked.enabled, false, name);
    assert.ok(blocked.reason, name + ' must surface an explicit fallback reason');
  }

  for (const readiness of [
    {
      activeCascadeMapCount: 2,
      morphDepthCascadePipelineCount: 3,
      morphColorPipelineReady: true,
      csmReceiverPipelineReady: true,
      staticCasterPathReady: true,
    },
    {
      activeCascadeMapCount: 3,
      morphDepthCascadePipelineCount: 2,
      morphColorPipelineReady: true,
      csmReceiverPipelineReady: true,
      staticCasterPathReady: true,
    },
    {
      activeCascadeMapCount: 3,
      morphDepthCascadePipelineCount: 3,
      morphColorPipelineReady: false,
      csmReceiverPipelineReady: true,
      staticCasterPathReady: true,
    },
  ] as const) {
    const blocked = planGltfMorphSkinPntViewerCsmCascades(input(readiness));
    assert.equal(blocked.enabled, false);
    assert.ok(blocked.reason);
  }
});
