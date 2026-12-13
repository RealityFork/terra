import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfMaterialCsmPlan } from '../src/terra/gltf/lighting/gltf-material-csm-plan.ts';
import type { GltfMaterialDrawPlan } from '../src/terra/gltf/materials/gltf-material-pipeline.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { planGltfMorphSkinPntViewerScene } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { planGltfMorphSkinDirectionalShadow } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import {
  beginGltfMorphSkinPntViewerCsmCascadeFrame,
  planGltfMorphSkinPntViewerCsmCascades,
  type GltfMorphSkinPntViewerCsmCascadeInput,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-csm-cascade-plan.ts';
import type {
  GltfGpuMorphSkinPntCascadePassRole,
  GltfGpuMorphSkinPntInstance,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';

function makeActiveSample() {
  // This is a real generated GLB, not hand-authored parsed scene data: OPAQUE
  // triangle, P/N/T, normal texture on UV0, two morph targets, skin and clips.
  const glb = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const scene = parseSkinnedSceneGLB(glb, { morphHandling: 'external' });
  const prepared = prepareGltfGpuMorphSkinPntGlb(glb, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const scenePlan = planGltfMorphSkinPntViewerScene(scene, [prepared], [
    { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0, renderPath: 'direct-pnt-normal-map' },
  ], { maxSceneGpuBufferBytes: 4096 });
  const entry = scenePlan.entries[0]!;
  const materialDraw: GltfMaterialDrawPlan = {
    meshIndex: entry.key.meshIndex,
    primitiveIndex: entry.key.primitiveIndex,
    materialIndex: entry.primitive.materialIndex,
    pipeline: 'pbr',
    alphaMode: 'OPAQUE',
    doubleSided: entry.material.parameters.doubleSided,
    pipelineKey: 'pbr:OPAQUE:' + (entry.material.parameters.doubleSided ? 'double' : 'single'),
  };
  const materialCsmPlan = prepareGltfMaterialCsmPlan([materialDraw], { maskCasterReady: false });
  const key = entry.key.meshIndex + '/' + entry.key.primitiveIndex + '/' + entry.key.nodeIndex;
  const directionalShadowPlan = planGltfMorphSkinDirectionalShadow(true, [
    { key, kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
  const input: GltfMorphSkinPntViewerCsmCascadeInput = {
    scenePlan,
    directionalShadowPlan,
    materialCsmPlan,
    cascadeCount: 2,
    gates: {
      resourcesReady: true, shadowsEnabled: true, csmEnabled: true, hasSingularInstances: false,
      ssao: false, specularIbl: false, cluster: false, compact: false, lod: false,
    },
    readiness: {
      activeCascadeMapCount: 2,
      morphDepthCascadePipelineCount: 2,
      morphColorPipelineReady: true,
      csmReceiverPipelineReady: true,
      staticCasterPathReady: true,
    },
  };
  return { glb, prepared, key, input };
}

function fakeInstance(targetCount: number, events: string[]): GltfGpuMorphSkinPntInstance {
  let pendingRoles: Set<GltfGpuMorphSkinPntCascadePassRole> | undefined;
  return {
    targetCount,
    beginCascadedFrame(weights: ArrayLike<number>, jointMatrices: ArrayLike<number>, count: number) {
      events.push('begin:' + count + ':' + Array.from(weights).join(',') + ':' + jointMatrices.length);
      pendingRoles = new Set();
      return {
        encode() { events.push('encode'); },
        drawPass(role: GltfGpuMorphSkinPntCascadePassRole, _pass, setup) {
          if (!pendingRoles || pendingRoles.has(role)) throw new Error('duplicate/unopened role');
          pendingRoles.add(role);
          events.push(role);
          setup({} as never, {} as never);
        },
        commit() {
          assert.equal(pendingRoles?.size, count + 1);
          events.push('commit');
          pendingRoles = undefined;
        },
        cancel() { events.push('cancel'); pendingRoles = undefined; },
      };
    },
  } as unknown as GltfGpuMorphSkinPntInstance;
}

function makeItem(key: string, instance: GltfGpuMorphSkinPntInstance, controller: ReturnType<typeof createGltfMorphSkinPntSceneController>, events: string[]) {
  let lastPose: ReturnType<typeof controller.sample> | undefined;
  return {
    key,
    instance,
    controller: {
      sample(timeSeconds: number) {
        events.push('sample:' + timeSeconds);
        lastPose = controller.sample(timeSeconds);
        return lastPose;
      },
    },
    modelMatrix: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]),
    setupShadowDrawState(_pass: unknown, _buffers: unknown, pose: unknown, _matrix: Float32Array, cascadeIndex?: number) {
      assert.equal(pose, lastPose);
      assert.ok(cascadeIndex === 0 || cascadeIndex === 1);
    },
    setupColorDrawState(_pass: unknown, _buffers: unknown, pose: unknown) {
      assert.equal(pose, lastPose);
    },
  };
}

function roles(frame: ReturnType<typeof beginGltfMorphSkinPntViewerCsmCascadeFrame>, encoder: GPUCommandEncoder) {
  frame.encode(encoder);
  const pass = {} as GPURenderPassEncoder;
  frame.drawPass('shadow-cascade-0', encoder, pass);
  frame.drawPass('shadow-cascade-1', encoder, pass);
  frame.drawPass('color', encoder, pass);
  frame.commit();
}

test('generated GLB CSM UI toggle, clip failure and recovery never reuse an old pose/token', () => {
  const { glb, prepared, key, input } = makeActiveSample();
  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  const events: string[] = [];
  const instance = fakeInstance(prepared.morph.targetCount, events);
  const item = makeItem(key, instance, controller, events);
  try {
    const enabled = planGltfMorphSkinPntViewerCsmCascades(input);
    assert.equal(enabled.enabled, true);

    controller.selectClip(0);
    const first = beginGltfMorphSkinPntViewerCsmCascadeFrame(enabled, [item], 0.5, [
      new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    ]);
    roles(first, {} as GPUCommandEncoder);
    assert.equal(events.filter(value => value === 'commit').length, 1);

    const toggledOff = planGltfMorphSkinPntViewerCsmCascades({
      ...input,
      gates: { ...input.gates, shadowsEnabled: false },
    });
    assert.equal(toggledOff.enabled, false);
    assert.throws(() => beginGltfMorphSkinPntViewerCsmCascadeFrame(
      toggledOff, [item], 0.75, [new Float32Array(16), new Float32Array(16)],
    ), /Enable directional shadows/);
    assert.equal(events.filter(value => value.startsWith('begin:')).length, 1,
      'toggle-off must not reserve or reuse a previous instance token');

    const reenabled = planGltfMorphSkinPntViewerCsmCascades(input);
    controller.selectClip(2);
    const beforeBadClip = events.length;
    assert.throws(() => beginGltfMorphSkinPntViewerCsmCascadeFrame(
      reenabled, [item], 1, [
        new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
        new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      ],
    ), /singular|determinant|normal/);
    assert.equal(events.slice(beforeBadClip).some(value => value.startsWith('begin:')), false,
      'invalid singular endpoint must fail before reserving a GPU token');

    controller.selectClip(1);
    const recovered = beginGltfMorphSkinPntViewerCsmCascadeFrame(reenabled, [item], 0.5, [
      new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    ]);
    roles(recovered, {} as GPUCommandEncoder);
    assert.equal(events.filter(value => value === 'commit').length, 2);
  } finally {
    controller.dispose();
  }
  assert.throws(() => controller.sample(0.5), /disposed/);
});
