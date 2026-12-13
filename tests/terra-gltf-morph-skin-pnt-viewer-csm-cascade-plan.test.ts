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
  GltfGpuMorphSkinPntCascadedFrame,
  GltfGpuMorphSkinPntInstance,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';

function fixture() {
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
  const base: GltfMorphSkinPntViewerCsmCascadeInput = {
    scenePlan,
    directionalShadowPlan,
    materialCsmPlan,
    cascadeCount: 2,
    gates: {
      resourcesReady: true,
      shadowsEnabled: true,
      csmEnabled: true,
      hasSingularInstances: false,
      ssao: false,
      specularIbl: false,
      cluster: false,
      compact: false,
      lod: false,
    },
    readiness: {
      activeCascadeMapCount: 2,
      morphDepthCascadePipelineCount: 2,
      morphColorPipelineReady: true,
      csmReceiverPipelineReady: true,
      staticCasterPathReady: true,
    },
  };
  return { glb, prepared, scenePlan, entry, key, materialDraw, base };
}

function frameMock(
  targetCount: number,
  events: string[],
): GltfGpuMorphSkinPntInstance {
  return {
    targetCount,
    beginCascadedFrame(weights: ArrayLike<number>, matrices: ArrayLike<number>, cascades: number) {
      events.push('begin:' + cascades + ':' + Array.from(weights).join(',') + ':' + matrices.length);
      const seen = new Set<GltfGpuMorphSkinPntCascadePassRole>();
      return {
        encode() { events.push('encode'); },
        drawPass(role: GltfGpuMorphSkinPntCascadePassRole, _pass, setup) {
          assert.ok(!seen.has(role), 'the instance role is called exactly once');
          seen.add(role);
          events.push('role:' + role);
          setup({} as never, {} as never);
        },
        commit() {
          assert.equal(seen.size, cascades + 1);
          events.push('commit');
        },
        cancel() { events.push('cancel'); },
      } satisfies GltfGpuMorphSkinPntCascadedFrame;
    },
  } as unknown as GltfGpuMorphSkinPntInstance;
}

function frameItem(key: string, instance: GltfGpuMorphSkinPntInstance, controller: ReturnType<typeof createGltfMorphSkinPntSceneController>, events: string[]) {
  let samples = 0;
  return {
    key,
    instance,
    controller: {
      sample(timeSeconds: number) {
        samples += 1;
        events.push('sample:' + timeSeconds);
        return controller.sample(timeSeconds);
      },
    },
    modelMatrix: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]),
    setupShadowDrawState(_pass: unknown, _buffers: unknown, _pose: unknown, _matrix: Float32Array, index?: number) {
      events.push('shadow:' + index);
    },
    setupColorDrawState() { events.push('colorSetup'); },
    get samples() { return samples; },
  };
}

test('generated GLB, OPAQUE material routes and active 2-cascade resources admit one shared animated PNT token', () => {
  const value = fixture();
  const plan = planGltfMorphSkinPntViewerCsmCascades(value.base);
  assert.equal(plan.enabled, true);
  assert.equal(plan.reason, null);
  assert.equal(plan.cascadeCount, 2);
  assert.deepEqual(plan.morphKeys, [value.key]);

  const controller = createGltfMorphSkinPntSceneController(value.glb, value.prepared);
  controller.selectClip(0);
  const events: string[] = [];
  const item = frameItem(value.key, frameMock(value.prepared.morph.targetCount, events), controller, events);
  const matrix0 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const matrix1 = new Float32Array(matrix0);
  matrix1[0] = 0.5;
  const frame = beginGltfMorphSkinPntViewerCsmCascadeFrame(plan, [item], 0.25, [matrix0, matrix1]);
  const encoder = {} as GPUCommandEncoder;
  const pass = {} as GPURenderPassEncoder;
  frame.encode(encoder);
  frame.drawPass('shadow-cascade-0', encoder, pass);
  frame.drawPass('shadow-cascade-1', encoder, pass);
  frame.drawPass('color', encoder, pass);
  frame.commit();
  assert.equal(item.samples, 1);
  assert.deepEqual(events.filter(value => value.startsWith('role:')), [
    'role:shadow-cascade-0', 'role:shadow-cascade-1', 'role:color',
  ]);
  assert.equal(events.filter(value => value === 'commit').length, 1);
  controller.dispose();
});

test('CSM blockers and incomplete candidate resource sets hard-disable without stale or generic fallback', () => {
  const { base, glb, prepared, key } = fixture();
  const blockedVariants: Array<[string, GltfMorphSkinPntViewerCsmCascadeInput]> = [
    ['resources', { ...base, gates: { ...base.gates, resourcesReady: false } }],
    ['directional toggle', { ...base, gates: { ...base.gates, shadowsEnabled: false } }],
    ['CSM mode toggle', { ...base, gates: { ...base.gates, csmEnabled: false } }],
    ['singular model', { ...base, gates: { ...base.gates, hasSingularInstances: true } }],
    ['SSAO', { ...base, gates: { ...base.gates, ssao: true } }],
    ['specular IBL', { ...base, gates: { ...base.gates, specularIbl: true } }],
    ['cluster', { ...base, gates: { ...base.gates, cluster: true } }],
    ['compact', { ...base, gates: { ...base.gates, compact: true } }],
    ['LOD', { ...base, gates: { ...base.gates, lod: true } }],
    ['partial maps', { ...base, readiness: { ...base.readiness, activeCascadeMapCount: 1 } }],
    ['partial depth pipelines', { ...base, readiness: { ...base.readiness, morphDepthCascadePipelineCount: 1 } }],
    ['missing receiver', { ...base, readiness: { ...base.readiness, csmReceiverPipelineReady: false } }],
    ['missing morph color', { ...base, readiness: { ...base.readiness, morphColorPipelineReady: false } }],
    ['missing static caster route', { ...base, readiness: { ...base.readiness, staticCasterPathReady: false } }],
    ['missing CSM material', { ...base, materialCsmPlan: { ...base.materialCsmPlan, canSubmitCsmFrame: false, fallbackReason: 'MASK route unavailable' } }],
  ];
  for (const [label, input] of blockedVariants) {
    const plan = planGltfMorphSkinPntViewerCsmCascades(input);
    assert.equal(plan.enabled, false, label);
    assert.ok(plan.reason, label + ' must expose a disabled status');
  }

  const controller = createGltfMorphSkinPntSceneController(glb, prepared);
  controller.selectClip(0);
  const events: string[] = [];
  const instance = frameMock(prepared.morph.targetCount, events);
  const disabled = planGltfMorphSkinPntViewerCsmCascades({
    ...base, readiness: { ...base.readiness, activeCascadeMapCount: 1 },
  });
  assert.throws(() => beginGltfMorphSkinPntViewerCsmCascadeFrame(
    disabled,
    [frameItem(key, instance, controller, events)],
    0.25,
    [new Float32Array(16), new Float32Array(16)],
  ), /refusing retained or partial maps/);
  assert.equal(events.some(value => value.startsWith('begin:')), false);
  controller.dispose();
});

test('CSM route must match each exact OPAQUE PBR draw and caster identities must cover scene plan', () => {
  const { base } = fixture();
  const wrongAlphaRoute = prepareGltfMaterialCsmPlan([{
    ...base.materialCsmPlan.draws[0]!,
    alphaMode: 'MASK',
    pipelineKey: 'pbr:MASK:single',
  }], { maskCasterReady: true });
  const materialMismatch = planGltfMorphSkinPntViewerCsmCascades({
    ...base, materialCsmPlan: wrongAlphaRoute,
  });
  assert.equal(materialMismatch.enabled, false);
  assert.match(materialMismatch.reason!, /material route/);

  const wrongCaster = planGltfMorphSkinDirectionalShadow(true, [
    { key: '9/9/9', kind: 'morph-skin-pnt-opaque', alphaMode: 'OPAQUE' },
  ]);
  const identityMismatch = planGltfMorphSkinPntViewerCsmCascades({
    ...base, directionalShadowPlan: wrongCaster,
  });
  assert.equal(identityMismatch.enabled, false);
  assert.match(identityMismatch.reason!, /does not cover exactly/);

  assert.throws(() => planGltfMorphSkinPntViewerCsmCascades({
    ...base, cascadeCount: 5,
  }), /between 1 and 4/);
  assert.throws(() => planGltfMorphSkinPntViewerCsmCascades({
    ...base, gates: { ...base.gates, lod: undefined } as never,
  }), /explicit boolean CSM gate/);
  assert.throws(() => planGltfMorphSkinPntViewerCsmCascades({
    ...base, readiness: { ...base.readiness, morphColorPipelineReady: undefined } as never,
  }), /readiness boolean/);
});
