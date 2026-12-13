import assert from 'node:assert/strict';
import test from 'node:test';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  planViewerInstanceLodGpuIntegration,
  summarizeViewerInstanceLodGpuReadback,
  tryDispatchViewerInstanceLodGpuPrimitive,
  type ViewerInstanceLodGpuIntegrationGate,
} from '../src/terra/viewer/geometry/viewer-instance-lod-gpu-integration-plan.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

const gate: ViewerInstanceLodGpuIntegrationGate = Object.freeze({
  enabled: true,
  directPath: true,
  staticScene: true,
  opaqueMaterials: true,
  animationActive: false,
  skinActive: false,
  morphActive: false,
  ssaoActive: false,
  shadowsActive: false,
  hizActive: false,
  clusterActive: false,
  compactActive: false,
  materialPipelinesCompatible: true,
  sourceArraysStable: true,
  selectorReady: true,
  gpuFrameAvailable: true,
});

test('imported shared GLB scene plans generation-safe level/material bindings and reports actual indirect totals', () => {
  const loaded = parseAnimatedSceneGLB(buildSharedAttributeAwareLodGlb());
  assert.equal(loaded.animations.length, 0);
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 2);
  const primitive = loaded.primitives[0]!;
  const meshInstances = loaded.scene.meshInstances;
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const targets = [180, 120, 60].filter((target) => target < input.indices.length / 3);
  const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: targets });
  assert.equal(prepared.status, 'prepared');
  assert.ok(prepared.levels.length >= 2);

  const primitiveIdentity = primitive;
  const sourceGeometryIdentity = {};
  const materialBindingIdentity = {};
  const levelBindings = prepared.levels.map((level) => ({
    geometryIdentity: level.kind === 'source' ? sourceGeometryIdentity : { level },
    indexCount: level.indices.length,
    triangleCount: level.triangleCount,
    objectSpaceErrorBound: level.objectSpaceErrorBound,
  }));
  const sceneGeneration = 4;
  const plan = planViewerInstanceLodGpuIntegration({
    sceneIdentity: loaded.scene,
    sceneGeneration,
    gate,
    draws: meshInstances.map((instance) => ({
      primitiveIdentity,
      sourceGeometryIdentity,
      instanceIdentity: instance.node,
      materialBindingIdentity,
      alphaMode: 'OPAQUE',
      visible: true,
      levels: levelBindings,
    })),
  });

  assert.equal(plan.mode, 'gpu-indirect');
  assert.equal(plan.sceneIdentity, loaded.scene);
  assert.equal(plan.sceneGeneration, sceneGeneration);
  const group = plan.primitivePlans[0]!;
  assert.equal(group.instanceCount, 2);
  assert.equal(group.indirectDraws.length, 2 * prepared.levels.length);
  for (let instanceSlot = 0; instanceSlot < 2; instanceSlot += 1) {
    for (let levelIndex = 0; levelIndex < prepared.levels.length; levelIndex += 1) {
      const descriptor = group.indirectDraws[instanceSlot * prepared.levels.length + levelIndex]!;
      const sourceDraw = plan.primitivePlans.length === 1
        ? meshInstances[instanceSlot]!
        : undefined;
      assert.equal(descriptor.instanceIdentity, sourceDraw!.node);
      assert.equal(descriptor.materialBindingIdentity, materialBindingIdentity);
      assert.equal(descriptor.geometryIdentity, levelBindings[levelIndex]!.geometryIdentity);
      assert.equal(descriptor.indexCount, prepared.levels[levelIndex]!.indices.length);
      assert.equal(descriptor.indirectByteOffset,
        (instanceSlot * prepared.levels.length + levelIndex) * 20);
    }
  }

  let dispatchCalls = 0;
  const fakeFrame = { commandsBuffer: {}, selectedLevelBuffer: {}, instanceCount: 2,
    levelCount: prepared.levels.length, releaseAfter: async () => undefined };
  const selector = {
    levels: group.levels,
    dispatch() {
      dispatchCalls += 1;
      throw new Error('previous frame outputs must be released before another dispatch');
    },
  };

  const staleScene = tryDispatchViewerInstanceLodGpuPrimitive(
    selector as never,
    plan,
    {},
    sceneGeneration,
    0,
    { instances: [{}, {}] as never, verticalFovRadians: 1, viewportHeightPixels: 600, nearPlane: 0.1, pixelTolerance: 4 },
  );
  assert.equal(staleScene.mode, 'cpu-hysteresis');
  if (staleScene.mode === 'cpu-hysteresis') assert.equal(staleScene.reason, 'stale-scene');
  const staleGeneration = tryDispatchViewerInstanceLodGpuPrimitive(
    selector as never,
    plan,
    loaded.scene,
    sceneGeneration + 1,
    0,
    { instances: [{}, {}] as never, verticalFovRadians: 1, viewportHeightPixels: 600, nearPlane: 0.1, pixelTolerance: 4 },
  );
  assert.equal(staleGeneration.mode, 'cpu-hysteresis');
  if (staleGeneration.mode === 'cpu-hysteresis') assert.equal(staleGeneration.reason, 'stale-scene');
  assert.equal(dispatchCalls, 0, 'stale plans must not reach GPU dispatch');

  const busy = tryDispatchViewerInstanceLodGpuPrimitive(
    selector as never,
    plan,
    loaded.scene,
    sceneGeneration,
    0,
    { instances: [{}, {}] as never, verticalFovRadians: 1, viewportHeightPixels: 600, nearPlane: 0.1, pixelTolerance: 4 },
  );
  assert.equal(dispatchCalls, 1);
  assert.equal(busy.mode, 'cpu-hysteresis');
  if (busy.mode === 'cpu-hysteresis') assert.equal(busy.reason, 'gpu-frame-in-flight');

  const selectedNear = 0;
  const selectedFar = Math.min(2, prepared.levels.length - 1);
  const args: Array<{ indexCount: number; instanceCount: number }> = [];
  for (const selected of [selectedNear, selectedFar]) {
    for (let levelIndex = 0; levelIndex < prepared.levels.length; levelIndex += 1) {
      args.push({
        indexCount: prepared.levels[levelIndex]!.indices.length,
        instanceCount: levelIndex === selected ? 1 : 0,
      });
    }
  }
  const actual = summarizeViewerInstanceLodGpuReadback(group, args);
  assert.equal(actual.visibleInstances, 2);
  assert.equal(actual.culledInstances, 0);
  assert.equal(actual.submittedDrawCount, 2);
  assert.equal(actual.submittedTriangleCount,
    prepared.levels[selectedNear]!.triangleCount + prepared.levels[selectedFar]!.triangleCount);
  assert.equal(actual.levelDrawCounts.get(selectedNear), 1);
  assert.equal(actual.levelDrawCounts.get(selectedFar), 1);

  const successfulSelector = {
    levels: group.levels,
    dispatch() { return fakeFrame; },
  };
  const dispatched = tryDispatchViewerInstanceLodGpuPrimitive(
    successfulSelector as never,
    plan,
    loaded.scene,
    sceneGeneration,
    0,
    { instances: [{}, {}] as never, verticalFovRadians: 1, viewportHeightPixels: 600, nearPlane: 0.1, pixelTolerance: 4 },
  );
  assert.equal(dispatched.mode, 'gpu-indirect');
  if (dispatched.mode === 'gpu-indirect') {
    assert.equal(dispatched.frame, fakeFrame);
    assert.equal(dispatched.draws.length, group.indirectDraws.length);
  }
});
