import assert from 'node:assert/strict';
import test from 'node:test';
import {
  planViewerInstanceLodGpuIntegration,
  summarizeViewerInstanceLodGpuReadback,
  tryDispatchViewerInstanceLodGpuPrimitive,
  type ViewerInstanceLodGpuIntegrationDraw,
  type ViewerInstanceLodGpuIntegrationInput,
  type ViewerInstanceLodGpuIntegrationGate,
} from '../src/terra/viewer/geometry/viewer-instance-lod-gpu-integration-plan.ts';

const opaqueGate: ViewerInstanceLodGpuIntegrationGate = Object.freeze({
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

function levels(prefix: string) {
  return [
    { geometryIdentity: { id: prefix + '-l0' }, indexCount: 300, triangleCount: 100, objectSpaceErrorBound: 0 },
    { geometryIdentity: { id: prefix + '-l1' }, indexCount: 120, triangleCount: 40, objectSpaceErrorBound: 0.35 },
    { geometryIdentity: { id: prefix + '-l2' }, indexCount: 30, triangleCount: 10, objectSpaceErrorBound: 1.2 },
  ] as const;
}

function draw(primitiveIdentity: object, instanceIdentity: object, lodLevels = levels('shared'), overrides: Partial<ViewerInstanceLodGpuIntegrationDraw> = {}): ViewerInstanceLodGpuIntegrationDraw {
  return {
    primitiveIdentity,
    sourceGeometryIdentity: lodLevels[0]!.geometryIdentity,
    instanceIdentity,
    materialBindingIdentity: {},
    alphaMode: 'OPAQUE',
    visible: true,
    levels: lodLevels,
    ...overrides,
  };
}

const defaultSceneIdentity = {};
function planWithDefaultScene(
  input: Omit<ViewerInstanceLodGpuIntegrationInput, 'sceneIdentity' | 'sceneGeneration'>,
  sceneIdentity: object = defaultSceneIdentity,
  sceneGeneration = 1,
) {
  return planViewerInstanceLodGpuIntegration({ ...input, sceneIdentity, sceneGeneration });
}

test('plans one indirect command per current visible instance and matching geometry level', () => {
  const primitiveA = {};
  const primitiveB = {};
  const levelsA = levels('a');
  const levelsB = levels('b');
  const materialOne = {};
  const materialTwo = {};
  const plan = planWithDefaultScene({
    gate: opaqueGate,
    draws: [
      draw(primitiveA, {}, levelsA, { materialBindingIdentity: materialOne }),
      draw(primitiveA, {}, levelsA, { materialBindingIdentity: materialTwo }),
      draw(primitiveB, {}, levelsB),
      draw(primitiveB, {}, levelsB, { visible: false }),
    ],
  });
  assert.equal(plan.mode, 'gpu-indirect');
  assert.equal(plan.pickingGeometry, 'source-bvh');
  assert.equal(plan.primitivePlans.length, 2, 'only the invisible instance is omitted from selector dispatch');
  const group = plan.primitivePlans[0]!;
  assert.equal(group.instanceCount, 2);
  assert.equal(group.indirectDraws.length, 6);
  assert.deepEqual(group.indirectDraws.map((command) => command.indirectByteOffset), [0, 20, 40, 60, 80, 100]);
  assert.equal(group.indirectDraws[0]!.geometryIdentity, levelsA[0].geometryIdentity);
  assert.equal(group.indirectDraws[1]!.geometryIdentity, levelsA[1].geometryIdentity);
  assert.equal(group.indirectDraws[0]!.materialBindingIdentity, materialOne);
  assert.equal(group.indirectDraws[1]!.materialBindingIdentity, materialOne);
  assert.equal(group.indirectDraws[3]!.materialBindingIdentity, materialTwo);
  assert.equal(plan.primitivePlans[1]!.instanceCount, 1);
  assert.deepEqual(plan.counters, {
    visibleDrawInstances: 3,
    primitiveGroups: 2,
    indirectCommandsPerFrame: 9,
    allLevelsTriangleUpperBound: 450,
    selectedTriangleCount: null,
    selectedTriangleCountState: 'gpu-readback-pending',
  });
  assert.equal(group.levels[2]!.objectSpaceErrorBound, 1.2);
});

test('fail-closed gates keep the current CPU/hysteresis path and expose the blocking reason', () => {
  const drawList = [draw({}, {})];
  const blockers: Array<[keyof ViewerInstanceLodGpuIntegrationGate, boolean, string]> = [
    ['enabled', false, 'disabled'],
    ['directPath', false, 'not-direct-path'],
    ['staticScene', false, 'not-static-opaque'],
    ['opaqueMaterials', false, 'not-static-opaque'],
    ['animationActive', true, 'animation-active'],
    ['skinActive', true, 'skin-active'],
    ['morphActive', true, 'morph-active'],
    ['ssaoActive', true, 'ssao-active'],
    ['shadowsActive', true, 'shadows-active'],
    ['hizActive', true, 'hiz-active'],
    ['clusterActive', true, 'cluster-active'],
    ['compactActive', true, 'compact-active'],
    ['materialPipelinesCompatible', false, 'incompatible-material-pipeline'],
    ['sourceArraysStable', false, 'unstable-source'],
    ['selectorReady', false, 'selector-unavailable'],
    ['gpuFrameAvailable', false, 'gpu-frame-in-flight'],
  ];
  for (const [key, value, reason] of blockers) {
    const gate = { ...opaqueGate, [key]: value } as ViewerInstanceLodGpuIntegrationGate;
    const plan = planWithDefaultScene({ gate, draws: drawList });
    assert.equal(plan.mode, 'cpu-hysteresis', key);
    assert.equal(plan.reason, reason, key);
    assert.equal(plan.counters.selectedTriangleCountState, 'cpu-hysteresis');
    assert.deepEqual(plan.primitivePlans, []);
  }
});

test('unsupported draw/material/level mappings never produce indirect plans', () => {
  const primitive = {};
  const base = draw(primitive, {});
  const repeatedInstance = {};
  const repeatedLevels = levels('duplicate-instance');
  const sameGeometryDifferentError = repeatedLevels.map((level, index) => ({
    ...level,
    geometryIdentity: repeatedLevels[index]!.geometryIdentity,
    objectSpaceErrorBound: index === 1 ? level.objectSpaceErrorBound + 0.01 : level.objectSpaceErrorBound,
  }));
  const cases: Array<[readonly ViewerInstanceLodGpuIntegrationDraw[], string]> = [
    [[{ ...base, alphaMode: 'MASK' }], 'not-static-opaque'],
    [[{ ...base, levels: [base.levels[0]!, base.levels[2]!, base.levels[1]!] }], 'invalid-draw-mapping'],
    [[draw(primitive, {}, levels('other')) , draw(primitive, {}, levels('third'))], 'invalid-draw-mapping'],
    [[draw(primitive, {}, repeatedLevels), draw(primitive, {}, sameGeometryDifferentError)], 'invalid-draw-mapping'],
    [[{ ...base, sourceGeometryIdentity: {} }], 'invalid-draw-mapping'],
    [[draw(primitive, repeatedInstance, repeatedLevels), draw(primitive, repeatedInstance, repeatedLevels)], 'invalid-draw-mapping'],
    [[{ ...base, levels: [] }], 'level-limit'],
  ];
  for (const [draws, reason] of cases) {
    const plan = planWithDefaultScene({ gate: opaqueGate, draws });
    assert.equal(plan.mode, 'cpu-hysteresis');
    assert.equal(plan.reason, reason);
  }
});

test('scene byte cap is checked before publishing any partial primitive plan', () => {
  const plan = planWithDefaultScene({
    gate: opaqueGate,
    draws: [draw({}, {}), draw({}, {})],
    maxSceneBytes: 1,
  });
  assert.equal(plan.mode, 'cpu-hysteresis');
  assert.equal(plan.reason, 'buffer-budget');
  assert.deepEqual(plan.primitivePlans, []);
});

test('dispatch seam falls back synchronously when a selector frame is still in flight', () => {
  const primitive = {};
  const preparedLevels = levels('busy');
  const plan = planWithDefaultScene({
    gate: opaqueGate,
    draws: [draw(primitive, {}, preparedLevels)],
  });
  let dispatchCalls = 0;
  const fakeFrame = { commandsBuffer: {}, selectedLevelBuffer: {}, instanceCount: 1, levelCount: 3,
    releaseAfter: async () => undefined };
  const selector = {
    levels: plan.primitivePlans[0]!.levels,
    dispatch() {
      dispatchCalls += 1;
      throw new Error('previous frame outputs must be released before another dispatch');
    },
    dispose: async () => undefined,
  };
  const decision = tryDispatchViewerInstanceLodGpuPrimitive(
    selector as never,
    plan,
    defaultSceneIdentity,
    1,
    0,
    { instances: [{} as never], verticalFovRadians: 1, viewportHeightPixels: 100, nearPlane: 0.1, pixelTolerance: 4 },
  );
  assert.equal(dispatchCalls, 1);
  assert.equal(decision.mode, 'cpu-hysteresis');
  if (decision.mode === 'cpu-hysteresis') assert.equal(decision.reason, 'gpu-frame-in-flight');

  const successSelector = {
    ...selector,
    dispatch() { return fakeFrame; },
  };
  const success = tryDispatchViewerInstanceLodGpuPrimitive(
    successSelector as never,
    plan,
    defaultSceneIdentity,
    1,
    0,
    { instances: [{} as never], verticalFovRadians: 1, viewportHeightPixels: 100, nearPlane: 0.1, pixelTolerance: 4 },
  );
  assert.equal(success.mode, 'gpu-indirect');
  if (success.mode === 'gpu-indirect') {
    assert.equal(success.draws.length, 3);
    assert.equal(success.frame.commandsBuffer, fakeFrame.commandsBuffer);
  }
});

test('asynchronous readback summary reports exact submitted triangles and rejects malformed one-hot args', () => {
  const primitive = {};
  const lods = levels('counter');
  const plan = planWithDefaultScene({
    gate: opaqueGate,
    draws: [draw(primitive, {}, lods), draw(primitive, {}, lods)],
  });
  const group = plan.primitivePlans[0]!;
  const summary = summarizeViewerInstanceLodGpuReadback(group, [
    { indexCount: 300, instanceCount: 0 },
    { indexCount: 120, instanceCount: 1 },
    { indexCount: 30, instanceCount: 0 },
    { indexCount: 300, instanceCount: 0 },
    { indexCount: 120, instanceCount: 0 },
    { indexCount: 30, instanceCount: 0 },
  ]);
  assert.equal(summary.visibleInstances, 1);
  assert.equal(summary.culledInstances, 1);
  assert.equal(summary.submittedDrawCount, 1);
  assert.equal(summary.submittedTriangleCount, 40);
  assert.equal(summary.levelDrawCounts.get(1), 1);
  assert.throws(() => summarizeViewerInstanceLodGpuReadback(group, [
    { indexCount: 300, instanceCount: 1 },
    { indexCount: 120, instanceCount: 1 },
    { indexCount: 30, instanceCount: 0 },
    { indexCount: 300, instanceCount: 0 },
    { indexCount: 120, instanceCount: 0 },
    { indexCount: 30, instanceCount: 0 },
  ]), /multiple LOD levels/);
  assert.throws(() => summarizeViewerInstanceLodGpuReadback(group, [
    { indexCount: 299, instanceCount: 0 },
    { indexCount: 120, instanceCount: 0 },
    { indexCount: 30, instanceCount: 0 },
    { indexCount: 300, instanceCount: 0 },
    { indexCount: 120, instanceCount: 0 },
    { indexCount: 30, instanceCount: 0 },
  ]), /malformed command/);
});
