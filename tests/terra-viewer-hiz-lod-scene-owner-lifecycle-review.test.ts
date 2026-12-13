import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerHiZLodSceneOwner,
  type ViewerHiZLodSceneBuildInput,
  type ViewerHiZLodSceneFrameInput,
  type ViewerHiZLodSceneOwnerFactories,
} from '../src/terra/viewer/geometry/viewer-hiz-lod-scene-owner.ts';
import type { ViewerHiZStaticCluster } from '../src/terra/viewer/geometry/viewer-hiz-cluster-orchestrator.ts';
import type { ViewerHiZStaticDepthDraw } from '../src/terra/viewer/geometry/viewer-hiz-depth-prepass.ts';

function identity(tx = 0, ty = 0, tz = 0): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[12] = tx; matrix[13] = ty; matrix[14] = tz;
  return matrix;
}

function setup() {
  const oldUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  const oldStage = Object.getOwnPropertyDescriptor(globalThis, 'GPUShaderStage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, INDIRECT: 4, COPY_SRC: 8, UNIFORM: 16, VERTEX: 32, INDEX: 64 } });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { COMPUTE: 4 } });
  const restore = () => {
    if (oldUsage) Object.defineProperty(globalThis, 'GPUBufferUsage', oldUsage);
    else Reflect.deleteProperty(globalThis, 'GPUBufferUsage');
    if (oldStage) Object.defineProperty(globalThis, 'GPUShaderStage', oldStage);
    else Reflect.deleteProperty(globalThis, 'GPUShaderStage');
  };

  const events: string[] = [];
  let resolveFence!: () => void;
  const fence = new Promise<void>(resolve => { resolveFence = resolve; });
  const queue = { submit() { events.push('queue-submit'); }, onSubmittedWorkDone() { return fence; } };
  const lost = new Promise<GPUDeviceLostInfo>(() => undefined);
  const device = {
    queue, limits: {}, lost,
    createCommandEncoder() { return { finish() { return {} as GPUCommandBuffer; } }; },
  } as unknown as GPUDevice;
  const vertexBuffer = { size: 128, usage: 32 } as GPUBuffer;
  const indexBuffer = { size: 12, usage: 64 } as GPUBuffer;
  const model = identity(0, 0, -3);
  const input: ViewerHiZLodSceneBuildInput = {
    sceneIdentity: {},
    sceneGeneration: 1,
    width: 16,
    height: 16,
    clusters: [{
      bounds: { min: [-1, -1, -4] as const, max: [1, 1, -2] as const },
      draw: { indexCount: 6, firstIndex: 0, baseVertex: 0 },
    }] as unknown as readonly ViewerHiZStaticCluster[],
    depthDraws: [{
      visible: true, alphaMode: 'OPAQUE', doubleSided: true,
      vertexBuffer, indexBuffer, indexFormat: 'uint16', indexCount: 6, modelMatrix: model,
    } as ViewerHiZStaticDepthDraw],
    groups: [{
      primitiveIdentity: {},
      materialBindingIdentity: {},
      alphaMode: 'OPAQUE',
      levels: [{
        geometryIdentity: {},
        vertexBuffer,
        indexBuffer,
        indexFormat: 'uint16',
        indexCount: 6,
        triangleCount: 2,
        objectSpaceErrorBound: 0,
      }],
      instances: [{
        identity: {},
        worldMatrix: model,
        localSphere: { center: [0, 0, 0], radius: 1 },
        clusterIndex: 0,
      }],
    }],
    initialClipFromWorld: identity(),
    maxTotalBytes: 1024 * 1024,
  };
  const factories: ViewerHiZLodSceneOwnerFactories = {
    createSelector: async () => ({
      levels: [{ indexCount: 6, triangleCount: 2, objectSpaceErrorBound: 0 }],
      maxInstances: 1,
      commandByteLength: 20,
      dispatch() {
        return {
          commandsBuffer: {} as GPUBuffer,
          selectedLevelBuffer: {} as GPUBuffer,
          instanceCount: 1,
          levelCount: 1,
          releaseAfter(completion: Promise<void>) { return completion; },
        };
      },
      async dispose() { events.push('dispose-selector'); },
    }) as never,
    createComposer: async () => ({
      maxInstances: 1,
      maxLevels: 1,
      commandByteLength: 20,
      encode() {
        return {
          commandsBuffer: {} as GPUBuffer,
          instanceCount: 1,
          levelCount: 1,
          commandCount: 1,
          getByteOffset() { return 0; },
          releaseAfter(completion: Promise<void>) { return completion; },
        };
      },
      async dispose() { events.push('dispose-composer'); },
    }) as never,
    createChain: async () => ({
      width: 16,
      height: 16,
      frameSlotCount: 1,
      totalBytes: 64,
      depthTexture: {} as GPUTexture,
      encode() {
        return {
          slotIndex: 0,
          commandsBuffer: {} as GPUBuffer,
          projectionResults: [],
          submit() {
            events.push('chain-submit');
            queue.submit();
            return fence;
          },
          async discard() { events.push('chain-discard'); },
        };
      },
      async dispose() { events.push('dispose-chain'); },
    }) as never,
  };
  const frameInput = (recordIndirect: ViewerHiZLodSceneFrameInput['recordIndirect']): ViewerHiZLodSceneFrameInput => ({
    frameId: 1,
    viewportWidthPixels: 16,
    viewportHeightPixels: 16,
    sceneIdentity: input.sceneIdentity,
    sceneGeneration: input.sceneGeneration,
    gate: {
      enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
      animationActive: false, skinActive: false, morphActive: false, ssaoActive: false,
      shadowsActive: false, punctualLightsActive: false, clusterActive: false,
      compactActive: false, sourceBuffersStable: true,
    },
    snapshot: {
      timestampSeconds: 0,
      projectionFromView: identity(),
      viewFromWorld: identity(),
      verticalFovRadians: 1,
      viewportHeightPixels: 16,
      nearPlane: 0.1,
      pixelTolerance: 1,
    },
    depthDraws: input.depthDraws,
    recordIndirect,
    recordDirect() { events.push('direct-fallback'); },
  });
  return { restore, events, fence, resolveFence, device, input, factories, frameInput };
}

test('reentrant dispose from recordIndirect waits for frame submission fence before destroying resources', async () => {
  const env = setup();
  let owner: Awaited<ReturnType<typeof createViewerHiZLodSceneOwner>> | undefined;
  let disposal: Promise<void> | undefined;
  let settled = false;
  try {
    owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const frame = await owner.renderFrame(env.frameInput(() => {
      disposal = owner!.dispose();
      void disposal.then(() => { settled = true; });
    }));
    assert.equal(frame.mode, 'gpu-indirect');
    assert.ok(disposal, 'the reentrant dispose call should have returned its cleanup promise');
    assert.ok(env.events.includes('chain-submit'), 'the current frame should still be submitted');
    assert.ok(env.events.includes('queue-submit'));
    assert.equal(env.events.some(event => event.startsWith('dispose-')), false,
      'owned frame resources must remain alive until queue completion');
    await Promise.resolve();
    assert.equal(settled, false, 'dispose must stay pending while the submitted frame uses the resources');
    env.resolveFence();
    if (frame.mode === 'gpu-indirect') await frame.completion;
    await disposal;
    assert.equal(settled, true);
    const submitPosition = env.events.indexOf('chain-submit');
    const firstDisposePosition = env.events.findIndex(event => event.startsWith('dispose-'));
    assert.ok(submitPosition >= 0 && firstDisposePosition > submitPosition);
    assert.deepEqual(env.events.filter(event => event.startsWith('dispose-')).sort(),
      ['dispose-chain', 'dispose-composer', 'dispose-selector']);
  } finally {
    env.resolveFence();
    if (owner) await owner.dispose();
    env.restore();
  }
});

test('scene owner snapshots caller geometry and sphere metadata before async resource setup', async () => {
  const env = setup();
  let signalStarted!: () => void;
  const started = new Promise<void>(resolve => { signalStarted = resolve; });
  let resume!: () => void;
  const setupBarrier = new Promise<void>(resolve => { resume = resolve; });
  let owner: Awaited<ReturnType<typeof createViewerHiZLodSceneOwner>> | undefined;
  try {
    const createSelector = env.factories.createSelector;
    const factories = {
      ...env.factories,
      async createSelector(...args: unknown[]) {
        signalStarted();
        await setupBarrier;
        return (createSelector as unknown as (...values: unknown[]) => Promise<unknown>)(...args);
      },
    } as unknown as ViewerHiZLodSceneOwnerFactories;
    const candidate = createViewerHiZLodSceneOwner(env.device, env.input, factories);
    await started;

    const mutableGroup = env.input.groups[0] as unknown as {
      levels: Array<{ indexCount: number; triangleCount: number; objectSpaceErrorBound: number }>;
      instances: Array<{ localSphere: { center: ArrayLike<number>; radius: number } }>;
    };
    mutableGroup.levels[0]!.indexCount = 3;
    mutableGroup.levels[0]!.triangleCount = 1;
    mutableGroup.levels[0]!.objectSpaceErrorBound = 0.25;
    mutableGroup.instances[0]!.localSphere.radius = 99;
    resume();

    owner = await candidate;
    let outputIndexCount = -1;
    let outputSphereRadius = -1;
    const result = await owner.renderFrame(env.frameInput((_encoder, groups, snapshot) => {
      outputIndexCount = groups[0]!.levels[0]!.indexCount;
      outputSphereRadius = snapshot.selectorInput.instances[0]!.localSphere.radius;
    }));
    assert.equal(result.mode, 'gpu-indirect');
    assert.equal(outputIndexCount, 6, 'published draw metadata must match selector setup snapshot');
    assert.equal(outputSphereRadius, 1, 'screen-space selector must use the sphere captured at setup');
    if (result.mode === 'gpu-indirect') {
      env.resolveFence();
      await result.completion;
    }
  } finally {
    resume();
    env.resolveFence();
    if (owner) await owner.dispose();
    env.restore();
  }
});
