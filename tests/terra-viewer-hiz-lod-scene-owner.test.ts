import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerHiZLodSceneOwner,
  type ViewerHiZLodSceneBuildInput,
  type ViewerHiZLodSceneFrameInput,
  type ViewerHiZLodSceneOwnerFactories,
} from '../src/terra/viewer/geometry/viewer-hiz-lod-scene-owner.ts';
import type { ViewerHiZStaticCluster } from '../src/terra/viewer/geometry/viewer-hiz-cluster-orchestrator.ts';
import { transformViewerHiZGltfLocalBounds } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { planViewerHiZDepthPrepass, type ViewerHiZStaticDepthDraw } from '../src/terra/viewer/geometry/viewer-hiz-depth-prepass.ts';

function identity(tx = 0, ty = 0, tz = 0): Float32Array {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  m[12] = tx; m[13] = ty; m[14] = tz;
  return m;
}
function installGpuConstants(): () => void {
  const oldUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  const oldStage = Object.getOwnPropertyDescriptor(globalThis, 'GPUShaderStage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, INDIRECT: 4, COPY_SRC: 8, UNIFORM: 16, VERTEX: 32, INDEX: 64 } });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { COMPUTE: 4 } });
  return () => {
    if (oldUsage) Object.defineProperty(globalThis, 'GPUBufferUsage', oldUsage);
    else Reflect.deleteProperty(globalThis, 'GPUBufferUsage');
    if (oldStage) Object.defineProperty(globalThis, 'GPUShaderStage', oldStage);
    else Reflect.deleteProperty(globalThis, 'GPUShaderStage');
  };
}
function setup() {
  const sceneIdentity = {};
  const materials = [{}, {}];
  const primitives = [{}, {}];
  const worlds = [identity(-1, 0, -4), identity(1, 0, -5)];
  const buffers = worlds.map(() => ({
    vertex: { size: 4096, usage: 32 } as GPUBuffer,
    index: { size: 1024, usage: 64 } as GPUBuffer,
  }));
  const instances = worlds.map((worldMatrix, clusterIndex) => Object.freeze({
    identity: {}, worldMatrix, localSphere: Object.freeze({ center: [0, 0, 0] as const, radius: 1 }), clusterIndex,
  }));
  const groups = worlds.map((_, index) => Object.freeze({
    primitiveIdentity: primitives[index]!,
    materialBindingIdentity: materials[index]!,
    alphaMode: 'OPAQUE' as const,
    levels: Object.freeze([
      Object.freeze({ geometryIdentity: {}, vertexBuffer: buffers[index]!.vertex, indexBuffer: buffers[index]!.index,
        indexFormat: 'uint16' as const, indexCount: 12, triangleCount: 4, objectSpaceErrorBound: 0 }),
      Object.freeze({ geometryIdentity: {}, vertexBuffer: buffers[index]!.vertex, indexBuffer: buffers[index]!.index,
        indexFormat: 'uint16' as const, indexCount: 6, triangleCount: 2, objectSpaceErrorBound: 0.2 }),
    ]),
    instances: Object.freeze([instances[index]!]),
  }));
  const depthDraws: ViewerHiZStaticDepthDraw[] = worlds.map((modelMatrix, index) => ({
    visible: true, alphaMode: 'OPAQUE', doubleSided: true,
    vertexBuffer: buffers[index]!.vertex, indexBuffer: buffers[index]!.index,
    indexFormat: 'uint16', indexCount: 12, modelMatrix,
  }));
  const input: ViewerHiZLodSceneBuildInput = {
    sceneIdentity, sceneGeneration: 7, width: 64, height: 64,
    clusters: Object.freeze([0, 1].map(() => Object.freeze({
      bounds: Object.freeze({ min: [-2, -2, -6] as const, max: [2, 2, -3] as const }),
      draw: Object.freeze({ indexCount: 12, firstIndex: 0, baseVertex: 0 }),
    }))) as readonly ViewerHiZStaticCluster[],
    depthDraws: Object.freeze(depthDraws), groups: Object.freeze(groups),
    initialClipFromWorld: identity(), maxTotalBytes: 1024 * 1024,
  };
  let resolveFrame!: () => void;
  const frameFence = new Promise<void>(resolve => { resolveFrame = resolve; });
  const hizBuffer = { size: 40, usage: 1 } as GPUBuffer;
  const dispatched: unknown[] = [];
  const offsets: number[] = [];
  const depthDrawsEncoded: ViewerHiZStaticDepthDraw[][] = [];
  const chainOptions: Array<{ maxDrawCount?: number; maxTotalDepthBytes?: number; maxTotalChainBytes?: number }> = [];
  const composedSelectorBuffers: GPUBuffer[] = [];
  const disposed: string[] = [];
  const indirectCalls: Array<{ groups: readonly any[]; snapshot: any }> = [];
  const directCalls: GPUCommandEncoder[] = [];
  let lastHizEncoder: GPUCommandEncoder | undefined;
  const queue = {
    submit() { /* fake direct submit */ },
    onSubmittedWorkDone() { return Promise.resolve(); },
  };
  let loseDevice!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { loseDevice = resolve; });
  const device = {
    queue, limits: {}, lost,
    createCommandEncoder() { return { finish() { return {} as GPUCommandBuffer; } } as unknown as GPUCommandEncoder; },
  } as unknown as GPUDevice;
  const factories = {
    createSelector: async (_device: GPUDevice, levels: readonly any[]) => ({
      levels, maxInstances: 1, commandByteLength: levels.length * 20,
      dispatch(frame: unknown) {
        dispatched.push(frame);
        return { commandsBuffer: { size: levels.length * 20, usage: 1 } as GPUBuffer,
          selectedLevelBuffer: {} as GPUBuffer, instanceCount: 1, levelCount: levels.length,
          releaseAfter: async () => undefined };
      },
      async dispose() { disposed.push('selector'); },
    }),
    createComposer: async (_device: GPUDevice, options: { maxLevels: number }) => ({
      maxInstances: 1, maxLevels: options.maxLevels, commandByteLength: options.maxLevels * 20,
      encode(_encoder: GPUCommandEncoder, selector: { commandsBuffer: GPUBuffer }, _hiz: GPUBuffer, count: number, first = 0) {
        composedSelectorBuffers.push(selector.commandsBuffer);
        assert.equal(count, 2);
        offsets.push(first);
        return { commandsBuffer: { size: 40, usage: 4 | 8 } as GPUBuffer,
          instanceCount: 1, levelCount: options.maxLevels, commandCount: options.maxLevels,
          getByteOffset(i: number, level: number) { return (i * options.maxLevels + level) * 20; },
          releaseAfter: async () => undefined };
      },
      async dispose() { disposed.push('composer'); },
    }),
    createChain: async (_device: GPUDevice, _clusters: readonly ViewerHiZStaticCluster[], _clip: ArrayLike<number>,
      opts: { width: number; height: number; maxDrawCount?: number; maxTotalDepthBytes?: number; maxTotalChainBytes?: number }) => {
      chainOptions.push(opts);
      return {
      width: opts.width, height: opts.height, frameSlotCount: 2, totalBytes: 1024, depthTexture: {} as GPUTexture,
      encode(encoder: GPUCommandEncoder, clip: ArrayLike<number>, draws: readonly ViewerHiZStaticDepthDraw[]) {
        lastHizEncoder = encoder;
        depthDrawsEncoded.push([...draws]);
        assert.equal(clip.length, 16);
        return { slotIndex: 0, commandsBuffer: hizBuffer, projectionResults: [],
          submit() { return frameFence; }, async discard() { disposed.push('discard-frame'); } };
      },
      async dispose() { disposed.push('chain'); },
      };
    },
  } as unknown as ViewerHiZLodSceneOwnerFactories;
  const frameInput = (frameId: number, patch: Partial<ViewerHiZLodSceneFrameInput> = {}): ViewerHiZLodSceneFrameInput => ({
    frameId, viewportWidthPixels: 64, viewportHeightPixels: 64, sceneIdentity, sceneGeneration: 7,
    gate: { enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
      animationActive: false, skinActive: false, morphActive: false, ssaoActive: false, shadowsActive: false,
      punctualLightsActive: false, clusterActive: false, compactActive: false, sourceBuffersStable: true },
    snapshot: { timestampSeconds: frameId / 60, projectionFromView: identity(), viewFromWorld: identity(),
      verticalFovRadians: 1, viewportHeightPixels: 64, nearPlane: 0.1, pixelTolerance: 2 },
    depthDraws: input.depthDraws,
    recordIndirect(_encoder, drawGroups, snapshot) { indirectCalls.push({ groups: drawGroups, snapshot }); },
    recordDirect(encoder) { directCalls.push(encoder); },
    ...patch,
  });
  return { input, device, factories, frameInput, resolveFrame, loseDevice, dispatched, offsets, depthDrawsEncoded, chainOptions, composedSelectorBuffers, disposed, indirectCalls, directCalls, materials,
    get lastHizEncoder() { return lastHizEncoder; } };
}

test('bounded punctual lights require an explicit standalone color and fallback contract', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const gate = { ...env.frameInput(1).gate, punctualLightsActive: true };
    const blocked = await owner.renderFrame(env.frameInput(1, { gate }));
    assert.equal(blocked.mode, 'direct-fallback');
    if (blocked.mode === 'direct-fallback') assert.equal(blocked.reason, 'punctual-lights-active');
    const allowed = await owner.renderFrame(env.frameInput(2, { gate, boundedPunctualLights: true }));
    assert.equal(allowed.mode, 'gpu-indirect');
    env.resolveFrame();
    if (allowed.mode === 'gpu-indirect') await allowed.completion;
    let shadowDepth = 0, shadowedFallback = 0;
    const shadow = { encodeDepth() { shadowDepth++; }, recordShadowedDirect() { shadowedFallback++; } };
    const previousDirect = env.directCalls.length;
    const combined = await owner.renderFrame(env.frameInput(3, { gate: { ...gate, shadowsActive: true }, boundedPunctualLights: true, sourceShadow: shadow }));
    assert.equal(combined.mode, 'direct-fallback');
    if (combined.mode === 'direct-fallback') assert.equal(combined.reason, 'punctual-lights-active');
    assert.equal(shadowDepth, 0, 'conflicting light contract does not record an indirect shadow frame');
    assert.equal(shadowedFallback, 1, 'late fallback keeps the supplied shadowed source callback');
    assert.equal(env.directCalls.length, previousDirect, 'late fallback never substitutes the unshadowed callback');
    const shadowOnly = await owner.renderFrame(env.frameInput(4, {
      gate: { ...gate, shadowsActive: true, punctualLightsActive: false }, sourceShadow: shadow,
    }));
    assert.equal(shadowOnly.mode, 'gpu-indirect');
    assert.equal(shadowDepth, 1, 'explicit directional shadow is recorded when scene-light flag is absent');
    if (shadowOnly.mode === 'gpu-indirect') await shadowOnly.completion;
    await owner.dispose();
  } finally { restore(); }
});

test('owner validates and budgets UV1 buffers for every source and reduced level', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const uv = { size: 512, usage: GPUBufferUsage.VERTEX } as GPUBuffer;
    const groups = env.input.groups.map(group => ({ ...group, usesUv1: true,
      levels: group.levels.map(level => ({ ...level, uv1VertexBuffer: uv, uv1VertexCount: 64 })) }));
    const owner = await createViewerHiZLodSceneOwner(env.device, { ...env.input, groups }, env.factories);
    await owner.dispose();
    for (const invalid of [
      { size: 504, usage: GPUBufferUsage.VERTEX }, { size: 512, usage: 0 },
    ]) {
      const bad = groups.map((group, index) => index === 0 ? { ...group,
        levels: group.levels.map(level => ({ ...level, uv1VertexBuffer: invalid as GPUBuffer })) } : group);
      await assert.rejects(createViewerHiZLodSceneOwner(env.device, { ...env.input, groups: bad }, env.factories), /UV1/);
    }
    const missing = groups.map((group, index) => index === 0 ? { ...group,
      levels: group.levels.map(level => ({ ...level, uv1VertexCount: 63 })) } : group);
    await assert.rejects(createViewerHiZLodSceneOwner(env.device, { ...env.input, groups: missing }, env.factories), /UV1/);
    const huge = { size: 2 * 1024 * 1024, usage: GPUBufferUsage.VERTEX } as GPUBuffer;
    const overBudget = groups.map(group => ({ ...group, levels: group.levels.map(level => ({ ...level, uv1VertexBuffer: huge })) }));
    await assert.rejects(createViewerHiZLodSceneOwner(env.device, { ...env.input, groups: overBudget }, env.factories), /budget/);
  } finally { restore(); }
});

test('owner accepts bounded 2049-instance groups and rejects insufficient budget', async () => {
  const restore = installGpuConstants();
  try {
    const env = setup();
    const count = 2049;
    const template = env.input.groups[0]!;
    const instances = Array.from({ length: count }, (_, index) => ({
      ...template.instances[0]!, identity: {}, clusterIndex: index,
    }));
    const input = {
      ...env.input, maxTotalBytes: 32 * 1024 * 1024,
      groups: [{ ...template, instances }],
      clusters: Array.from({ length: count }, () => env.input.clusters[0]!),
      depthDraws: Array.from({ length: count }, () => env.input.depthDraws[0]!),
    };
    await assert.rejects(createViewerHiZLodSceneOwner(env.device, { ...input, maxTotalBytes: 1 }, env.factories), /budget/);
    const owner = await createViewerHiZLodSceneOwner(env.device, input, env.factories);
    assert.equal(env.chainOptions[0]!.maxDrawCount, count);
    await owner.dispose();
  } finally { restore(); }
});

test('depth prepass sizes its budget to actual instance count instead of the generic 16k cap', async () => {
  assert.throws(() => planViewerHiZDepthPrepass(3840, 2160), /exceed maxTotalBytes/);
  const actual = planViewerHiZDepthPrepass(3840, 2160, { maxDrawCount: 2 });
  assert.equal(actual.maxDrawCount, 2);
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    assert.equal(env.chainOptions[0]!.maxDrawCount, 2);
    assert.equal(env.chainOptions[0]!.maxTotalDepthBytes, env.chainOptions[0]!.maxTotalChainBytes);
    await owner.dispose();
    const bounded = await createViewerHiZLodSceneOwner(env.device, {
      ...env.input, chainOptions: { maxDrawCount: 10, maxTotalDepthBytes: 12_345 },
    }, env.factories);
    assert.equal(env.chainOptions[1]!.maxDrawCount, 2);
    assert.equal(env.chainOptions[1]!.maxTotalDepthBytes, 12_345);
    await bounded.dispose();
    let allocations = 0;
    await assert.rejects(createViewerHiZLodSceneOwner(env.device, {
      ...env.input, chainOptions: { maxDrawCount: 1 },
    }, { ...env.factories, createSelector: async (...args) => {
      allocations += 1;
      return env.factories.createSelector(...args);
    } }), /maxDrawCount cannot fit/);
    assert.equal(allocations, 0);
  } finally { restore(); }
});

test('owns one atomic scene candidate and maps same Float32 snapshot to per-material group offsets', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    assert.equal(owner.groupCount, 2);
    assert.equal(owner.instanceCount, 2);
    assert.equal(owner.totalBytes, 11752);
    const frame = await owner.renderFrame(env.frameInput(10));
    assert.equal(frame.mode, 'gpu-indirect');
    if (frame.mode !== 'gpu-indirect') return;
    assert.deepEqual(env.offsets, [0, 1]);
    assert.equal(env.dispatched.length, 2);
    assert.deepEqual(env.depthDrawsEncoded, [[]]);
    assert.equal(env.indirectCalls[0]!.groups[0]!.materialBindingIdentity, env.materials[0]);
    assert.equal(env.indirectCalls[0]!.groups[1]!.materialBindingIdentity, env.materials[1]);
    assert.equal(env.indirectCalls[0]!.groups[1]!.getByteOffset(0, 1), 20);
    assert.equal(frame.snapshot.worldMatrices[0]![12], -1);
    assert.equal(frame.snapshot.worldMatrices[1]![12], 1);
    assert.equal(frame.snapshot.clipFromWorld[0], 1);
    assert.equal(owner.diagnostics().state, 'pending');
    const readback = (activeLevel: number): ArrayBuffer => {
      const bytes = new ArrayBuffer(40);
      const view = new DataView(bytes);
      for (let level = 0; level < 2; level += 1) {
        const offset = level * 20;
        view.setUint32(offset, level === 0 ? 12 : 6, true);
        view.setUint32(offset + 4, activeLevel === level ? 1 : 0, true);
        view.setUint32(offset + 8, 0, true);
        view.setInt32(offset + 12, 0, true);
        view.setUint32(offset + 16, 0, true);
      }
      return bytes;
    };
    assert.equal(owner.publishReadback(9, 7, [readback(0), readback(0)]).state, 'stale');
    env.resolveFrame();
    await frame.completion;
    const newerFrame = await owner.renderFrame(env.frameInput(11));
    assert.equal(newerFrame.mode, 'gpu-indirect');
    if (newerFrame.mode === 'gpu-indirect') await newerFrame.completion;
    // A delayed capture remains valid after newer GPU work was submitted.
    const current = owner.publishReadback(10, 7, [readback(0), readback(1)]);
    assert.equal(current.state, 'available');
    assert.equal(current.submittedTriangleInstances, 6);
    assert.equal(current.visibleInstanceCount, 2);
    assert.deepEqual(current.visibleInstancesByLevel, [1, 1]);
    assert.ok(Object.isFrozen(current.visibleInstancesByLevel));
    assert.equal(owner.publishReadback(11, 7, [readback(1), readback(1)]).state, 'available');
    assert.equal(owner.publishReadback(10, 7, [readback(0), readback(1)]).state, 'stale');
    await owner.dispose();
    assert.equal(env.disposed.length, 5);
  } finally { restore(); }
});

test('selected-depth requests fail open and preserve same-frame LOD composition', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const frame = await owner.renderFrame(env.frameInput(1, { selectedLodDepthClipFromWorld: identity() }));
    assert.equal(frame.mode, 'gpu-indirect');
    if (frame.mode !== 'gpu-indirect') return;
    assert.equal(frame.occluderDepthMode, 'disabled');
    assert.deepEqual(env.depthDrawsEncoded[0], []);
    assert.equal(env.dispatched.length, 2, 'LOD selectors still dispatch');
    env.resolveFrame();
    await frame.completion;
    const mismatch = await owner.renderFrame(env.frameInput(2, { selectedLodDepthClipFromWorld: identity(1) }));
    assert.equal(mismatch.mode, 'gpu-indirect');
    if (mismatch.mode === 'gpu-indirect') {
      assert.equal(mismatch.occluderDepthMode, 'disabled');
      assert.deepEqual(env.depthDrawsEncoded[1], []);
      await mismatch.completion;
    }
    await owner.dispose();
  } finally { restore(); }
});

test('shared primitive instances retain selector dispatch while depth is disabled', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const first = env.input.groups[0]!;
    const second = env.input.groups[1]!;
    const group = { ...first, instances: [first.instances[0]!, second.instances[0]!] };
    const depthDraws = [
      env.input.depthDraws[0]!,
      { ...env.input.depthDraws[1]!, vertexBuffer: first.levels[0]!.vertexBuffer,
        indexBuffer: first.levels[0]!.indexBuffer },
    ];
    const input = { ...env.input, groups: [group], depthDraws };
    const owner = await createViewerHiZLodSceneOwner(env.device, input, env.factories);
    const frame = await owner.renderFrame(env.frameInput(1, { depthDraws, selectedLodDepthClipFromWorld: identity() }));
    assert.equal(frame.mode, 'gpu-indirect');
    assert.deepEqual(env.depthDrawsEncoded[0], []);
    assert.equal(env.dispatched.length, 1, 'shared group still dispatches its selector');
    env.resolveFrame();
    if (frame.mode === 'gpu-indirect') await frame.completion;
    await owner.dispose();
  } finally { restore(); }
});

test('mixed source-only and reduced groups fail open while LOD selection continues', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const first = env.input.groups[0]!;
    const cancellation = identity();
    cancellation[0] = 1e8; cancellation[4] = 1; cancellation[8] = -1e8;
    const bounds = transformViewerHiZGltfLocalBounds(cancellation, { min: [1, 1, 1], max: [1, 1, 1] })!;
    const possibleGpuX = Math.fround(Math.fround(Math.fround(1e8) + 1) - 1e8);
    assert.equal(possibleGpuX, 0);
    assert.ok(bounds.min[0] > possibleGpuX, 'f64 AABB does not enclose this allowed f32 evaluation');
    const second = env.input.groups[1]!;
    const groups = [{ ...first, levels: first.levels.slice(0, 1) },
      { ...second, instances: [{ ...second.instances[0]!, worldMatrix: cancellation }] }];
    const depthDraws = [env.input.depthDraws[0]!, { ...env.input.depthDraws[1]!, modelMatrix: cancellation }];
    const owner = await createViewerHiZLodSceneOwner(env.device, { ...env.input, groups, depthDraws }, env.factories);
    const frame = await owner.renderFrame(env.frameInput(1, { depthDraws }));
    assert.equal(frame.mode, 'gpu-indirect');
    assert.deepEqual(env.depthDrawsEncoded[0], []);
    if (frame.mode === 'gpu-indirect') assert.equal(frame.occluderDepthMode, 'disabled');
    assert.equal(env.dispatched.length, 2);
    env.resolveFrame();
    if (frame.mode === 'gpu-indirect') await frame.completion;
    const mismatch = await owner.renderFrame(env.frameInput(2, { depthDraws, selectedLodDepthClipFromWorld: identity(1) }));
    if (mismatch.mode === 'gpu-indirect') {
      assert.equal(mismatch.occluderDepthMode, 'disabled');
      assert.deepEqual(env.depthDrawsEncoded[1], []);
      await mismatch.completion;
    } else assert.fail('matrix mismatch should conservatively disable depth occluders');
    await owner.dispose();
  } finally { restore(); }
});

test('incompatible modes, resize and changed transforms take direct fallback without GPU dispatch', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    await assert.rejects(owner.renderFrame(env.frameInput(1, { gate: { ...env.frameInput(1).gate, shadowsActive: true } })), /shadow.*contract/);
    assert.equal(env.directCalls.length, 0, 'missing shadow contract must never submit an unshadowed direct fallback');
    const resized = await owner.renderFrame(env.frameInput(2, { viewportWidthPixels: 128 }));
    assert.equal(resized.mode, 'direct-fallback');
    if (resized.mode === 'direct-fallback') assert.equal(resized.reason, 'changed-viewport');
    const changed = await owner.renderFrame(env.frameInput(3, {
      depthDraws: [env.input.depthDraws[0]!, { ...env.input.depthDraws[1]!, modelMatrix: identity(99, 0, -5) }],
    }));
    assert.equal(changed.mode, 'direct-fallback');
    if (changed.mode === 'direct-fallback') assert.equal(changed.reason, 'changed-instance-transform');
    assert.equal(env.dispatched.length, 0);
    assert.equal(env.directCalls.length, 2);
    await owner.dispose();
  } finally { restore(); }
});

test('scene aggregate budget rejects before any selector/composer/chain allocation', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    let calls = 0;
    const factories = {
      ...env.factories,
      createSelector: async (...args: unknown[]) => {
        calls += 1;
        return (env.factories.createSelector as unknown as (...values: unknown[]) => Promise<unknown>)(...args);
      },
    } as unknown as ViewerHiZLodSceneOwnerFactories;
    await assert.rejects(createViewerHiZLodSceneOwner(env.device,
      { ...env.input, maxTotalBytes: 100 }, factories), /scene memory budget/);
    await assert.rejects(createViewerHiZLodSceneOwner(env.device, {
      ...env.input,
      depthDraws: [env.input.depthDraws[0]!, { ...env.input.depthDraws[1]!, indexCount: 6 }],
    }, factories), /source-level OPAQUE geometry/);
    assert.equal(calls, 0);
  } finally { restore(); }
});

test('partial encode failure discards the Hi-Z encoder and records direct fallback in a fresh encoder', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const result = await owner.renderFrame(env.frameInput(1, {
      recordIndirect() { throw new Error('injected binding error'); },
    }));
    assert.equal(result.mode, 'direct-fallback');
    if (result.mode === 'direct-fallback') assert.equal(result.reason, 'recording-failed');
    assert.ok(env.disposed.includes('discard-frame'));
    assert.equal(env.directCalls.length, 1);
    assert.notEqual(env.directCalls[0], env.lastHizEncoder);
    await owner.dispose();
  } finally { restore(); }
});

test('depth-chain encoding failure releases selector work and submits the direct fallback', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const factories = {
      ...env.factories,
      createChain: async (...args: Parameters<ViewerHiZLodSceneOwnerFactories['createChain']>) => {
        const chain = await env.factories.createChain(...args);
        return { ...chain, encode() { throw new Error('invalid indirect depth command'); } };
      },
    } as ViewerHiZLodSceneOwnerFactories;
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, factories);
    const frame = await owner.renderFrame(env.frameInput(1, { selectedLodDepthClipFromWorld: identity() }));
    assert.equal(frame.mode, 'direct-fallback');
    if (frame.mode === 'direct-fallback') assert.equal(frame.reason, 'recording-failed');
    assert.equal(env.dispatched.length, 2);
    assert.equal(env.directCalls.length, 1);
    await owner.dispose();
  } finally { restore(); }
});

test('busy selector/Hi-Z lease falls back immediately instead of waiting for the old frame fence', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const first = await owner.renderFrame(env.frameInput(1));
    assert.equal(first.mode, 'gpu-indirect');
    const second = await owner.renderFrame(env.frameInput(2));
    assert.equal(second.mode, 'direct-fallback');
    if (second.mode === 'direct-fallback') assert.equal(second.reason, 'gpu-frame-in-flight');
    assert.equal(owner.publishReadback(1, 7, [new ArrayBuffer(40), new ArrayBuffer(40)]).state, 'stale');
    env.resolveFrame();
    if (first.mode === 'gpu-indirect') await first.completion;
    await owner.dispose();
  } finally { restore(); }
});

test('new scene budget failure does not invalidate the previous scene owner', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const current = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    let allocationCalls = 0;
    const observingFactories = {
      ...env.factories,
      createSelector: async (...args: unknown[]) => {
        allocationCalls += 1;
        return (env.factories.createSelector as unknown as (...values: unknown[]) => Promise<unknown>)(...args);
      },
    } as unknown as ViewerHiZLodSceneOwnerFactories;
    await assert.rejects(createViewerHiZLodSceneOwner(env.device, {
      ...env.input, sceneIdentity: {}, sceneGeneration: 8, maxTotalBytes: 100,
    }, observingFactories), /scene memory budget/);
    assert.equal(allocationCalls, 0);
    const frame = await current.renderFrame(env.frameInput(1));
    assert.equal(frame.mode, 'gpu-indirect');
    env.resolveFrame();
    if (frame.mode === 'gpu-indirect') await frame.completion;
    await current.dispose();
  } finally { restore(); }
});

test('stale scene candidate rolls back resources allocated before the generation check', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    let current = true;
    const factories = {
      ...env.factories,
      createSelector: async (...args: unknown[]) => {
        const selector = await (env.factories.createSelector as unknown as (...values: unknown[]) => Promise<any>)(...args);
        current = false;
        return selector;
      },
    } as unknown as ViewerHiZLodSceneOwnerFactories;
    await assert.rejects(createViewerHiZLodSceneOwner(env.device,
      { ...env.input, isCurrent: () => current }, factories), /became stale/);
    assert.deepEqual(env.disposed, ['selector']);
  } finally { restore(); }
});

test('compaction buckets preserve winding, actual readback and retirement fence', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    Object.assign((env.device as any).limits, { minStorageBufferOffsetAlignment: 256,
      maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20 });
    const mirrored = identity(1, 0, -5); mirrored[0] = -1;
    const input = { ...env.input, compaction: true as const,
      groups: [env.input.groups[0]!, { ...env.input.groups[1]!, instances: [
        { ...env.input.groups[1]!.instances[0]!, worldMatrix: mirrored },
      ] }],
      depthDraws: [env.input.depthDraws[0]!, { ...env.input.depthDraws[1]!, modelMatrix: mirrored }],
    };
    const signs: number[][] = [];
    let disposedCompactors = 0;
    const factories = { ...env.factories, createCompactor: async (_device: GPUDevice, levels: readonly any[], signsIn: readonly number[]) => {
      signs.push([...signsIn]);
      const commandsBuffer = { size: levels.length * 40, usage: 1 } as GPUBuffer;
      return { byteSize: 1, buckets: levels.flatMap((_, levelIndex) => [0, 1].map(side => ({
        levelIndex, winding: side ? 'cw' : 'ccw', commandsBuffer,
        commandByteOffset: (side * levels.length + levelIndex) * 20, mapBuffer: {} as GPUBuffer,
        mapByteOffset: (side * levels.length + levelIndex) * 256, mapByteLength: 4,
      }))), encode() {}, dispose() { disposedCompactors++; } };
    } } as unknown as ViewerHiZLodSceneOwnerFactories;
    const owner = await createViewerHiZLodSceneOwner(env.device, input, factories);
    assert.deepEqual(signs, [[0], [1]]);
    let bucketCount = 0;
    const frame = env.frameInput(1, { depthDraws: input.depthDraws,
      recordCompacted(_encoder, groups, buckets) { assert.equal(groups.length, 2); bucketCount = buckets.length; },
    });
    const result = await owner.renderFrame(frame);
    assert.equal(result.mode, 'gpu-indirect');
    assert.equal(bucketCount, 8);
    assert.equal(env.depthDrawsEncoded[0]!.length, 0, 'multi-level groups do not become occluders');
    const compactBytes = () => {
      const bytes = new ArrayBuffer(80); const view = new DataView(bytes);
      for (let bucket = 0; bucket < 4; bucket++) view.setUint32(bucket * 20, bucket % 2 ? 6 : 12, true);
      return bytes;
    };
    const first = compactBytes(), second = compactBytes();
    new DataView(first).setUint32(4, 1, true);
    new DataView(second).setUint32(64, 1, true);
    const sample = owner.publishReadback(1, 7, [first, second]);
    assert.equal(sample.state, 'available');
    assert.equal(sample.submittedTriangleInstances, 6);
    assert.equal(sample.visibleInstanceCount, 2);
    const disposing = owner.dispose();
    await Promise.resolve();
    assert.equal(disposedCompactors, 0, 'resources remain alive until frame fence');
    env.resolveFrame();
    await disposing;
    assert.equal(disposedCompactors, 2);
  } finally { restore(); }
});

test('compact LOD validates clip, pose, levels, viewport and stale frames with depth disabled', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    Object.assign((env.device as any).limits, { minStorageBufferOffsetAlignment: 256,
      maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20 });
    const mirrored = identity(1, 0, -5); mirrored[0] = -1;
    const input = { ...env.input, compaction: true as const, compactionSelectedDepth: true as const,
      groups: [env.input.groups[0]!, { ...env.input.groups[1]!, instances: [
        { ...env.input.groups[1]!.instances[0]!, worldMatrix: mirrored },
      ] }],
      depthDraws: [env.input.depthDraws[0]!, { ...env.input.depthDraws[1]!, modelMatrix: mirrored }],
    };
    const signs: number[][] = [];
    const factories = { ...env.factories, createCompactor: async (_device: GPUDevice, levels: readonly any[], winding: readonly number[]) => {
      signs.push([...winding]);
      return { byteSize: 1, buckets: levels.flatMap((_, levelIndex) => [0, 1].map(side => ({
        levelIndex, winding: side ? 'cw' : 'ccw', commandsBuffer: {} as GPUBuffer,
        commandByteOffset: (side * levels.length + levelIndex) * 20, mapBuffer: {} as GPUBuffer,
        mapByteOffset: (side * levels.length + levelIndex) * 256, mapByteLength: 4,
      }))), encode() {}, dispose() {} };
    } } as unknown as ViewerHiZLodSceneOwnerFactories;
    const owner = await createViewerHiZLodSceneOwner(env.device, input, factories);
    assert.deepEqual(signs, [[0], [1]]);
    const models = input.groups.map(group => group.instances[0]!.worldMatrix);
    let callbacks = 0;
    const base = { depthDraws: input.depthDraws, selectedLodDepthClipFromWorld: identity(),
      selectedLodDepthColorMatrices: models,
      recordCompacted(_encoder: GPUCommandEncoder, groups: readonly any[], buckets: readonly any[], snapshot: any) {
        callbacks++;
        assert.equal(groups.length, 2); assert.equal(buckets.length, 8);
        assert.deepEqual(snapshot.worldMatrices.map((m: Float32Array) => Array.from(m)), models.map(m => Array.from(m)));
      },
    };
    const first = await owner.renderFrame(env.frameInput(1, base));
    assert.equal(first.mode, 'gpu-indirect');
    if (first.mode !== 'gpu-indirect') throw new Error('unexpected fallback');
    assert.equal(first.occluderDepthMode, 'disabled');
    assert.deepEqual(env.depthDrawsEncoded[0], []);
    env.resolveFrame(); await first.completion;
    const second = await owner.renderFrame(env.frameInput(2, base));
    assert.equal(second.mode, 'gpu-indirect');
    if (second.mode === 'gpu-indirect') await second.completion;
    assert.equal(callbacks, 2);
    const mismatchClip = await owner.renderFrame(env.frameInput(3, { ...base, selectedLodDepthClipFromWorld: identity(1) }));
    assert.equal(mismatchClip.mode, 'direct-fallback');
    const mismatchModel = await owner.renderFrame(env.frameInput(4, { ...base, selectedLodDepthColorMatrices: [models[0]!, identity()] }));
    assert.equal(mismatchModel.mode, 'direct-fallback');
    const mismatchViewport = await owner.renderFrame(env.frameInput(5, { ...base, viewportWidthPixels: 32 }));
    assert.equal(mismatchViewport.mode, 'direct-fallback');
    const stale = await owner.renderFrame(env.frameInput(6, { ...base, sceneGeneration: 8 }));
    assert.equal(stale.mode, 'direct-fallback');
    const wrongDepth = [...input.depthDraws];
    wrongDepth[0] = { ...wrongDepth[0]!, indexCount: 9 };
    const mismatchLevel = await owner.renderFrame(env.frameInput(7, { ...base, depthDraws: wrongDepth }));
    assert.equal(mismatchLevel.mode, 'direct-fallback');
    assert.equal(callbacks, 2, 'invalid contracts never reach compact encoding');
    await owner.dispose();
  } finally { restore(); }
});

test('timing transaction covers selector submissions, resolve, fallback and device loss', async () => {
  const restore = installGpuConstants();
  const env = setup();
  const events: string[] = [];
  const timing = {
    selectorTimestampWrites(index: number) { events.push('writes:' + index); return undefined; },
    selectorSubmitted() { events.push('selector submitted'); },
    encodeResolve() { events.push('resolve'); },
    submitted(_completion: Promise<unknown>) { events.push('submitted'); },
    abort() { events.push('abort'); },
  };
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const first = await owner.renderFrame(env.frameInput(1, { timing,
      recordIndirect() { events.push('color'); },
    }));
    assert.equal(first.mode, 'gpu-indirect');
    assert.deepEqual(events, ['writes:0', 'selector submitted', 'writes:1', 'selector submitted', 'color', 'resolve', 'submitted']);
    env.resolveFrame();
    if (first.mode === 'gpu-indirect') await first.completion;
    events.length = 0;
    const stale = await owner.renderFrame(env.frameInput(2, { timing, sceneGeneration: 8 }));
    assert.equal(stale.mode, 'direct-fallback');
    assert.deepEqual(events, ['abort']);
    events.length = 0;
    env.loseDevice({ reason: 'unknown', message: 'fixture loss' } as GPUDeviceLostInfo);
    await Promise.resolve(); await Promise.resolve();
    const lost = await owner.renderFrame(env.frameInput(3, { timing }));
    assert.equal(lost.mode, 'unavailable');
    assert.deepEqual(events, ['abort']);
    await owner.dispose();
  } finally { restore(); }
});

test('timing aborts if recording fails after separately submitted selectors', async () => {
  const restore = installGpuConstants();
  const env = setup();
  const events: string[] = [];
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const result = await owner.renderFrame(env.frameInput(1, {
      timing: { selectorTimestampWrites(index) { events.push('writes:' + index); return undefined; },
        selectorSubmitted() { events.push('selector submitted'); }, encodeResolve() { events.push('resolve'); },
        submitted() { events.push('submitted'); }, abort() { events.push('abort'); } },
      recordIndirect() { throw new Error('injected color recording failure'); },
    }));
    assert.equal(result.mode, 'direct-fallback');
    assert.deepEqual(events, ['writes:0', 'selector submitted', 'writes:1', 'selector submitted', 'abort']);
    env.resolveFrame(); await owner.dispose();
  } finally { restore(); }
});

test('device loss reports unavailable without trying a direct submit', async () => {
  const restore = installGpuConstants();
  const env = setup();
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    env.loseDevice({ reason: 'unknown', message: 'fixture loss' } as GPUDeviceLostInfo);
    await Promise.resolve();
    await Promise.resolve();
    const result = await owner.renderFrame(env.frameInput(1));
    assert.equal(result.mode, 'unavailable');
    assert.equal(env.directCalls.length, 0);
    assert.equal(env.dispatched.length, 0);
    await owner.dispose();
  } finally { restore(); }
});

test('source-shadow contract records depth before LOD and preserves shadow in every fallback', async () => {
  const restore = installGpuConstants(), env = setup(), events: string[] = [];
  try {
    const owner = await createViewerHiZLodSceneOwner(env.device, env.input, env.factories);
    const gate = { ...env.frameInput(1).gate, shadowsActive: true };
    const shadowWrites = { querySet: {} as GPUQuerySet, beginningOfPassWriteIndex: 6, endOfPassWriteIndex: 7 };
    const timing = { shadowTimestampWrites: shadowWrites,
      selectorTimestampWrites() { return undefined; }, selectorSubmitted() {},
      encodeResolve() { events.push('resolve'); }, submitted() { events.push('submitted'); },
      abort() { events.push('abort'); } };
    const shadow = {
      encodeDepth(_encoder: GPUCommandEncoder, writes?: GPURenderPassTimestampWrites) {
        assert.equal(writes, shadowWrites); events.push('depth');
      },
      recordShadowedDirect(_encoder: GPUCommandEncoder) { events.push('shadowed-direct'); },
    };
    const result = await owner.renderFrame(env.frameInput(1, { gate, sourceShadow: shadow, timing,
      recordIndirect() { events.push('lod-color'); } }));
    assert.equal(result.mode, 'gpu-indirect');
    if (result.mode !== 'gpu-indirect') throw new Error('unexpected fallback');
    assert.deepEqual(events, ['depth', 'lod-color', 'resolve', 'submitted']);
    assert.equal(result.occluderDepthMode, 'disabled');
    assert.deepEqual(env.depthDrawsEncoded, [[]], 'source shadow depth must not enable Hi-Z occluders');
    env.resolveFrame(); await result.completion;
    const fallback = await owner.renderFrame(env.frameInput(2, { gate, sourceShadow: shadow, timing, viewportWidthPixels: 128 }));
    assert.equal(fallback.mode, 'direct-fallback');
    assert.deepEqual(events, ['depth', 'lod-color', 'resolve', 'submitted', 'abort', 'shadowed-direct']);
    const badDepth = { ...shadow, encodeDepth() {
      events.push('failed-depth');
      badDepth.recordShadowedDirect = () => { events.push('mutated-fallback'); };
      throw new Error('simulated failure');
    } };
    const failed = await owner.renderFrame(env.frameInput(3, { gate, sourceShadow: badDepth }));
    assert.equal(failed.mode, 'direct-fallback');
    assert.deepEqual(events.slice(-2), ['failed-depth', 'shadowed-direct']);
    assert.equal(env.directCalls.length, 0, 'ordinary unshadowed fallback is never recorded');
    await assert.rejects(owner.renderFrame(env.frameInput(4, { gate, sourceShadow: {} as any })), /shadow.*contract/);
    await assert.rejects(owner.renderFrame(env.frameInput(5, { sourceShadow: shadow })), /shadow.*contract/);
    const beforeLoss = events.slice();
    env.loseDevice({ message: 'test loss' } as GPUDeviceLostInfo); await Promise.resolve(); await Promise.resolve();
    const lost = await owner.renderFrame(env.frameInput(6, { gate, sourceShadow: shadow }));
    assert.equal(lost.mode, 'unavailable');
    assert.deepEqual(events, beforeLoss, 'device loss records neither shadow nor color');
    await owner.dispose();
  } finally { restore(); }
});

test('mixed sidedness and mirrored source draws retain shadowed owner fallback', async () => {
  const restore = installGpuConstants(), env = setup(), events:string[] = [];
  try {
    const groups = env.input.groups.map((group,index) => {
      const world = new Float32Array(group.instances[0]!.worldMatrix);
      if (index === 1) world[0] = -1;
      return { ...group, instances:[{...group.instances[0]!,worldMatrix:world}] };
    });
    const depthDraws = env.input.depthDraws.map((draw,index) =>
      ({...draw,doubleSided:index === 1,modelMatrix:groups[index]!.instances[0]!.worldMatrix}));
    const owner = await createViewerHiZLodSceneOwner(env.device,{...env.input,groups,depthDraws},env.factories);
    const gate={...env.frameInput(1).gate,shadowsActive:true};
    const shadow={
      encodeDepth() { events.push('shadow-depth'); },
      recordShadowedDirect() { events.push('shadowed-source'); },
    };
    const result=await owner.renderFrame(env.frameInput(1,{gate,depthDraws,sourceShadow:shadow,
      recordIndirect(_encoder,actualGroups) {
        assert.equal(actualGroups.length,2);
        assert.equal(actualGroups[0]!.instances[0]!.worldMatrix[0],1);
        assert.equal(actualGroups[1]!.instances[0]!.worldMatrix[0],-1);
        events.push('indirect-color');
      }}));
    assert.equal(result.mode,'gpu-indirect');
    assert.deepEqual(events,['shadow-depth','indirect-color']);
    assert.deepEqual(env.depthDrawsEncoded,[[]],'Hi-Z remains disabled');
    env.resolveFrame(); if(result.mode==='gpu-indirect')await result.completion;
    const fallback=await owner.renderFrame(env.frameInput(2,{gate,depthDraws,sourceShadow:shadow,viewportWidthPixels:128}));
    assert.equal(fallback.mode,'direct-fallback');
    assert.deepEqual(events,['shadow-depth','indirect-color','shadowed-source']);
    assert.equal(env.directCalls.length,0,'never substitute unshadowed color on fallback');
    await owner.dispose();
  } finally { restore(); }
});

test('source-shadow compact path orders depth and color and retires after the frame fence', async () => {
  const restore = installGpuConstants(), env = setup(), events: string[] = [];
  try {
    Object.assign((env.device as any).limits, { minStorageBufferOffsetAlignment: 256,
      maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20 });
    const input = { ...env.input, compaction: true as const };
    const factories = { ...env.factories, createCompactor: async (_device: GPUDevice, levels: readonly any[]) => {
      const commandsBuffer = { size: levels.length * 40, usage: 1 } as GPUBuffer;
      return { byteSize: 1, buckets: levels.flatMap((_, levelIndex) => [0, 1].map(side => ({
        levelIndex, winding: side ? 'cw' : 'ccw', commandsBuffer,
        commandByteOffset: (side * levels.length + levelIndex) * 20, mapBuffer: {} as GPUBuffer,
        mapByteOffset: (side * levels.length + levelIndex) * 256, mapByteLength: 4,
      }))), encode() { events.push('compact'); }, dispose() { events.push('dispose-compact'); } };
    } } as unknown as ViewerHiZLodSceneOwnerFactories;
    const owner = await createViewerHiZLodSceneOwner(env.device, input, factories);
    const result = await owner.renderFrame(env.frameInput(1, {
      gate: { ...env.frameInput(1).gate, shadowsActive: true },
      sourceShadow: { encodeDepth() { events.push('shadow-depth'); }, recordShadowedDirect() { events.push('shadowed-direct'); } },
      recordCompacted(_encoder, _groups, buckets) { assert.equal(buckets.length, 8); events.push('compact-color'); },
    }));
    assert.equal(result.mode, 'gpu-indirect');
    assert.deepEqual(events, ['shadow-depth', 'compact', 'compact', 'compact-color']);
    const retiring = owner.dispose();
    await Promise.resolve();
    assert.ok(!events.includes('dispose-compact'), 'compaction resources must stay alive until completion');
    env.resolveFrame();
    await result.completion; await retiring;
    assert.equal(events.filter(value => value === 'dispose-compact').length, 2);
  } finally { restore(); }
});
