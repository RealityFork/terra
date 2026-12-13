import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraGltfParticleEmitterRuntime,
  TERRA_PARTICLE_RUNTIME_MAX_GLB_BYTES,
  TERRA_PARTICLE_RUNTIME_MAX_PENDING_GLB_BYTES,
} from '../src/terra/gltf/gltf-particle-emitter-runtime.ts';
import { TERRA_PARTICLE_EMITTER_GLTF_EXTENSION } from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

interface BufferState { readonly buffer: GPUBuffer; readonly label: string; destroyCount: number; }

function makeAnimatedGlb(seedA: number, seedB: number, startTime = 0, endTime = 1): Uint8Array {
  const bin = new ArrayBuffer(56);
  const values = new Float32Array(bin);
  values.set([startTime, endTime], 0);
  values.set([-2, 0, 0, 2, 0, 0], 2);
  values.set([2, 0, 0, 2, 1, 1], 8);
  const emitter = (seed: number) => ({
    capacity: 2,
    batchCapacity: 1,
    config: {
      seed, shape: 'point', origin: [0, 0, 0], radius: 0, direction: [0, 1, 0],
      speed: { min: 1, max: 1 }, lifetime: { min: 2, max: 2 },
    },
  });
  const document = {
    asset: { version: '2.0' },
    extensionsUsed: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    extensionsRequired: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 8 },
      { buffer: 0, byteOffset: 8, byteLength: 24 },
      { buffer: 0, byteOffset: 32, byteLength: 24 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 2, type: 'SCALAR', min: [startTime], max: [endTime] },
      { bufferView: 1, componentType: 5126, count: 2, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 2, type: 'VEC3' },
    ],
    nodes: [
      { name: 'left-emitter', translation: [-2, 0, 0], extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(seedA) } },
      { name: 'right-emitter', translation: [2, 0, 0], extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: emitter(seedB) } },
    ],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
    animations: [{
      samplers: [
        { input: 0, output: 1, interpolation: 'LINEAR' },
        { input: 0, output: 2, interpolation: 'LINEAR' },
      ],
      channels: [
        { sampler: 0, target: { node: 0, path: 'translation' } },
        { sampler: 1, target: { node: 1, path: 'translation' } },
      ],
    }],
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binLength = Math.ceil(bin.byteLength / 4) * 4;
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(new Uint8Array(bin), binHeader + 8);
  return bytes;
}

function createMockDevice() {
  const buffers: BufferState[] = [];
  let submitCount = 0;
  let fenceCount = 0;
  let deferCompilation = false;
  let compilationCount = 0;
  const compilationWaiters: Array<() => void> = [];
  const fenceWaiters: Array<() => void> = [];
  let resolveLost!: (value: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 65_535,
    },
    lost,
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer(descriptor: GPUBufferDescriptor) {
      const state: BufferState = {
        label: descriptor.label ?? '',
        destroyCount: 0,
        buffer: undefined as unknown as GPUBuffer,
      };
      const storage = new ArrayBuffer(descriptor.size);
      state.buffer = {
        label: state.label,
        size: descriptor.size,
        usage: descriptor.usage,
        mapState: 'unmapped',
        destroy() { state.destroyCount += 1; },
        getMappedRange() { return storage; },
        unmap() {},
      } as unknown as GPUBuffer;
      buffers.push(state);
      return state.buffer;
    },
    createShaderModule() { return { getCompilationInfo: async () => {
      if (deferCompilation) {
        compilationCount += 1;
        await new Promise<void>(resolve => compilationWaiters.push(resolve));
      }
      return { messages: [] };
    } }; },
    createComputePipeline() { return { getBindGroupLayout: () => ({}) }; },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      return {
        beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
        finish() { return {}; },
      };
    },
    queue: {
      writeBuffer() {},
      submit() { submitCount += 1; },
      onSubmittedWorkDone() {
        fenceCount += 1;
        return new Promise<void>(resolve => fenceWaiters.push(resolve));
      },
    },
  } as unknown as GPUDevice;
  return {
    device,
    buffers,
    get submitCount() { return submitCount; },
    get fenceCount() { return fenceCount; },
    get compilationCount() { return compilationCount; },
    deferCompilations() { deferCompilation = true; },
    releaseCompilations() {
      deferCompilation = false;
      for (const resolve of compilationWaiters.splice(0)) resolve();
    },
    releaseFences() { for (const resolve of fenceWaiters.splice(0)) resolve(); },
    lose() { resolveLost({ reason: 'unknown', message: 'mock loss' } as GPUDeviceLostInfo); },
  };
}

async function waitUntil(predicate: () => boolean): Promise<void> {
  for (let i = 0; i < 50 && !predicate(); i += 1) await Promise.resolve();
  assert.ok(predicate(), 'expected async operation to reach checkpoint');
}

test('animated GLB runtime applies both node TRS tracks at one time and batches frame compute', async () => {
  const mock = createMockDevice();
  const runtime = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(11, 22));
  try {
    assert.equal(runtime.status, 'ready');
    assert.equal(runtime.animationDuration, 1);
    assert.deepEqual(runtime.bindings.map(binding => binding.config.seed), [11, 22]);
    const atStart = runtime.updateAt(0);
    assert.deepEqual(atStart.emitters.map(item => item.worldMatrix[12]), [-2, 2]);
    const atHalf = runtime.updateAt(0.5);
    assert.deepEqual(atHalf.emitters.map(item => item.worldMatrix[12]), [0, 2]);
    assert.deepEqual(atHalf.emitters.map(item => item.worldMatrix[13]), [0, 0.5]);
    assert.equal(mock.submitCount, 0, 'TRS updates do not submit compute or read state back');

    const stepped = runtime.stepAt(0.75, 1 / 60, new Map([[0, 1], [1, 1]]));
    assert.equal(stepped.mode, 'particle-emitters');
    assert.deepEqual(stepped.emitters.map(item => item.worldMatrix[12]), [1, 2]);
    assert.equal(mock.submitCount, 1, 'all emitters use one frame submit, without readback');
  } finally {
    const disposing = runtime.dispose();
    await waitUntil(() => mock.fenceCount === 1);
    mock.releaseFences();
    await disposing;
  }
  assert.ok(mock.buffers.every(item => item.destroyCount === 1));
});

test('scene replacement publishes a complete candidate and retains old buffers through queue fence', async () => {
  const mock = createMockDevice();
  const runtime = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(1, 2));
  const oldBindings = runtime.bindings;
  const oldBuffers = new Set(oldBindings.map(item => item.stateBuffer));
  const replacement = runtime.replaceGLB(makeAnimatedGlb(31, 32));
  await waitUntil(() => mock.fenceCount === 1);
  assert.equal(runtime.status, 'ready');
  assert.deepEqual(runtime.bindings.map(binding => binding.config.seed), [31, 32]);
  assert.ok(runtime.bindings.every(item => !oldBuffers.has(item.stateBuffer)));
  assert.ok(mock.buffers.filter(item => oldBuffers.has(item.buffer)).every(item => item.destroyCount === 0));
  mock.releaseFences();
  assert.equal(await replacement, true);
  assert.ok(mock.buffers.filter(item => oldBuffers.has(item.buffer)).every(item => item.destroyCount === 1));
  const dispose = runtime.dispose();
  await waitUntil(() => mock.fenceCount === 2);
  mock.releaseFences();
  await dispose;
  assert.ok(mock.buffers.every(item => item.destroyCount === 1));
});

test('invalid or over-cap candidate leaves the active scene intact and reports fallback reason', async () => {
  const mock = createMockDevice();
  const runtime = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(5, 6));
  const initialBindings = runtime.bindings;
  const initialCount = mock.buffers.length;
  assert.equal(await runtime.replaceGLB(new Uint8Array([1, 2, 3, 4])), false);
  assert.equal(runtime.status, 'ready');
  assert.deepEqual(runtime.bindings, initialBindings);
  assert.match(runtime.reason ?? '', /GLB|magic|header/i);
  assert.equal(mock.buffers.length, initialCount);

  assert.equal(await runtime.replaceGLB(makeAnimatedGlb(7, 8), { maxGlbBytes: 1 }), false);
  assert.deepEqual(runtime.bindings, initialBindings);
  assert.ok(TERRA_PARTICLE_RUNTIME_MAX_GLB_BYTES > makeAnimatedGlb(1, 2).byteLength);
  const dispose = runtime.dispose();
  await waitUntil(() => mock.fenceCount === 1);
  mock.releaseFences();
  await dispose;
});

test('nonzero animation key start is treated as elapsed clip time for looping', async () => {
  const mock = createMockDevice();
  const runtime = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(70, 71, 2, 4));
  try {
    assert.equal(runtime.animationDuration, 2);
    assert.deepEqual(runtime.updateAt(0).emitters.map(item => item.worldMatrix[12]), [-2, 2]);
    assert.deepEqual(runtime.updateAt(1).emitters.map(item => item.worldMatrix[12]), [0, 2]);
    assert.deepEqual(runtime.updateAt(5, { loop: true }).emitters.map(item => item.worldMatrix[12]), [0, 2]);
    assert.deepEqual(runtime.updateAt(2, { loop: true }).emitters.map(item => item.worldMatrix[12]), [-2, 2]);
  } finally {
    const dispose = runtime.dispose();
    await waitUntil(() => mock.fenceCount === 1);
    mock.releaseFences();
    await dispose;
  }
});

test('GLB snapshots use intrinsic view spans and replacement queue has count and byte bounds', async () => {
  const mock = createMockDevice();
  const runtime = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(80, 81));
  const bytes = makeAnimatedGlb(82, 83);
  class IterableBomb extends Uint8Array {
    *[Symbol.iterator](): IterableIterator<number> {
      for (let index = 0; index < 100_000; index += 1) yield 0;
    }
  }
  const hostile = new IterableBomb(bytes);
  Object.defineProperty(hostile, 'byteLength', { configurable: true, value: 1 });
  const before = mock.buffers.length;
  assert.equal(await runtime.replaceGLB(hostile, { maxGlbBytes: bytes.byteLength - 1 }), false);
  assert.equal(mock.buffers.length, before, 'intrinsic byteLength prevents a shadowed size from bypassing the cap');

  mock.deferCompilations();
  const first = runtime.replaceGLB(hostile, { maxGlbBytes: bytes.byteLength });
  await waitUntil(() => mock.compilationCount > 0);
  const overBudget = new Uint8Array(TERRA_PARTICLE_RUNTIME_MAX_PENDING_GLB_BYTES);
  assert.equal(await runtime.replaceGLB(overBudget), false, 'aggregate pending snapshot bytes are bounded');
  const second = runtime.replaceGLB(makeAnimatedGlb(84, 85));
  assert.equal(await runtime.replaceGLB(makeAnimatedGlb(86, 87)), false, 'pending replacement count is bounded');
  mock.releaseCompilations();
  await waitUntil(() => mock.fenceCount === 1);
  assert.deepEqual(runtime.bindings.map(binding => binding.config.seed), [82, 83],
    'intrinsic backing bytes are copied; the overridden iterator is not consulted');
  mock.releaseFences();
  assert.equal(await first, true);
  await waitUntil(() => mock.fenceCount === 2);
  assert.deepEqual(runtime.bindings.map(binding => binding.config.seed), [84, 85]);
  mock.releaseFences();
  assert.equal(await second, true);
  const dispose = runtime.dispose();
  await waitUntil(() => mock.fenceCount === 3);
  mock.releaseFences();
  await dispose;
  assert.ok(mock.buffers.every(item => item.destroyCount === 1));
});

test('dispose during deferred candidate setup waits for rollback and retires only the active scene', async () => {
  const mock = createMockDevice();
  const runtime = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(50, 51));
  const activeBuffers = new Set(runtime.bindings.map(item => item.stateBuffer));
  const initialBufferCount = mock.buffers.length;
  mock.deferCompilations();
  const replacement = runtime.replaceGLB(makeAnimatedGlb(60, 61));
  await waitUntil(() => mock.compilationCount > 0);
  const disposal = runtime.dispose();
  assert.equal(runtime.status, 'disposed');
  mock.releaseCompilations();
  assert.equal(await replacement, false, 'candidate must not publish after disposal starts');
  await waitUntil(() => mock.fenceCount === 1);
  assert.ok(mock.buffers.length > initialBufferCount, 'candidate setup allocated resources before the deferred phase');
  assert.ok(mock.buffers.filter(item => activeBuffers.has(item.buffer)).every(item => item.destroyCount === 0));
  mock.releaseFences();
  await disposal;
  assert.ok(mock.buffers.every(item => item.destroyCount === 1), 'active and candidate resources are both retired');
});

test('dispose is shared and awaits queue retirement before destroying the active scene', async () => {
  const mock = createMockDevice();
  const runtime = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(9, 10));
  const activeBuffers = new Set(runtime.bindings.map(item => item.stateBuffer));
  const first = runtime.dispose();
  const second = runtime.dispose();
  assert.equal(first, second);
  await waitUntil(() => mock.fenceCount === 1);
  assert.equal(runtime.status, 'disposed');
  assert.ok(mock.buffers.filter(item => activeBuffers.has(item.buffer)).every(item => item.destroyCount === 0));
  mock.releaseFences();
  await Promise.all([first, second]);
  assert.ok(mock.buffers.every(item => item.destroyCount === 1));
});

test('GLB input is snapshotted synchronously before queued replacement work', async () => {
  const mock = createMockDevice();
  const initial = await createTerraGltfParticleEmitterRuntime(mock.device, makeAnimatedGlb(3, 4));
  const candidate = makeAnimatedGlb(40, 41);
  const pending = initial.replaceGLB(candidate);
  candidate.fill(0);
  await waitUntil(() => mock.fenceCount === 1);
  assert.deepEqual(initial.bindings.map(binding => binding.config.seed), [40, 41]);
  mock.releaseFences();
  assert.equal(await pending, true);
  const dispose = initial.dispose();
  await waitUntil(() => mock.fenceCount === 2);
  mock.releaseFences();
  await dispose;
});
