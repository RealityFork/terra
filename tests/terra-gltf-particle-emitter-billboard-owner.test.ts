import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleBillboardOwner,
  type TerraParticleBillboardOwnerFactories,
} from '../src/terra/gltf/gltf-particle-emitter-billboard-owner.ts';
import type {
  TerraGltfParticleEmitterRuntime,
  TerraGltfParticleEmitterRuntimeFrame,
} from '../src/terra/gltf/gltf-particle-emitter-runtime.ts';
import type {
  TerraGltfParticleEmitterBinding,
  TerraGltfParticleEmitterFrameBinding,
} from '../src/terra/gltf/gltf-particle-emitter-scene.ts';
import type {
  TerraParticleBillboardRenderResult,
  TerraParticleBillboardRenderer,
} from '../src/terra/particles/particle-billboard-renderer.ts';

interface RuntimeMock extends TerraGltfParticleEmitterRuntime {
  readonly events: string[];
  readonly disposed: { value: boolean };
}
interface RendererMock extends TerraParticleBillboardRenderer {
  readonly events: string[];
  bindResults: boolean[];
}
function makeBindings(nodes: readonly number[], capacity = 4): readonly TerraGltfParticleEmitterBinding[] {
  return nodes.map(nodeIndex => ({
    nodeIndex, capacity, batchCapacity: Math.min(capacity, 2), config: {} as never,
    stateBuffer: { label: 'state-' + nodeIndex, size: capacity * 48, usage: 0x84 } as unknown as GPUBuffer,
  }));
}
function makeFrame(bindings: readonly TerraGltfParticleEmitterBinding[]): TerraGltfParticleEmitterRuntimeFrame {
  const emitters: TerraGltfParticleEmitterFrameBinding[] = bindings.map(binding => ({
    nodeIndex: binding.nodeIndex,
    capacity: binding.capacity,
    stateBuffer: binding.stateBuffer,
    worldMatrix: Object.freeze([1,0,0,0, 0,1,0,0, 0,0,1,0, binding.nodeIndex,0,0,1]),
  }));
  return Object.freeze({
    mode: 'particle-emitters', status: 'ready', emitters: Object.freeze(emitters),
    timeSeconds: 0, animationDuration: 0,
  });
}
function makeRuntime(
  events: string[],
  nodes: readonly number[] = [1, 2],
  capacity = 4,
): RuntimeMock {
  const bindings = makeBindings(nodes, capacity);
  const disposed = { value: false };
  return {
    status: 'ready',
    reason: undefined,
    sceneIndex: 0,
    animationDuration: 1,
    bindings,
    events,
    disposed,
    updateAt(time: number) { return makeFrame(bindings); },
    stepAt(time: number, dt: number, spawnCounts?: ReadonlyMap<number, number>) {
      events.push('compute:' + time + ':' + dt + ':' + Array.from(spawnCounts?.entries() ?? []).map(pair => pair.join('=')).join(','));
      return makeFrame(bindings);
    },
    replaceGLB: async () => true,
    async dispose() { disposed.value = true; events.push('runtime.dispose:' + nodes.join(',')); },
  } as RuntimeMock;
}
function makeRenderer(events: string[]): RendererMock {
  return {
    status: 'ready',
    reason: undefined,
    maxEmitters: 2,
    maxParticles: 4096,
    depthSortAlpha: false,
    softDepthFade: false,
    sortingBytes: 0,
    events,
    bindResults: [],
    async bindScene(bindings) {
      const result = this.bindResults.shift() ?? true;
      events.push('renderer.bind:' + bindings.map(item => item.nodeIndex).join(',') + ':' + result);
      return result;
    },
    async bindSoftDepthView() { events.push('renderer.soft-depth.bind'); return false; },
    async clearSoftDepthView() { events.push('renderer.soft-depth.clear'); },
    render(frame) {
      events.push('render:' + frame.emitters.map(item => item.nodeIndex).join(','));
      return { mode: 'rendered', drawCalls: frame.emitters.length, particleInstances: frame.emitters.reduce((sum, item) => sum + item.capacity, 0) } as TerraParticleBillboardRenderResult;
    },
    getSortedItemsBufferForDiagnostics: () => undefined,
    async dispose() { events.push('renderer.dispose'); },
  } as RendererMock;
}
function makeDevice() {
  let resolveLost!: (value: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  return {
    device: { lost, queue: {}, limits: {} } as unknown as GPUDevice,
    lose() { resolveLost({ reason: 'unknown', message: 'test loss' } as GPUDeviceLostInfo); },
  };
}
const rendererOptions = { colorFormat: 'rgba8unorm' as GPUTextureFormat };
const frameOptions = () => ({
  timeSeconds: 0.25,
  dt: 1 / 60,
  spawnCounts: new Map([[1, 2], [2, 1]]),
  camera: { viewProjection: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], right: [1,0,0] as const, up: [0,1,0] as const, width: 32, height: 32 },
  colorView: {} as GPUTextureView,
  depthView: {} as GPUTextureView,
});

test('submits one batched runtime compute frame before one production billboard frame for two independent emitters', async () => {
  const events: string[] = [];
  const runtime = makeRuntime(events);
  const renderer = makeRenderer(events);
  const { device } = makeDevice();
  const factories = {
    createRuntime: async () => runtime,
    createRenderer: async (_device, options) => {
      assert.equal(options.maxEmitters, 2);
      assert.equal(options.maxParticles, 4096);
      assert.equal(options.depthSortAlpha, false);
      return renderer;
    },
  } as unknown as TerraParticleBillboardOwnerFactories;
  const owner = await createTerraParticleBillboardOwner(device, new Uint8Array([1]), { renderer: rendererOptions }, factories);
  assert.equal(owner.emitterCount, 2);
  assert.equal(owner.particleCapacity, 8);
  assert.equal(await owner.bindSoftDepthView({} as GPUTextureView), false);
  await owner.clearSoftDepthView();
  assert.ok(events.includes('renderer.soft-depth.bind') && events.includes('renderer.soft-depth.clear'));
  const result = owner.submitFrame(frameOptions());
  assert.equal(result.mode, 'rendered');
  assert.equal(result.simulationSubmitted, true);
  assert.equal(result.billboard?.drawCalls, 2);
  assert.deepEqual(events.slice(-2), ['compute:0.25:0.016666666666666666:1=2,2=1', 'render:1,2']);
  await owner.dispose();
  assert.equal(events.at(-3), 'renderer.bind::true');
  assert.equal(events.at(-2), 'renderer.dispose');
  assert.equal(events.at(-1), 'runtime.dispose:1,2');
});

test('replacement binds candidate before retiring old runtime, and rolls back on renderer refusal', async () => {
  const events: string[] = [];
  const oldRuntime = makeRuntime(events, [1, 2]);
  const refusedCandidate = makeRuntime(events, [4, 5]);
  const acceptedCandidate = makeRuntime(events, [7, 8]);
  const candidates = [oldRuntime, refusedCandidate, acceptedCandidate];
  const renderer = makeRenderer(events);
  renderer.bindResults = [true, false, true];
  const { device } = makeDevice();
  const factories = {
    createRuntime: async () => candidates.shift()!,
    createRenderer: async () => renderer,
  } as unknown as TerraParticleBillboardOwnerFactories;
  const owner = await createTerraParticleBillboardOwner(device, new Uint8Array([1]), { renderer: rendererOptions }, factories);
  assert.equal(await owner.replaceScene(new Uint8Array([2])), false);
  assert.equal(refusedCandidate.disposed.value, true);
  assert.equal(oldRuntime.disposed.value, false);
  assert.equal(owner.emitterCount, 2);
  assert.equal(await owner.replaceScene(new Uint8Array([3])), true);
  assert.equal(acceptedCandidate.disposed.value, false);
  assert.equal(oldRuntime.disposed.value, true);
  const refusedIndex = events.indexOf('renderer.bind:4,5:false');
  const refusedDisposeIndex = events.indexOf('runtime.dispose:4,5');
  const acceptedBindIndex = events.indexOf('renderer.bind:7,8:true');
  const oldDisposeIndex = events.indexOf('runtime.dispose:1,2');
  assert.ok(refusedIndex < refusedDisposeIndex && refusedDisposeIndex < acceptedBindIndex);
  assert.ok(acceptedBindIndex < oldDisposeIndex);
  await owner.dispose();
  assert.equal(acceptedCandidate.disposed.value, true);
});

test('dispose waits for a pending candidate and retires renderer consumers before active state buffers', async () => {
  const events: string[] = [];
  const active = makeRuntime(events, [1, 2]);
  const candidate = makeRuntime(events, [3, 4]);
  const renderer = makeRenderer(events);
  let resolveCandidate!: (runtime: RuntimeMock) => void;
  const pendingCandidate = new Promise<RuntimeMock>(resolve => { resolveCandidate = resolve; });
  let resolveCandidateBind!: () => void;
  const candidateBindGate = new Promise<void>(resolve => { resolveCandidateBind = resolve; });
  let candidateBindStarted = false;
  const originalBind = renderer.bindScene.bind(renderer);
  renderer.bindScene = async bindings => {
    if (bindings[0]?.nodeIndex === 3) {
      candidateBindStarted = true;
      await candidateBindGate;
      events.push('renderer.bind:3,4:true');
      return true;
    }
    return originalBind(bindings);
  };
  let calls = 0;
  const { device } = makeDevice();
  const factories = {
    createRuntime: async () => ++calls === 1 ? active : await pendingCandidate,
    createRenderer: async () => renderer,
  } as unknown as TerraParticleBillboardOwnerFactories;
  const owner = await createTerraParticleBillboardOwner(device, new Uint8Array([1]), { renderer: rendererOptions }, factories);
  const replacement = owner.replaceScene(new Uint8Array([2]));
  resolveCandidate(candidate);
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(candidateBindStarted, true);
  const disposal = owner.dispose();
  let disposeSettled = false;
  void disposal.then(() => { disposeSettled = true; });
  await Promise.resolve();
  assert.equal(disposeSettled, false);
  resolveCandidateBind();
  assert.equal(await replacement, false);
  await disposal;
  assert.equal(candidate.disposed.value, true);
  const candidateBindIndex = events.indexOf('renderer.bind:3,4:true');
  const candidateUnbindIndex = events.indexOf('renderer.bind::true');
  const candidateDisposeIndex = events.indexOf('runtime.dispose:3,4');
  assert.ok(candidateBindIndex < candidateUnbindIndex && candidateUnbindIndex < candidateDisposeIndex);
  assert.deepEqual(events.slice(-4), [
    'runtime.dispose:3,4',
    'renderer.bind::true',
    'renderer.dispose',
    'runtime.dispose:1,2',
  ]);
});

test('device loss and over-capacity scenes fail closed without stepping or drawing', async () => {
  const events: string[] = [];
  const runtime = makeRuntime(events, [1, 2, 3]);
  const renderer = makeRenderer(events);
  const { device, lose } = makeDevice();
  const factories = {
    createRuntime: async () => runtime,
    createRenderer: async () => renderer,
  } as unknown as TerraParticleBillboardOwnerFactories;
  await assert.rejects(createTerraParticleBillboardOwner(device, new Uint8Array([1]), { renderer: rendererOptions }, factories),
    /1\.\.2 emitter bindings/);
  assert.ok(events.includes('renderer.dispose'));
  assert.ok(events.indexOf('renderer.dispose') < events.indexOf('runtime.dispose:1,2,3'));
  assert.equal(runtime.disposed.value, true);

  const goodRuntime = makeRuntime(events);
  const owner = await createTerraParticleBillboardOwner(device, new Uint8Array([1]), { renderer: rendererOptions }, {
    createRuntime: async () => goodRuntime,
    createRenderer: async () => renderer,
  } as unknown as TerraParticleBillboardOwnerFactories);
  lose();
  await Promise.resolve(); await Promise.resolve();
  const result = owner.submitFrame(frameOptions());
  assert.equal(result.mode, 'fallback');
  assert.equal(result.simulationSubmitted, false);
  assert.equal(owner.status, 'device-lost');
  await owner.dispose();
  assert.equal(events.filter(value => value.startsWith('compute:')).length, 0);
});

test('device loss during initial deferred renderer bind rejects and cleans renderer before runtime', async () => {
  const events: string[] = [];
  const runtime = makeRuntime(events);
  const renderer = makeRenderer(events);
  let resolveBind!: (value: boolean) => void;
  const pendingBind = new Promise<boolean>(resolve => { resolveBind = resolve; });
  let bindStarted = false;
  renderer.bindScene = async bindings => {
    bindStarted = true;
    events.push('renderer.bind-start:' + bindings.map(item => item.nodeIndex).join(','));
    return pendingBind;
  };
  const { device, lose } = makeDevice();
  const factories = {
    createRuntime: async () => runtime,
    createRenderer: async () => renderer,
  } as unknown as TerraParticleBillboardOwnerFactories;
  const creation = createTerraParticleBillboardOwner(device, new Uint8Array([1]), { renderer: rendererOptions }, factories);
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(bindStarted, true);
  lose();
  resolveBind(true);
  await assert.rejects(creation, /lost during initial scene binding/);
  assert.deepEqual(events.slice(-2), ['renderer.dispose', 'runtime.dispose:1,2']);
});
