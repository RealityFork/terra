import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleBillboardRenderer,
  TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
  type TerraParticleBillboardRenderer,
} from '../src/terra/particles/particle-billboard-renderer.ts';
import type { TerraGltfParticleEmitterBinding } from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

type Deferred<T> = { promise: Promise<T>; resolve(value: T): void };
type MockBuffer = GPUBuffer & { label: string; size: number; usage: number; destroyCount: number };
type Scope = { filter: string; error: GPUError | null };

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

function makeMock() {
  const buffers: MockBuffer[] = [];
  const scopes: Scope[] = [];
  const pendingPops: Array<Deferred<GPUError | null>> = [];
  let deferPops = false;
  let injectOom = false;
  let uncapturedOomCount = 0;
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });

  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxUniformBufferBindingSize: 65_536,
      minUniformBufferOffsetAlignment: 256,
      maxStorageBuffersPerShaderStage: 8,
      maxComputeWorkgroupsPerDimension: 65_535,
    },
    features: { has: () => false },
    lost,
    pushErrorScope(filter: string) { scopes.push({ filter, error: null }); },
    popErrorScope() {
      const scope = scopes.pop();
      if (!scope) throw new Error('error scope underflow');
      if (!deferPops) return Promise.resolve(scope.error);
      const result = deferred<GPUError | null>();
      pendingPops.push(result);
      return result.promise;
    },
    createShaderModule() {
      return { getCompilationInfo: async () => ({ messages: [] }) };
    },
    createBindGroupLayout(descriptor: Record<string, unknown>) { return { descriptor }; },
    createPipelineLayout(descriptor: Record<string, unknown>) { return { descriptor }; },
    createRenderPipeline(descriptor: Record<string, unknown>) {
      return { label: descriptor.label, getBindGroupLayout() { return {}; } };
    },
    createComputePipeline(descriptor: Record<string, unknown>) { return { label: descriptor.label }; },
    createBindGroup(descriptor: Record<string, unknown>) { return { descriptor }; },
    createBuffer(descriptor: { label?: string; size: number; usage: number }) {
      const buffer: MockBuffer = {
        label: descriptor.label ?? '',
        size: descriptor.size,
        usage: descriptor.usage,
        destroyCount: 0,
        destroy() { this.destroyCount += 1; },
      } as unknown as MockBuffer;
      buffers.push(buffer);
      if (injectOom) {
        injectOom = false;
        const target = [...scopes].reverse().find((scope) => scope.filter === 'out-of-memory');
        if (target) target.error = { message: 'injected OOM' } as GPUOutOfMemoryError;
        else uncapturedOomCount += 1;
      }
      return buffer;
    },
    queue: {
      writeBuffer() {},
      submit() {},
      onSubmittedWorkDone: async () => {},
    },
  } as unknown as GPUDevice;

  return {
    device,
    buffers,
    pendingPops,
    get scopeFilters() { return scopes.map((scope) => scope.filter); },
    get uncapturedOomCount() { return uncapturedOomCount; },
    deferScopePops(value: boolean) { deferPops = value; },
    injectNextBufferOom() { injectOom = true; },
    resolvePendingPops() {
      deferPops = false;
      for (const pending of pendingPops.splice(0)) {
        // The mock captured the scope synchronously when popErrorScope was called.
        pending.resolve(null);
      }
    },
    lose() { resolveLost({ reason: 'unknown', message: 'mock loss' } as GPUDeviceLostInfo); },
  };
}

function stateBuffer(label: string, capacity: number): GPUBuffer {
  return {
    label,
    size: capacity * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
    usage: 0x80 | 0x04,
    destroy() {},
  } as unknown as GPUBuffer;
}

function binding(nodeIndex: number, capacity: number): TerraGltfParticleEmitterBinding {
  return {
    nodeIndex,
    capacity,
    batchCapacity: 1,
    config: {} as TerraGltfParticleEmitterBinding['config'],
    stateBuffer: stateBuffer('borrowed-' + nodeIndex, capacity),
  };
}

async function createRenderer(mock: ReturnType<typeof makeMock>): Promise<TerraParticleBillboardRenderer> {
  return createTerraParticleBillboardRenderer(mock.device, {
    colorFormat: 'rgba8unorm',
    depthSortAlpha: true,
  });
}

async function waitFor(predicate: () => boolean, message: string): Promise<void> {
  for (let i = 0; i < 50; i += 1) {
    if (predicate()) return;
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
  assert.fail(message);
}

test('bindScene captures deferred OOM and rolls back candidate sorting buffers without replacing active bindings', async () => {
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  try {
    const active = [binding(1, 2)];
    assert.equal(await renderer.bindScene(active), true);
    const activeItems = renderer.getSortedItemsBufferForDiagnostics(1);
    const activeBytes = renderer.sortingBytes;
    const candidateStart = mock.buffers.length;
    mock.injectNextBufferOom();

    assert.equal(await renderer.bindScene([binding(2, 4)]), false,
      'deferred GPU OOM must reject candidate setup');
    assert.equal(mock.uncapturedOomCount, 0, 'setup must have an out-of-memory scope around allocations');
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(1), activeItems,
      'failed candidate must leave the committed scene active');
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(2), undefined);
    assert.equal(renderer.sortingBytes, activeBytes);

    const candidate = mock.buffers.slice(candidateStart).filter((buffer) => /particle billboard shared/.test(buffer.label));
    assert.ok(candidate.length > 0);
    assert.ok(candidate.every((buffer) => buffer.destroyCount === 1),
      'all partially-created candidate sort buffers must be destroyed');
  } finally {
    mock.lose();
    await renderer.dispose();
  }
});

test('a second bindScene fails closed while the first transaction is awaiting scope results', async () => {
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  try {
    mock.deferScopePops(true);
    const first = renderer.bindScene([binding(11, 2)]);
    await waitFor(() => mock.pendingPops.length > 0, 'first candidate should reach deferred error-scope pops');

    const second = await renderer.bindScene([binding(22, 4)]);
    assert.equal(second, false, 'only one scene binding transaction may be in flight');
    assert.match(renderer.reason ?? '', /bind.*progress|in.flight/i);
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(22), undefined);

    mock.resolvePendingPops();
    assert.equal(await first, true);
    assert.ok(renderer.getSortedItemsBufferForDiagnostics(11));
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(22), undefined);
  } finally {
    mock.resolvePendingPops();
    mock.lose();
    await renderer.dispose();
  }
});

test('dispose waits for an allocated candidate to settle and roll back before releasing shared resources', async () => {
  const mock = makeMock();
  const renderer = await createRenderer(mock);
  mock.deferScopePops(true);

  const bind = renderer.bindScene([binding(33, 4)]);
  await waitFor(() => mock.pendingPops.length > 0, 'candidate should reach deferred scope pops');
  const candidate = mock.buffers.filter((buffer) => /particle billboard shared/.test(buffer.label));
  assert.equal(candidate.length, 4, 'candidate owns the four shared scratch buffers');
  let disposeSettled = false;
  const dispose = renderer.dispose().then(() => { disposeSettled = true; });
  for (let i = 0; i < 5; i += 1) await Promise.resolve();
  assert.equal(disposeSettled, false,
    'dispose must wait for the in-flight candidate transaction before resolving');
  assert.ok(candidate.every((buffer) => buffer.destroyCount === 0),
    'candidate ownership remains with the pending bind until it can be rolled back');

  mock.resolvePendingPops();
  assert.equal(await bind, false, 'disposed renderer must not publish its candidate');
  await dispose;
  assert.ok(candidate.every((buffer) => buffer.destroyCount === 1));
});
