import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleBillboardRenderer,
  planTerraParticleBillboardSort,
  sortTerraParticleBillboardDepthsCpu,
  TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES,
  TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
  TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES,
  terraParticleBillboardStateBytes,
  type TerraParticleBillboardRenderer,
} from '../src/terra/particles/particle-billboard-renderer.ts';
import type {
  TerraGltfParticleEmitterBinding,
  TerraGltfParticleEmitterSceneFrame,
} from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const IDENTITY = Object.freeze([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

interface BufferState {
  buffer: GPUBuffer;
  readonly label: string;
  readonly size: number;
  destroyCount: number;
}
interface Mock {
  readonly device: GPUDevice;
  readonly buffers: BufferState[];
  readonly pipelines: Array<Record<string, unknown>>;
  readonly bindGroupDescriptors: Array<Record<string, unknown>>;
  readonly renderPassDescriptors: Array<Record<string, unknown>>;
  readonly draws: Array<{ pipeline: string; offsets: number[]; instanceCount: number }>;
  readonly writes: Uint8Array[];
  readonly dispatches: Array<{ pipeline: string; groups: number; groupsY: number; offsets: number[] }>;
  readonly copies: Array<{ size: number; src: GPUBuffer; dst: GPUBuffer; srcOffset: number; dstOffset: number }>;
  readonly timestamps: number[];
  readonly passTimestampWrites: unknown[];
  get resolveCount(): number;
  get submits(): number;
  get scopes(): string[];
  get popCount(): number;
  lose(): void;
  failShader?: boolean;
  deferPops(): void;
  resolvePops(): void;
}

function makeMock(options: { failShader?: boolean; deferredPops?: boolean } = {}): Mock {
  const buffers: BufferState[] = [];
  const pipelines: Array<Record<string, unknown>> = [];
  const bindGroupDescriptors: Array<Record<string, unknown>> = [];
  const renderPassDescriptors: Array<Record<string, unknown>> = [];
  const draws: Array<{ pipeline: string; offsets: number[]; instanceCount: number }> = [];
  const writes: Uint8Array[] = [];
  const dispatches: Array<{ pipeline: string; groups: number; groupsY: number; offsets: number[] }> = [];
  const copies: Array<{ size: number; src: GPUBuffer; dst: GPUBuffer; srcOffset: number; dstOffset: number }> = [];
  const timestamps: number[] = [];
  const passTimestampWrites: unknown[] = [];
  let resolveCount = 0;
  const scopes: string[] = [];
  let submits = 0;
  let popCount = 0;
  let defer = options.deferredPops ?? false;
  const popResolvers: Array<(error: GPUError | null) => void> = [];
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });

  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxUniformBufferBindingSize: 65_536,
      minUniformBufferOffsetAlignment: 256,
      maxStorageBuffersPerShaderStage: 8,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    features: { has: (name: string) => name === 'timestamp-query' },
    lost,
    pushErrorScope(filter: string) { scopes.push(filter); },
    popErrorScope() {
      popCount += 1;
      if (scopes.length === 0) throw new Error('error scope underflow');
      scopes.pop();
      if (defer) return new Promise<GPUError | null>(resolve => popResolvers.push(resolve));
      return Promise.resolve(null);
    },
    createShaderModule() {
      return {
        getCompilationInfo: async () => ({
          messages: options.failShader ? [{ type: 'error', message: 'fixture shader diagnostic' }] : [],
        }),
      };
    },
    createBindGroupLayout(descriptor: Record<string, unknown>) { return { descriptor }; },
    createPipelineLayout(descriptor: Record<string, unknown>) { return { descriptor }; },
    createRenderPipeline(descriptor: Record<string, unknown>) {
      pipelines.push(descriptor);
      return { label: descriptor.label, getBindGroupLayout() { return {}; } };
    },
    createComputePipeline(descriptor: Record<string, unknown>) {
      pipelines.push(descriptor);
      return { label: descriptor.label };
    },
    createBindGroup(descriptor: Record<string, unknown>) { bindGroupDescriptors.push(descriptor); return { descriptor }; },
    createBuffer(descriptor: { label?: string; size: number; usage: number }) {
      const state: BufferState = {
        label: descriptor.label ?? '',
        size: descriptor.size,
        destroyCount: 0,
        buffer: undefined as unknown as GPUBuffer,
      };
      state.buffer = {
        label: state.label,
        size: state.size,
        usage: descriptor.usage,
        destroy() { state.destroyCount += 1; },
      } as unknown as GPUBuffer;
      buffers.push(state);
      return state.buffer;
    },
    createCommandEncoder() {
      return {
        writeTimestamp(_querySet: unknown, index: number) { timestamps.push(index); },
        resolveQuerySet() { resolveCount += 1; },
        beginComputePass(descriptor?: { timestampWrites?: unknown }) {
          if (descriptor?.timestampWrites) passTimestampWrites.push(descriptor.timestampWrites);
          let pipeline = '';
          let offsets: number[] = [];
          return {
            setPipeline(value: { label?: string }) { pipeline = value.label ?? ''; },
            setBindGroup(_index: number, _group: unknown, values: number[]) { offsets = values; },
            dispatchWorkgroups(groups: number, groupsY = 1) { dispatches.push({ pipeline, groups, groupsY, offsets }); },
            end() {},
          };
        },
        beginRenderPass(descriptor?: Record<string, unknown>) {
          if (descriptor) renderPassDescriptors.push(descriptor);
          if (descriptor?.timestampWrites) passTimestampWrites.push(descriptor.timestampWrites);
          let pipeline = '';
          return {
            setViewport() {},
            setPipeline(value: { label?: string }) { pipeline = value.label ?? ''; },
            setBindGroup(index: number, _group: unknown, offsets: number[] = []) { if (index === 0) draws.push({ pipeline, offsets, instanceCount: -1 }); },
            draw(_vertices: number, instances: number) {
              const draw = draws[draws.length - 1]!;
              draw.instanceCount = instances;
            },
            end() {},
          };
        },
        copyBufferToBuffer(src: GPUBuffer, srcOffset: number, dst: GPUBuffer, dstOffset: number, size: number) {
          copies.push({ src, srcOffset, dst, dstOffset, size });
        },
        finish() { return {}; },
      };
    },
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, data: ArrayBuffer | ArrayBufferView) {
        const view = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        writes.push(Uint8Array.from(view));
      },
      submit() { submits += 1; },
      onSubmittedWorkDone: async () => {},
    },
  } as unknown as GPUDevice;
  return {
    device,
    buffers,
    pipelines,
    bindGroupDescriptors,
    renderPassDescriptors,
    draws,
    writes,
    dispatches,
    copies,
    timestamps,
    passTimestampWrites,
    get resolveCount() { return resolveCount; },
    get submits() { return submits; },
    get scopes() { return scopes; },
    get popCount() { return popCount; },
    lose() { resolveLost({ reason: 'unknown', message: 'mock loss' } as GPUDeviceLostInfo); },
    deferPops() { defer = true; },
    resolvePops() { defer = false; for (const resolve of popResolvers.splice(0)) resolve(null); },
    ...(options.failShader === undefined ? {} : { failShader: options.failShader }),
  };
}

function stateBuffer(label: string, capacity: number): GPUBuffer {
  const state = {
    label,
    size: capacity * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
    usage: STORAGE | COPY_SRC,
    destroyCount: 0,
    destroy() { state.destroyCount += 1; },
  };
  return state as unknown as GPUBuffer;
}
function binding(nodeIndex: number, capacity: number, buffer = stateBuffer('state-' + nodeIndex, capacity)): TerraGltfParticleEmitterBinding {
  return {
    nodeIndex,
    capacity,
    batchCapacity: Math.min(2, capacity),
    config: {} as TerraGltfParticleEmitterBinding['config'],
    stateBuffer: buffer,
  };
}
function frame(bindings: readonly TerraGltfParticleEmitterBinding[]): TerraGltfParticleEmitterSceneFrame {
  return {
    mode: 'particle-emitters',
    status: 'ready',
    emitters: bindings.map(item => {
      const world = [...IDENTITY];
      world[12] = item.nodeIndex * 0.25;
      return {
        nodeIndex: item.nodeIndex,
        worldMatrix: Object.freeze(world),
        stateBuffer: item.stateBuffer,
        capacity: item.capacity,
      };
    }),
  };
}
const camera = {
  viewProjection: IDENTITY,
  right: [1, 0, 0] as const,
  up: [0, 1, 0] as const,
  width: 64,
  height: 64,
};

async function rendererFor(mock: Mock, options = {}): Promise<TerraParticleBillboardRenderer> {
  return createTerraParticleBillboardRenderer(mock.device, {
    colorFormat: 'rgba8unorm',
    ...options,
  });
}

test('pipelines encode explicit alpha/additive blend and read-only depth state', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock);
  try {
    assert.equal(mock.pipelines.length, 2);
    const alpha = mock.pipelines.find(p => String(p.label).includes('alpha'))!;
    const additive = mock.pipelines.find(p => String(p.label).includes('additive'))!;
    assert.equal((alpha.depthStencil as GPUDepthStencilState).depthWriteEnabled, false);
    assert.equal((additive.depthStencil as GPUDepthStencilState).depthWriteEnabled, false);
    assert.equal((alpha.depthStencil as GPUDepthStencilState).depthCompare, 'less');
    assert.equal(Array.from((alpha.fragment as GPUFragmentState).targets ?? [])[0]?.blend?.color?.dstFactor, 'one-minus-src-alpha');
    assert.equal(Array.from((additive.fragment as GPUFragmentState).targets ?? [])[0]?.blend?.color?.dstFactor, 'one');
    const layout = (mock.pipelines[0]!.layout as { descriptor: { bindGroupLayouts: Array<{ descriptor: { entries: Array<{ buffer?: GPUBufferBindingLayout }> } }> } });
    assert.equal(layout.descriptor.bindGroupLayouts[0]!.descriptor.entries[1]!.buffer!.hasDynamicOffset, true);
    assert.ok(TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES <= 256);
  } finally {
    await renderer.dispose();
  }
  assert.equal(mock.buffers[0]!.destroyCount, 1);
});

test('two runtime emitters submit camera-facing draws with independent uniforms and blend modes', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock);
  const bindings = [binding(3, 2), binding(7, 3)];
  try {
    assert.equal(await renderer.bindScene(bindings), true);
    const result = renderer.render(frame(bindings), {} as GPUTextureView, {} as GPUTextureView, camera, new Map([
      [3, { color: [1, 0.2, 0.1, 0.5], radius: 0.1, blendMode: 'alpha' as const }],
      [7, { color: [0.1, 0.3, 2, 0.75], radius: 0.2, blendMode: 'additive' as const }],
    ]));
    assert.deepEqual(result, { mode: 'rendered', drawCalls: 2, particleInstances: 5 });
    assert.equal(mock.submits, 1);
    assert.equal(mock.writes.length, 1, 'one bounded uniform upload per render, no particle readback');
    assert.deepEqual(mock.draws.map(draw => [draw.pipeline, draw.offsets, draw.instanceCount]), [
      ['Terra particle billboard alpha blend', [0], 2],
      ['Terra particle billboard additive blend', [256], 3],
    ]);
    const first = new DataView(mock.writes[0]!.buffer, mock.writes[0]!.byteOffset, mock.writes[0]!.byteLength);
    assert.equal(first.getFloat32(64 + 12 * 4, true), 0.75);
    assert.equal(first.getFloat32(256 + 64 + 12 * 4, true), 1.75);
    assert.ok(Math.abs(first.getFloat32(176, true) - 0.1) < 1e-6);
    assert.ok(Math.abs(first.getFloat32(256 + 176, true) - 0.2) < 1e-6);
  } finally {
    await renderer.dispose();
  }
  assert.equal((bindings[0]!.stateBuffer as unknown as { destroyCount: number }).destroyCount, 0,
    'renderer does not destroy simulation-owned buffers');
  assert.equal((bindings[1]!.stateBuffer as unknown as { destroyCount: number }).destroyCount, 0);
});

test('invalid scene replacement preserves prior bindings and stale frames fail closed', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { maxEmitters: 1, maxParticles: 4 });
  const active = [binding(0, 2)];
  try {
    assert.equal(await renderer.bindScene(active), true);
    assert.equal(await renderer.bindScene([binding(0, 2), binding(1, 2)]), false);
    assert.match(renderer.reason ?? '', /emitter cap/);
    assert.equal(renderer.render(frame(active), {} as GPUTextureView, {} as GPUTextureView, camera).mode, 'rendered');

    const replaced = [binding(0, 2, stateBuffer('new state', 2))];
    assert.equal(await renderer.bindScene(replaced), true);
    const stale = renderer.render(frame(active), {} as GPUTextureView, {} as GPUTextureView, camera);
    assert.equal(stale.mode, 'fallback');
    assert.match(stale.reason ?? '', /stale frame binding/);
    assert.equal(mock.submits, 1, 'stale frame must not be submitted');
  } finally {
    await renderer.dispose();
  }
});

test('invalid camera and appearance do not submit; scene capacities refuse truncation', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { maxEmitters: 2, maxParticles: 3 });
  const bindings = [binding(0, 2), binding(1, 2)];
  const single = [binding(0, 2)];
  try {
    assert.equal(await renderer.bindScene(bindings), false);
    assert.match(renderer.reason ?? '', /particle cap/);
    assert.equal(await renderer.bindScene(single), true);
    const badCamera = { ...camera, right: [0, 0, 0] as const };
    assert.equal(renderer.render(frame(single), {} as GPUTextureView, {} as GPUTextureView, badCamera).mode, 'fallback');
    assert.equal(renderer.render(frame(single), {} as GPUTextureView, {} as GPUTextureView, camera,
      new Map([[0, { color: [20, 0, 0, 1], radius: 0.1 }]] as never)).mode, 'fallback');
    assert.equal(mock.submits, 0);
  } finally { await renderer.dispose(); }
});

test('device loss during deferred bind-group validation prevents publishing candidate bindings', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock);
  mock.deferPops();
  try {
    const bindingPromise = renderer.bindScene([binding(0, 1)]);
    for (let i = 0; i < 20 && mock.popCount === 0; i += 1) await Promise.resolve();
    assert.equal(mock.popCount, 4, 'factory scopes plus both candidate binding scopes must be closed synchronously');
    mock.lose();
    mock.resolvePops();
    assert.equal(await bindingPromise, false);
    await Promise.resolve();
    assert.equal(renderer.status, 'device-lost');
    assert.equal(renderer.render(frame([binding(0, 1)]), {} as GPUTextureView, {} as GPUTextureView, camera).mode, 'fallback');
    assert.equal(mock.submits, 0);
  } finally {
    mock.resolvePops();
    await renderer.dispose();
  }
});

test('shader compilation diagnostics reject setup before allocating uniform storage', async () => {
  const mock = makeMock({ failShader: true });
  await assert.rejects(rendererFor(mock), /fixture shader diagnostic/);
  assert.equal(mock.buffers.length, 0);
  assert.equal(mock.scopes.length, 0);
});

test('batched sort planner shares stages while assigning disjoint per-emitter ranges', () => {
  const capacities = [...new Array(31).fill(129), 97];
  const plan = planTerraParticleBillboardSort(capacities);
  const oldPerEmitterDispatches = capacities.reduce((sum, capacity) =>
    sum + 1 + planTerraParticleBillboardSort([capacity]).stages.length, 0);
  assert.equal(plan.dispatchCount, 37, 'one key dispatch and 36 common 256-item stages');
  assert.equal(oldPerEmitterDispatches, 1176, 'unbatched baseline for this legal distribution');
  assert.equal(plan.workgroupsX, 4);
  assert.equal(plan.emitters.length, 32);
  assert.equal(plan.emitters[0]!.itemOffset, 0);
  assert.equal(plan.emitters[1]!.itemOffset, 256);
  assert.equal(plan.emitters[31]!.itemOffset, 31 * 256);
  assert.equal(plan.emitters[31]!.sortCount, 128);
  assert.equal(plan.emitters[0]!.particleOffset, 0);
  assert.equal(plan.emitters[31]!.particleOffset, 31 * 129);
  for (let index = 1; index < plan.emitters.length; index += 1) {
    const prior = plan.emitters[index - 1]!;
    const current = plan.emitters[index]!;
    assert.equal(current.itemOffset, prior.itemOffset + prior.sortCount);
    assert.equal(current.particleOffset, prior.particleOffset + prior.capacity);
  }
  assert.ok(plan.totalScratchBytes < TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES);
  assert.throws(() => planTerraParticleBillboardSort(new Array(33).fill(1)), /emitter hard limit/);
  assert.throws(() => planTerraParticleBillboardSort([4096, 1]), /aggregate particle hard limit/);
});

test('GPU sort oracle is far-to-near, preserves stable ties, and moves inactive/out-of-clip entries last', () => {
  assert.deepEqual(sortTerraParticleBillboardDepthsCpu([0.2, 0.8, 0.8, null, 1.2]), [1, 2, 0, 3, 4]);
  assert.deepEqual(sortTerraParticleBillboardDepthsCpu([]), []);
  assert.throws(() => sortTerraParticleBillboardDepthsCpu(new Array(4097).fill(null)), /hard limit/);
  assert.throws(() => sortTerraParticleBillboardDepthsCpu([Number.NaN]), /finite Float32/);
});

test('opt-in sorting uses bounded GPU key and bitonic dispatches for alpha only', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { depthSortAlpha: true, maxSortingBytes: 4096 });
  const bindings = [binding(4, 3), binding(9, 2), binding(11, 1)];
  try {
    assert.equal(renderer.depthSortAlpha, true);
    assert.equal(await renderer.bindScene(bindings), true);
    assert.equal(renderer.sortingBytes, 1856);
    assert.equal(mock.buffers.length, 6, 'uniform, fallback, then shared snapshot/items/metadata/params');
    const result = renderer.render(frame(bindings), {} as GPUTextureView, {} as GPUTextureView, camera, new Map([
      [4, { color: [1, 0, 0, 0.5], radius: 0.1, blendMode: 'alpha' as const }],
      [9, { color: [0, 0, 1, 0.5], radius: 0.1, blendMode: 'additive' as const }],
      [11, { color: [0, 1, 0, 0.5], radius: 0.1, blendMode: 'alpha' as const }],
    ]));
    assert.equal(result.mode, 'rendered');
    assert.equal(mock.dispatches.length, 4, 'capacity 3 pads to 4: one key pass plus three bitonic stages; additive skips sort');
    assert.ok(mock.dispatches.every(dispatch => dispatch.groups === 1 && dispatch.groupsY === 3),
      'each stage dispatch uses one workgroup row per emitter');
    assert.equal(mock.copies.length, 2, 'only alpha emitter states are snapshotted for sorting');
    assert.deepEqual(mock.copies.map(copy => [copy.srcOffset, copy.dstOffset, copy.size]), [
      [0, 0, 3 * 48], [0, 5 * 48, 1 * 48],
    ]);
    assert.deepEqual(mock.dispatches.map(dispatch => dispatch.pipeline), [
      'Terra particle depth key generation',
      'Terra particle bitonic sort stage',
      'Terra particle bitonic sort stage',
      'Terra particle bitonic sort stage',
    ]);
    const uniforms = new DataView(mock.writes[0]!.buffer, mock.writes[0]!.byteOffset, mock.writes[0]!.byteLength);
    assert.equal(uniforms.getUint32(180, true), 1);
    assert.equal(uniforms.getUint32(256 + 180, true), 0);
    assert.equal(uniforms.getUint32(256 + 184, true), 0, 'additive emitter does not consume a sorted range');
    assert.equal(uniforms.getUint32(512 + 184, true), 6, 'third emitter uses its own item range');
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(4), renderer.getSortedItemsBufferForDiagnostics(11),
      'alpha emitters share storage but are separated by independent offsets');
    assert.equal(mock.submits, 1, 'sort and render share one queue submission');
  } finally { await renderer.dispose(); }
});

test('optional timestamp capture brackets GPU sorting and render passes', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { depthSortAlpha: true });
  const bindings = [binding(0, 3)];
  try {
    assert.equal(await renderer.bindScene(bindings), true);
    const capture = { querySet: {} as GPUQuerySet, resolveBuffer: { size: 32, usage: 0x0200 | 0x04 } as GPUBuffer };
    const result = renderer.render(frame(bindings), {} as GPUTextureView, {} as GPUTextureView, camera,
      new Map([[0, { color: [1,1,1,0.5] as const, radius: 0.1, blendMode: 'alpha' as const }]]), capture);
    assert.equal(result.mode, 'rendered');
    assert.equal(mock.resolveCount, 1);
    assert.equal(mock.submits, 1);
    assert.equal(mock.passTimestampWrites.length, 5, 'four compute passes plus one render pass');
    assert.deepEqual(mock.passTimestampWrites[0], {
      querySet: capture.querySet, beginningOfPassWriteIndex: 0,
    });
    assert.deepEqual(mock.passTimestampWrites[1], { querySet: capture.querySet });
    assert.deepEqual(mock.passTimestampWrites[2], { querySet: capture.querySet });
    assert.deepEqual(mock.passTimestampWrites[3], {
      querySet: capture.querySet, endOfPassWriteIndex: 1,
    });
    assert.deepEqual(mock.passTimestampWrites[4], {
      querySet: capture.querySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3,
    });
    const invalid = renderer.render(frame(bindings), {} as GPUTextureView, {} as GPUTextureView, camera, new Map(), {
      ...capture, resolveBuffer: { size: 24, usage: 0x0200 | 0x04 } as GPUBuffer,
    });
    assert.equal(invalid.mode, 'fallback');
    assert.match(invalid.reason ?? '', /32-byte/);
    assert.equal(mock.submits, 1);
  } finally { await renderer.dispose(); }
});

test('maximum supported sorting work has 79 dispatches and stays under the 1 MiB cap', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { depthSortAlpha: true });
  const maximum = [binding(0, 4096)];
  try {
    assert.equal(await renderer.bindScene(maximum), true);
    assert.equal(renderer.sortingBytes, 4096 * 16 + 4096 * 48 + 144 + 79 * 256,
      'shared scratch includes item ranges, copied state, emitter metadata, and dispatch parameters');
    assert.equal(renderer.sortingBytes < TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES, true);
    assert.equal(renderer.render(frame(maximum), {} as GPUTextureView, {} as GPUTextureView, camera).mode, 'rendered');
    assert.equal(mock.dispatches.length, 79);
    assert.ok(mock.dispatches.every(dispatch => dispatch.groups === 64));
  } finally { await renderer.dispose(); }
});

test('sorting options and scene allocation fail closed at the hard byte cap', async () => {
  assert.equal(TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES, 1024 * 1024);
  const mock = makeMock();
  const renderer = await rendererFor(mock, { depthSortAlpha: true, maxSortingBytes: 64 });
  try {
    assert.equal(await renderer.bindScene([binding(0, 4)]), false);
    assert.match(renderer.reason ?? '', /sorting byte cap/);
    assert.equal(renderer.sortingBytes, 0);
    assert.equal(mock.buffers.filter(buffer => buffer.label.includes('particle billboard shared')).length, 0,
      'capacity is checked before allocating candidate shared scratch buffers');
  } finally { await renderer.dispose(); }
  await assert.rejects(rendererFor(makeMock(), { maxSortingBytes: TERRA_PARTICLE_BILLBOARD_MAX_SORTING_BYTES + 1 }), /maxSortingBytes/);
});




test('soft particles require opt-in, a bound exact depth view, and read-only attachment usage', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { softDepthFade: true, depthFormat: 'depth32float', maxEmitters: 1, maxParticles: 2 });
  const emitter = binding(0, 2);
  const scene = frame([emitter]);
  const colorView = { kind: 'color' } as unknown as GPUTextureView;
  const depthView = { kind: 'depth' } as unknown as GPUTextureView;
  const appearance = new Map([[0, { color: [1, 0.2, 0.1, 0.8] as const, radius: 0.1, softDepthFadeRange: 0.05 }]]);
  try {
    assert.equal(await renderer.bindScene([emitter]), true);
    assert.equal(renderer.softDepthFade, true);
    const unbound = renderer.render(scene, colorView, depthView, camera, appearance);
    assert.equal(unbound.mode, 'fallback');
    assert.match(unbound.reason ?? '', /exact bound depth view/);
    assert.equal(mock.submits, 0);

    assert.equal(await renderer.bindSoftDepthView(depthView), true);
    const mismatched = renderer.render(scene, colorView, { kind: 'other-depth-view' } as unknown as GPUTextureView, camera, appearance);
    assert.equal(mismatched.mode, 'fallback');
    assert.equal(mock.submits, 0);

    const rendered = renderer.render(scene, colorView, depthView, camera, appearance);
    assert.equal(rendered.mode, 'rendered');
    assert.equal(mock.submits, 1);
    const pass = mock.renderPassDescriptors.at(-1)!;
    const depthAttachment = pass.depthStencilAttachment as Record<string, unknown>;
    assert.equal(depthAttachment.view, depthView);
    assert.equal(depthAttachment.depthReadOnly, true);
    assert.equal('depthLoadOp' in depthAttachment, false);
    assert.equal('depthStoreOp' in depthAttachment, false);
    assert.equal(mock.draws.at(-1)?.pipeline, 'Terra particle soft alpha blend');
    const sampledView = mock.bindGroupDescriptors.find(group => group.label === 'Terra particle soft depth input')!
      .entries as Array<{ resource: unknown }>;
    assert.equal(sampledView[0]?.resource, depthView);

    const aliasedColor = renderer.render(scene, depthView, depthView, camera, appearance);
    assert.equal(aliasedColor.mode, 'fallback');
    const invalidRange = renderer.render(scene, colorView, depthView, camera,
      new Map([[0, { color: [1, 1, 1, 1] as const, radius: 0.1, softDepthFadeRange: 0 }]]));
    assert.equal(invalidRange.mode, 'fallback');
    assert.equal(mock.submits, 1);

    await renderer.clearSoftDepthView();
    const cleared = renderer.render(scene, colorView, depthView, camera, appearance);
    assert.equal(cleared.mode, 'fallback');
  } finally {
    await renderer.dispose();
  }
});

test('soft depth fade cannot be requested from the unchanged baseline renderer', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { maxEmitters: 1, maxParticles: 2 });
  const emitter = binding(0, 2);
  try {
    assert.equal(await renderer.bindScene([emitter]), true);
    const result = renderer.render(frame([emitter]), {} as GPUTextureView, {} as GPUTextureView, camera,
      new Map([[0, { color: [1, 1, 1, 1] as const, radius: 0.1, softDepthFadeRange: 0.1 }]]));
    assert.equal(result.mode, 'fallback');
    assert.match(result.reason ?? '', /was not enabled/);
    assert.equal(mock.submits, 0);
    const additive = renderer.render(frame([emitter]), {} as GPUTextureView, {} as GPUTextureView, camera);
    assert.equal(additive.mode, 'rendered');
    assert.equal(mock.renderPassDescriptors.at(-1)?.depthStencilAttachment !== undefined, true);
  } finally {
    await renderer.dispose();
  }
});




test('soft-depth bind scopes close before await and device loss prevents publishing the sampled view', async () => {
  const mock = makeMock();
  const renderer = await rendererFor(mock, { softDepthFade: true, depthFormat: 'depth32float' });
  try {
    mock.deferPops();
    const pending = renderer.bindSoftDepthView({ kind: 'lost-depth' } as unknown as GPUTextureView);
    assert.equal(mock.scopes.length, 0);
    assert.equal(mock.popCount >= 2, true);
    mock.lose();
    mock.resolvePops();
    assert.equal(await pending, false);
    assert.match(renderer.reason ?? '', /device was lost/);
  } finally {
    mock.resolvePops();
    await renderer.dispose();
  }
  await assert.rejects(rendererFor(makeMock(), { softDepthFade: true, depthFormat: 'depth24plus-stencil8' }),
    /sampleable depth/);
});

test('capacity byte arithmetic is exact and bounded', () => {
  assert.equal(terraParticleBillboardStateBytes(0), 0);
  assert.equal(terraParticleBillboardStateBytes(4), 4 * 48);
  assert.throws(() => terraParticleBillboardStateBytes(4097), /hard limit/);
});
