import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuMorphFailClosedInstance,
  type GltfGpuMorphPassSetup,
} from '../src/terra/gltf/animation/gltf-morph-fail-closed.ts';
import type { GltfGpuMorphSource } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';

interface MockBuffer {
  readonly label: string;
  readonly size: number;
  destroyed: boolean;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

function source(overrides: Partial<GltfGpuMorphSource> = {}): GltfGpuMorphSource {
  return {
    positions: new Float32Array([0, 0, 0]),
    normals: new Float32Array([0, 0, 1]),
    targets: [{ positionDeltas: new Float32Array([2, 0, 0]) }],
    ...overrides,
  };
}

function mockDevice(options: { readonly failBindGroup?: boolean; readonly deferredCompilation?: boolean } = {}) {
  const events: string[] = [];
  const buffers: Array<MockBuffer & { readonly usage: number }> = [];
  let createBufferCalls = 0;
  let resolveCompilation!: () => void;
  const compilationGate = options.deferredCompilation
    ? new Promise<void>((resolve) => { resolveCompilation = resolve; })
    : Promise.resolve();
  let resolveLost!: (value: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    lost,
    queue: {
      writeBuffer() { events.push('writeBuffer'); },
      submit() { events.push('submit'); },
    },
    pushErrorScope(kind: string) { events.push('push:' + kind); },
    async popErrorScope() { events.push('pop'); return null; },
    createBuffer(descriptor: { label: string; size: number; usage: number }) {
      createBufferCalls += 1;
      const item = {
        label: descriptor.label,
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: false,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { item.destroyed = true; events.push('destroy:' + descriptor.label); },
      };
      buffers.push(item);
      return item;
    },
    createShaderModule() {
      return {
        async getCompilationInfo() {
          await compilationGate;
          return { messages: [] };
        },
      };
    },
    async createComputePipelineAsync() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() {
      if (options.failBindGroup) throw new Error('bind group failed');
      return {};
    },
    createCommandEncoder() {
      events.push('encoder');
      return {
        copyBufferToBuffer() { events.push('copyStatus'); },
        beginComputePass(descriptor?: GPUComputePassDescriptor) {
          events.push(descriptor?.label ?? 'compute');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() { events.push('dispatch'); },
            end() { events.push('computeEnd'); },
          };
        },
        beginRenderPass() {
          events.push('beginRenderPass');
          return {
            setPipeline() { events.push('setPipeline'); },
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setStencilReference() {},
            setBlendConstant() {},
            drawIndexedIndirect() { events.push('drawIndexedIndirect'); },
            end() { events.push('renderEnd'); },
          };
        },
        finish() { events.push('finish'); return {}; },
      };
    },
  } as unknown as GPUDevice;
  return {
    device,
    events,
    buffers,
    get createBufferCalls() { return createBufferCalls; },
    lose: () => resolveLost({ reason: 'unknown', message: 'device lost' }),
    resolveCompilation: () => resolveCompilation?.(),
  };
}

const renderPass = {
  colorAttachments: [{
    view: {} as GPUTextureView,
    loadOp: 'clear' as const,
    storeOp: 'store' as const,
    clearValue: { r: 0, g: 0, b: 0, a: 1 },
  }],
};

test('same command buffer orders status gate before wrapper-owned indirect draw', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphFailClosedInstance(mock.device, source(), {
    drawArgs: { indexCount: 3, firstIndex: 2, baseVertex: -1, firstInstance: 0 },
  });
  const callbackMethods: string[] = [];
  instance.submitFrame([0], renderPass, (state: GltfGpuMorphPassSetup) => {
    state.setPipeline({} as GPURenderPipeline);
    callbackMethods.push('configured');
  });

  const events = mock.events;
  const ordered = [
    'clear morph validation status',
    'morph POSITION and NORMAL targets',
    'copyStatus',
    'suppress draw on any morph status',
    'beginRenderPass',
    'setPipeline',
    'drawIndexedIndirect',
    'renderEnd',
    'writeBuffer',
    'submit',
  ].map((label) => events.indexOf(label));
  assert.ok(ordered.every((index) => index >= 0));
  assert.deepEqual(ordered, [...ordered].sort((a, b) => a - b));
  assert.deepEqual(callbackMethods, ['configured']);
  assert.equal(events.filter((event) => event === 'drawIndexedIndirect').length, 1);
  assert.equal(mock.buffers.find((buffer) => buffer.label.includes('indirect args'))?.size, 20);
  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('rejects nonzero indirect firstInstance unless the optional feature is enabled', async () => {
  const mock = mockDevice();
  await assert.rejects(
    createGltfGpuMorphFailClosedInstance(mock.device, source(), {
      drawArgs: { indexCount: 3, firstInstance: 1 },
    }),
    /requires the indirect-first-instance device feature/,
  );
  assert.equal(mock.createBufferCalls, 0);
});

test('callback failure ends but does not submit a partially configured frame', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphFailClosedInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  const writes = mock.events.filter((event) => event === 'writeBuffer').length;
  const submits = mock.events.filter((event) => event === 'submit').length;

  assert.throws(() => instance.submitFrame([0], renderPass, () => { throw new Error('state setup failed'); }), /state setup failed/);

  assert.equal(mock.events.filter((event) => event === 'writeBuffer').length, writes);
  assert.equal(mock.events.filter((event) => event === 'submit').length, submits);
  assert.equal(mock.events.at(-1), 'renderEnd');
  instance.submitFrame([0], renderPass, () => {});
  assert.equal(mock.events.filter((event) => event === 'submit').length, submits + 1);
  instance.dispose();
});

test('defers dispose from pass setup until indirect frame submission completes', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphFailClosedInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  instance.submitFrame([0], renderPass, () => {
    instance.dispose();
    assert.throws(() => instance.submitFrame([0], renderPass, () => {}), /disposed/);
  });
  const submit = mock.events.lastIndexOf('submit');
  const destroy = mock.events.findIndex((event) => event.startsWith('destroy:'));
  assert.ok(submit >= 0 && destroy > submit);
  assert.throws(() => instance.submitFrame([0], renderPass, () => {}), /disposed/);
});

test('preflights aggregate memory and weights before GPU submission', async () => {
  const mock = mockDevice();
  await assert.rejects(
    createGltfGpuMorphFailClosedInstance(mock.device, source(), { drawArgs: { indexCount: 3 }, maxGpuBufferBytes: 171 }),
    /maxGpuBufferBytes/,
  );
  assert.equal(mock.createBufferCalls, 0);

  const instance = await createGltfGpuMorphFailClosedInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  assert.throws(() => instance.submitFrame([Number.NaN], renderPass, () => {}), /finite Float32/);
  assert.equal(mock.events.filter((event) => event === 'submit').length, 0);
  instance.dispose();
});

test('rolls back gate buffers and deformer if scoped bind-group creation fails', async () => {
  const mock = mockDevice({ failBindGroup: true });
  await assert.rejects(
    createGltfGpuMorphFailClosedInstance(mock.device, source(), { drawArgs: { indexCount: 3 } }),
    /bind group failed/,
  );
  assert.ok(mock.buffers.length > 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  assert.ok(mock.events.filter((event) => event === 'push:out-of-memory').length >= 1);
  assert.equal(
    mock.events.filter((event) => event.startsWith('push:')).length,
    mock.events.filter((event) => event === 'pop').length,
  );
});

test('device loss rejects submissions and explicit dispose releases all owned buffers', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphFailClosedInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  mock.lose();
  await Promise.resolve();
  assert.throws(
    () => instance.submitFrame([0], renderPass, () => {}),
    /GPU device is lost/,
  );
  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('setup failure after device loss cleans all resources', async () => {
  const mock = mockDevice({ deferredCompilation: true });
  const creating = createGltfGpuMorphFailClosedInstance(mock.device, source(), { drawArgs: { indexCount: 3 } });
  await Promise.resolve();
  mock.lose();
  mock.resolveCompilation();
  await assert.rejects(creating, /device was lost|device is lost/);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});
