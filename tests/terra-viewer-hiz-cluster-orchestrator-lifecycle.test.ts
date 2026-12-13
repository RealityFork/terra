import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerHiZStaticClusterOrchestrator } from '../src/terra/viewer/geometry/viewer-hiz-cluster-orchestrator.ts';
import type { ViewerHiZPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function installGpuConstants() {
  const oldBufferUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  const oldShaderStage = Object.getOwnPropertyDescriptor(globalThis, 'GPUShaderStage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, INDIRECT: 256, UNIFORM: 64 },
  });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { COMPUTE: 4 } });
  return () => {
    if (oldBufferUsage) Object.defineProperty(globalThis, 'GPUBufferUsage', oldBufferUsage);
    else delete (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    if (oldShaderStage) Object.defineProperty(globalThis, 'GPUShaderStage', oldShaderStage);
    else delete (globalThis as { GPUShaderStage?: unknown }).GPUShaderStage;
  };
}

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function mockDevice(options: {
  failBufferLabelOccurrence?: { label: string; occurrence: number };
  loseOnScopePop?: number;
  fences?: Array<Promise<void>>;
} = {}) {
  const buffers: Array<{ label: string; destroyCount: number }> = [];
  const labelCounts = new Map<string, number>();
  const scopes: GPUErrorFilter[] = [];
  const events: string[] = [];
  let scopePops = 0;
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  const device = {
    limits: {
      maxTextureDimension2D: 8192,
      maxBufferSize: 64 * 1024 * 1024,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxUniformBufferBindingSize: 64 * 1024,
      maxComputeWorkgroupsPerDimension: 65_535,
    },
    features: { has: () => false },
    lost,
    queue: {
      writeBuffer() { events.push('write'); },
      submit() { events.push('submit'); },
      onSubmittedWorkDone() { return options.fences?.shift() ?? Promise.resolve(); },
    },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); },
    popErrorScope() {
      assert.ok(scopes.pop(), 'error scopes must be popped in LIFO order');
      scopePops += 1;
      if (scopePops === options.loseOnScopePop) {
        resolveLost({ message: 'loss during Hi-Z setup', reason: 'unknown' } as GPUDeviceLostInfo);
      }
      return Promise.resolve(null);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const label = descriptor.label ?? '';
      const count = (labelCounts.get(label) ?? 0) + 1;
      labelCounts.set(label, count);
      if (options.failBufferLabelOccurrence?.label === label &&
          options.failBufferLabelOccurrence.occurrence === count) {
        throw new Error('injected buffer allocation failure: ' + label);
      }
      const state = { label, destroyCount: 0 };
      buffers.push(state);
      return {
        size: descriptor.size,
        usage: descriptor.usage,
        destroy() { state.destroyCount += 1; },
      };
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipeline: () => ({}),
    createBindGroup: () => ({}),
  } as unknown as GPUDevice;
  return {
    device, buffers, events,
    lose() { resolveLost({ message: 'mock device lost', reason: 'unknown' } as GPUDeviceLostInfo); },
  };
}

function mockPyramid(): ViewerHiZPyramid {
  return {
    width: 64,
    height: 64,
    totalBytes: 64 * 64 * 4,
    levels: [{ width: 64, height: 64, byteLength: 64 * 64 * 4, buffer: { size: 64 * 64 * 4 } as GPUBuffer }],
    encode(encoder) {
      const pass = encoder.beginComputePass({ label: 'mock pyramid' });
      pass.setPipeline({} as GPURenderPipeline);
      pass.setBindGroup(0, {} as GPUBindGroup);
      pass.dispatchWorkgroups(1, 1, 1);
      pass.end();
    },
    dispose() {},
  };
}

function mockEncoder(): GPUCommandEncoder {
  return {
    beginComputePass: () => ({
      setPipeline() {},
      setBindGroup() {},
      dispatchWorkgroups() {},
      end() {},
    }),
    finish: () => ({} as GPUCommandBuffer),
  } as unknown as GPUCommandEncoder;
}

const clusters = [{
  bounds: { min: [-0.2, -0.2, 0.2], max: [0.2, 0.2, 0.3] },
  draw: { indexCount: 3, firstIndex: 0 },
}];

test('a throwing clip matrix getter releases the acquired frame slot so a retry can encode', async () => {
  const restore = installGpuConstants();
  try {
    const gpu = mockDevice();
    const orchestrator = await createViewerHiZStaticClusterOrchestrator(
      gpu.device, mockPyramid(), clusters, identity, { maxFramesInFlight: 1 },
    );
    const throwingMatrix = {
      length: 16,
      get 0(): number { throw new Error('clip matrix getter failed'); },
    } as unknown as ArrayLike<number>;

    assert.throws(() => orchestrator.encode(mockEncoder(), throwingMatrix), /clip matrix getter failed/);
    assert.equal(orchestrator.inFlightFrameCount, 0);
    const frame = orchestrator.encode(mockEncoder(), identity);
    assert.equal(orchestrator.inFlightFrameCount, 1);
    await frame.discard();
    assert.equal(orchestrator.inFlightFrameCount, 0);
    orchestrator.dispose();
    assert.ok(gpu.buffers.every(buffer => buffer.destroyCount === 1));
  } finally {
    restore();
  }
});

test('dispose defers submitted slot cleanup until a rejected queue fence settles', async () => {
  const restore = installGpuConstants();
  try {
    const fence = deferred<void>();
    const gpu = mockDevice({ fences: [fence.promise] });
    const orchestrator = await createViewerHiZStaticClusterOrchestrator(
      gpu.device, mockPyramid(), clusters, identity, { maxFramesInFlight: 1 },
    );
    const frame = orchestrator.encode(mockEncoder(), identity);
    const submission = frame.submit();
    assert.equal(orchestrator.inFlightFrameCount, 1);
    orchestrator.dispose();
    assert.ok(gpu.buffers.some(buffer => buffer.destroyCount === 0));
    gpu.lose();
    await Promise.resolve();
    await Promise.resolve();
    assert.ok(gpu.buffers.every(buffer => buffer.destroyCount === 1), 'device loss releases child slot buffers');
    fence.reject(new Error('mock device loss fence'));
    await assert.rejects(submission, /mock device loss fence/);
    assert.equal(orchestrator.inFlightFrameCount, 0);
    assert.ok(gpu.buffers.every(buffer => buffer.destroyCount === 1));
    assert.throws(() => orchestrator.encode(mockEncoder(), identity), /disposed/);
  } finally {
    restore();
  }
});

test('device loss during later frame-slot scopes rejects initialization and destroys candidates', async () => {
  const restore = installGpuConstants();
  try {
    const gpu = mockDevice({ loseOnScopePop: 7 });
    await assert.rejects(
      createViewerHiZStaticClusterOrchestrator(
        gpu.device, mockPyramid(), clusters, identity, { maxFramesInFlight: 2 },
      ),
      /device loss|device lost/i,
    );
    assert.ok(gpu.buffers.length > 0);
    assert.ok(gpu.buffers.every(buffer => buffer.destroyCount === 1));
  } finally {
    restore();
  }
});

test('late frame-slot allocation failure rolls back every earlier slot buffer', async () => {
  const restore = installGpuConstants();
  try {
    const gpu = mockDevice({
      failBufferLabelOccurrence: {
        label: 'Viewer Hi-Z indirect draw metadata',
        occurrence: 2,
      },
    });
    await assert.rejects(
      createViewerHiZStaticClusterOrchestrator(
        gpu.device, mockPyramid(), clusters, identity, { maxFramesInFlight: 2 },
      ),
      /injected buffer allocation failure/,
    );
    assert.ok(gpu.buffers.length > 0);
    assert.ok(gpu.buffers.every(buffer => buffer.destroyCount === 1));
  } finally {
    restore();
  }
});
