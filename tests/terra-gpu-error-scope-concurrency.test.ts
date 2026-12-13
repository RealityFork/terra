import assert from 'node:assert/strict';
import test from 'node:test';
import { EdgeAaGpuError, createEdgeAaGpuPass } from '../src/terra/postprocess/edge-aa-gpu.ts';
import { createTerraBloomGpuResources } from '../src/terra/postprocess/bloom-gpu.ts';
import { SsaoGpuPass } from '../src/terra/postprocess/ssao-gpu.ts';

interface Deferred<T> {
  readonly promise: Promise<T>;
  resolve(value: T): void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

interface PendingPop {
  readonly filter: GPUErrorFilter;
  readonly error: GPUError | null;
  readonly resolve: (error: GPUError | null) => void;
}

interface PendingCompilation {
  readonly label: string;
  readonly result: Deferred<GPUCompilationInfo>;
}

interface PendingPipeline {
  readonly entryPoint: string;
  readonly result: Deferred<GPUComputePipeline>;
}

function sharedMockDevice() {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 0x80, COPY_DST: 0x08, COPY_SRC: 0x04, UNIFORM: 0x40 },
  });

  const stack: GPUErrorFilter[] = [];
  const pendingPops: PendingPop[] = [];
  const compilationRequests: PendingCompilation[] = [];
  const pipelineRequests: PendingPipeline[] = [];
  const events: string[] = [];
  const buffers: { size: number; usage: number; destroyCalls: number; destroy(): void }[] = [];
  const edgeValidation = new Error('edge bind group validation') as GPUError;

  const capture = (filter: GPUErrorFilter, error: GPUError): void => {
    const targetIndex = stack.lastIndexOf(filter);
    if (targetIndex >= 0) activeErrors[targetIndex] ??= error;
  };
  const activeErrors: (GPUError | null)[] = [];

  const limits = {
    maxBufferSize: 1 << 26,
    maxUniformBufferBindingSize: 65536,
    maxStorageBufferBindingSize: 1 << 25,
    maxComputeWorkgroupsPerDimension: 65535,
    maxStorageBuffersPerShaderStage: 8,
  };

  const device = {
    limits,
    queue: { writeBuffer() {} },
    pushErrorScope(filter: GPUErrorFilter): void {
      stack.push(filter);
      activeErrors.push(null);
      events.push(`push:${filter}`);
    },
    popErrorScope(): Promise<GPUError | null> {
      const filter = stack.pop();
      assert.ok(filter, 'popErrorScope must have a matching pushed scope');
      assert.equal(filter, stack.length >= 0 ? filter : undefined);
      const error = activeErrors.pop() ?? null;
      events.push(`pop:${filter}`);
      return new Promise((resolve) => pendingPops.push({ filter, error, resolve }));
    },
    createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
      const buffer = {
        size: descriptor.size,
        usage: descriptor.usage!,
        destroyCalls: 0,
        destroy() { this.destroyCalls += 1; },
      };
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    createShaderModule(descriptor: GPUShaderModuleDescriptor): GPUShaderModule {
      const label = descriptor.label ?? '';
      return {
        getCompilationInfo(): Promise<GPUCompilationInfo> {
          assert.equal(stack.length, 0, `${label} compilation must start with no open error scopes`);
          const result = deferred<GPUCompilationInfo>();
          compilationRequests.push({ label, result });
          return result.promise;
        },
      } as unknown as GPUShaderModule;
    },
    createComputePipeline(): GPUComputePipeline {
      return { getBindGroupLayout() { return {} as GPUBindGroupLayout; } } as unknown as GPUComputePipeline;
    },
    createComputePipelineAsync(descriptor: GPUComputePipelineDescriptor): Promise<GPUComputePipeline> {
      assert.equal(stack.length, 0, 'async bloom pipeline creation must start with no open error scopes');
      const result = deferred<GPUComputePipeline>();
      pipelineRequests.push({ entryPoint: descriptor.compute?.entryPoint ?? '', result });
      return result.promise;
    },
    createBindGroup(descriptor: GPUBindGroupDescriptor): GPUBindGroup {
      if (descriptor.label === 'edge AA input/output bindings') capture('validation', edgeValidation);
      return { descriptor } as unknown as GPUBindGroup;
    },
  } as unknown as GPUDevice;

  return {
    device,
    stack,
    pendingPops,
    compilationRequests,
    pipelineRequests,
    events,
    buffers,
    edgeValidation,
  };
}

async function waitFor(predicate: () => boolean, message: string): Promise<void> {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    if (predicate()) return;
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  assert.fail(message);
}

async function releasePops(mock: ReturnType<typeof sharedMockDevice>, expected: number): Promise<void> {
  await waitFor(() => mock.pendingPops.length === expected, `expected ${expected} deferred error-scope pops`);
  const batch = mock.pendingPops.splice(0);
  for (const pending of batch) pending.resolve(pending.error);
}

test('parallel Edge AA, SSAO and bloom factories isolate shared-device error scopes', async () => {
  const mock = sharedMockDevice();
  const source = { size: 8 * 4 * 16, usage: 0x80 } as GPUBuffer;

  const edgePromise = createEdgeAaGpuPass(mock.device, { width: 2, height: 2, colorSpace: 'linear' });
  const ssaoPromise = SsaoGpuPass.create(mock.device, 2, 2);
  const bloomPromise = createTerraBloomGpuResources(mock.device, {
    width: 8,
    height: 4,
    inputFormat: 'rgba32float',
    outputFormat: 'rgba32float',
    inputBuffer: source,
    options: { threshold: 1, knee: 0.5, radius: 2, intensity: 0.75 },
  });
  const resultsPromise = Promise.allSettled([edgePromise, ssaoPromise, bloomPromise]);

  // Edge AA and bloom finish their synchronous setup scopes. SSAO starts waiting
  // on compilation with no scope open. Deferred pop promises do not keep scopes open.
  assert.equal(mock.stack.length, 0);
  assert.equal(mock.pendingPops.length, 4);
  assert.deepEqual(mock.events.slice(0, 8), [
    'push:validation', 'push:out-of-memory', 'pop:out-of-memory', 'pop:validation',
    'push:validation', 'push:out-of-memory', 'pop:out-of-memory', 'pop:validation',
  ]);
  assert.equal(mock.compilationRequests.length, 1);
  assert.equal(mock.compilationRequests[0]!.label, 'Terra SSAO compute shader');

  await releasePops(mock, 4);
  await waitFor(
    () => mock.compilationRequests.length === 2 && mock.pipelineRequests.length === 4,
    'Edge AA compilation and bloom async pipelines should all be pending',
  );
  assert.equal(mock.stack.length, 0);
  assert.deepEqual(mock.compilationRequests.map((request) => request.label).sort(), [
    'Terra SSAO compute shader',
    'edge AA compute shader',
  ].sort());
  assert.deepEqual(mock.pipelineRequests.map((request) => request.entryPoint).sort(), [
    'blurX', 'blurY', 'composite', 'downsample',
  ]);

  for (const request of mock.compilationRequests) {
    request.result.resolve({ messages: [] } as GPUCompilationInfo);
  }
  await releasePops(mock, 4);
  assert.equal(mock.stack.length, 0);

  for (const request of mock.pipelineRequests) {
    request.result.resolve({ getBindGroupLayout() { return {} as GPUBindGroupLayout; } } as unknown as GPUComputePipeline);
  }
  await releasePops(mock, 4);
  assert.equal(mock.stack.length, 0);

  const [edge, ssao, bloom] = await resultsPromise;
  assert.equal(edge.status, 'rejected');
  if (edge.status === 'rejected') {
    assert.ok(edge.reason instanceof EdgeAaGpuError);
    assert.equal(edge.reason.cause, mock.edgeValidation);
  }
  assert.equal(ssao.status, 'fulfilled', 'Edge AA validation error must not leak into SSAO scopes');
  assert.equal(bloom.status, 'fulfilled', 'Edge AA validation error must not leak into bloom scopes');
  if (ssao.status === 'fulfilled') ssao.value.dispose();
  if (bloom.status === 'fulfilled') bloom.value.dispose();
  assert.equal(mock.stack.length, 0);
  assert.equal(mock.pendingPops.length, 0);
});
