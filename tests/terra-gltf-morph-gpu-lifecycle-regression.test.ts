import assert from 'node:assert/strict';
import test from 'node:test';
import { createGltfGpuMorphDeformer, type GltfGpuMorphSource } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';

const source: GltfGpuMorphSource = {
  positions: new Float32Array([0, 0, 0]),
  normals: new Float32Array([0, 0, 1]),
  targets: [{ positionDeltas: new Float32Array([1, 0, 0]) }],
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function tick(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

function concurrentMock() {
  let depth = 0;
  let maxDepth = 0;
  const compilation = deferred<{ messages: never[] }>();
  const pipelineGates: Array<ReturnType<typeof deferred<{ getBindGroupLayout(): object }>>> = [];
  const buffers: Array<{ destroyed: number }> = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
    },
    pushErrorScope() { depth += 1; maxDepth = Math.max(maxDepth, depth); },
    popErrorScope() {
      if (depth <= 0) throw new Error('pop with empty scope stack');
      depth -= 1;
      return Promise.resolve(null);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const tracked = { destroyed: 0 };
      buffers.push(tracked);
      return {
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { tracked.destroyed += 1; },
      };
    },
    createShaderModule() {
      return { getCompilationInfo: () => compilation.promise };
    },
    createComputePipelineAsync() {
      const gate = deferred<{ getBindGroupLayout(): object }>();
      pipelineGates.push(gate);
      return gate.promise;
    },
    createBindGroup() { return {}; },
    queue: { writeBuffer() {}, submit() {} },
    createCommandEncoder() { throw new Error('instance frame submission is not expected'); },
  } as unknown as GPUDevice;
  return {
    device,
    buffers,
    pipelineGates,
    resolveCompilation() { compilation.resolve({ messages: [] }); },
    get depth() { return depth; },
    get maxDepth() { return maxDepth; },
  };
}

async function waitForLength<T>(values: readonly T[], length: number): Promise<void> {
  for (let i = 0; i < 100 && values.length < length; i += 1) await tick();
  assert.equal(values.length, length, 'async setup reached the expected barrier');
}

test('parallel deformer factories never hold/interleave device error scopes across async compilation or pipeline creation', async () => {
  const mock = concurrentMock();
  const first = createGltfGpuMorphDeformer(mock.device, source);
  const second = createGltfGpuMorphDeformer(mock.device, source);

  // Both factories have reached the unresolved shader compilation promise.
  await tick();
  assert.equal(mock.depth, 0, 'no device-global error scope may remain open while compilation is pending');

  mock.resolveCompilation();
  await waitForLength(mock.pipelineGates, 2);
  assert.equal(mock.depth, 0, 'scope stack must be empty while the first async pipeline pair is pending');

  mock.pipelineGates[0]!.resolve({ getBindGroupLayout: () => ({}) });
  mock.pipelineGates[1]!.resolve({ getBindGroupLayout: () => ({}) });
  await waitForLength(mock.pipelineGates, 4);
  assert.equal(mock.depth, 0, 'scope stack must be empty while the second async pipeline pair is pending');

  mock.pipelineGates[2]!.resolve({ getBindGroupLayout: () => ({}) });
  mock.pipelineGates[3]!.resolve({ getBindGroupLayout: () => ({}) });
  const [a, b] = await Promise.all([first, second]);
  assert.equal(mock.depth, 0);
  assert.ok(mock.maxDepth <= 2, 'only one factory’s synchronous OOM/validation scope pair may be open at once');
  a.dispose();
  b.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
});

function failingMappedBufferDevice(failure: 'mappedRange' | 'unmap') {
  const buffers: Array<{ destroyCount: number }> = [];
  const original = new Error('primary ' + failure + ' failure');
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
    },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const tracked = { destroyCount: 0 };
      buffers.push(tracked);
      return {
        getMappedRange() {
          if (failure === 'mappedRange') throw original;
          return new ArrayBuffer(descriptor.size);
        },
        unmap() {
          if (failure === 'unmap') throw original;
        },
        destroy() { tracked.destroyCount += 1; },
      };
    },
    createShaderModule() { throw new Error('shader creation should not be reached'); },
  } as unknown as GPUDevice;
  return { device, buffers, original };
}

for (const failure of ['mappedRange', 'unmap'] as const) {
  test('deformer factory destroys the just-created mapped buffer when ' + failure + ' throws', async () => {
    const mock = failingMappedBufferDevice(failure);
    await assert.rejects(
      createGltfGpuMorphDeformer(mock.device, source),
      (error: unknown) => error instanceof Error && error.message.includes('primary ' + failure + ' failure'),
    );
    assert.equal(mock.buffers.length, 1);
    assert.equal(mock.buffers[0]!.destroyCount, 1);
  });
}

function scopedFailureDevice(options: { readonly injectOom?: boolean; readonly rejectValidationPopAt?: number }) {
  const stack: Array<{ readonly filter: string; error?: GPUError }> = [];
  const popEvents: string[] = [];
  const buffers: Array<{ destroyed: number }> = [];
  const oom: GPUError = { message: 'mock deferred OOM' } as GPUError;
  let validationPopCount = 0;
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
    },
    pushErrorScope(filter: string) { stack.push({ filter }); },
    popErrorScope() {
      const scope = stack.pop();
      if (!scope) throw new Error('pop with empty scope stack');
      popEvents.push(scope.filter);
      if (scope.filter === 'validation') {
        validationPopCount += 1;
        if (validationPopCount === options.rejectValidationPopAt) {
          return Promise.reject(new Error('mock pop promise rejected'));
        }
      }
      return Promise.resolve(scope.error ?? null);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const tracked = { destroyed: 0 };
      buffers.push(tracked);
      if (options.injectOom && buffers.length === 1) {
        const scope = [...stack].reverse().find((candidate) => candidate.filter === 'out-of-memory');
        if (scope) scope.error = oom;
      }
      return {
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { tracked.destroyed += 1; },
      };
    },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    async createComputePipelineAsync() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  } as unknown as GPUDevice;
  return {
    device,
    buffers,
    popEvents,
    stack,
    pushCallerSentinel() { stack.push({ filter: 'caller-sentinel' }); },
  };
}

test('deformer captures deferred OOM and rolls back every buffer', async () => {
  const mock = scopedFailureDevice({ injectOom: true });
  await assert.rejects(createGltfGpuMorphDeformer(mock.device, source), /mock deferred OOM/);
  assert.ok(mock.popEvents.includes('out-of-memory'), 'factory must pop an OOM error scope');
  assert.ok(mock.buffers.length > 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
  assert.equal(mock.stack.length, 0);
});

test('rejected pop promise drains only factory scopes and preserves caller sentinel', async () => {
  const mock = scopedFailureDevice({ rejectValidationPopAt: 1 });
  mock.pushCallerSentinel();
  await assert.rejects(createGltfGpuMorphDeformer(mock.device, source), /mock pop promise rejected/);
  assert.deepEqual(mock.stack.map((scope) => scope.filter), ['caller-sentinel']);
  assert.deepEqual(mock.popEvents.slice(0, 2), ['validation', 'out-of-memory']);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
});

test('rejected bind-group pop promise also leaves caller scope untouched', async () => {
  const mock = scopedFailureDevice({ rejectValidationPopAt: 2 });
  mock.pushCallerSentinel();
  await assert.rejects(createGltfGpuMorphDeformer(mock.device, source), /mock pop promise rejected/);
  assert.deepEqual(mock.stack.map((scope) => scope.filter), ['caller-sentinel']);
  assert.deepEqual(mock.popEvents, ['validation', 'out-of-memory', 'validation', 'out-of-memory']);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
});
