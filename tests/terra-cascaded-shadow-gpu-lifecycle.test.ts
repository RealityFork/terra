import assert from 'node:assert/strict';
import test from 'node:test';
import { createCascadedDirectionalShadowMaps } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';

const limits = {
  maxTextureDimension2D: 8192,
  maxUniformBufferBindingSize: 65536,
  maxSampledTexturesPerShaderStage: 16,
  maxSamplersPerShaderStage: 16,
  maxBindingsPerBindGroup: 1000,
};

type Globals = {
  shader: typeof globalThis.GPUShaderStage | undefined;
  texture: typeof globalThis.GPUTextureUsage | undefined;
  buffer: typeof globalThis.GPUBufferUsage | undefined;
};

function installGpuGlobals(): Globals {
  const previous: Globals = {
    shader: globalThis.GPUShaderStage,
    texture: globalThis.GPUTextureUsage,
    buffer: globalThis.GPUBufferUsage,
  };
  Object.assign(globalThis, {
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
    GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
  });
  return previous;
}

function restoreGpuGlobals(previous: Globals): void {
  Object.assign(globalThis, {
    GPUShaderStage: previous.shader,
    GPUTextureUsage: previous.texture,
    GPUBufferUsage: previous.buffer,
  });
}

function mockGpu(options: {
  readonly deferredPops?: boolean;
  readonly throwOnPushCall?: number;
  readonly rejectPopFilter?: GPUErrorFilter;
  readonly errorOnPopFilter?: GPUErrorFilter;
} = {}) {
  const scopes: GPUErrorFilter[] = [];
  const popFilters: GPUErrorFilter[] = [];
  const pendingPops: Array<{
    readonly filter: GPUErrorFilter;
    readonly resolve: (error: GPUError | null) => void;
    readonly reject: (error: unknown) => void;
  }> = [];
  const textureRecords: Array<{ destroyCalls: number }> = [];
  const bufferRecords: Array<{ destroyCalls: number }> = [];
  let pushCalls = 0;
  let lostResolve!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { lostResolve = resolve; });

  const device = {
    limits,
    lost,
    pushErrorScope(filter: GPUErrorFilter) {
      pushCalls += 1;
      if (options.throwOnPushCall === pushCalls) throw new Error('simulated push failure');
      scopes.push(filter);
    },
    popErrorScope() {
      const filter = scopes.pop();
      if (filter === undefined) throw new Error('scope underflow');
      popFilters.push(filter);
      if (options.deferredPops) {
        return new Promise<GPUError | null>((resolve, reject) => {
          pendingPops.push({ filter, resolve, reject });
        });
      }
      if (options.rejectPopFilter === filter) return Promise.reject(new Error('simulated pop rejection'));
      return Promise.resolve(options.errorOnPopFilter === filter
        ? ({ message: 'simulated validation failure' } as GPUValidationError)
        : null);
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createSampler: () => ({}),
    createTexture: () => {
      const record = { destroyCalls: 0 };
      textureRecords.push(record);
      return {
        createView: () => ({} as GPUTextureView),
        destroy: () => { record.destroyCalls += 1; },
      } as GPUTexture;
    },
    createBuffer: (descriptor: GPUBufferDescriptor) => {
      const record = { destroyCalls: 0 };
      bufferRecords.push(record);
      return {
        size: descriptor.size,
        destroy: () => { record.destroyCalls += 1; },
      } as GPUBuffer;
    },
    createBindGroup: () => ({}),
    queue: { writeBuffer() {}, submit() {} },
    createCommandEncoder: () => ({
      beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, draw() {}, end() {} }),
      finish: () => ({} as GPUCommandBuffer),
    }),
  } as unknown as GPUDevice;

  return {
    device,
    scopes,
    popFilters,
    pendingPops,
    textureRecords,
    bufferRecords,
    resolvePop(filter: GPUErrorFilter, error: GPUError | null = null) {
      const index = pendingPops.findIndex(item => item.filter === filter);
      assert.notEqual(index, -1, 'pending pop for ' + filter);
      pendingPops.splice(index, 1)[0]!.resolve(error);
    },
    rejectPop(filter: GPUErrorFilter, error: unknown = new Error('simulated pop rejection')) {
      const index = pendingPops.findIndex(item => item.filter === filter);
      assert.notEqual(index, -1, 'pending pop for ' + filter);
      pendingPops.splice(index, 1)[0]!.reject(error);
    },
    lose() {
      lostResolve({ message: 'mock device lost', reason: 'unknown' } as GPUDeviceLostInfo);
    },
  };
}

const options = { width: 16, height: 8, cascadeCount: 2 };

test('deferred validation error rolls back all candidates after both scopes were popped LIFO before await', async () => {
  const gpu = mockGpu({ deferredPops: true });
  const previous = installGpuGlobals();
  try {
    const creation = createCascadedDirectionalShadowMaps(gpu.device, options);
    assert.deepEqual(gpu.popFilters, ['out-of-memory', 'validation']);
    assert.deepEqual(gpu.scopes, []);
    assert.equal(gpu.pendingPops.length, 2);

    const validation = { message: 'deferred validation error' } as GPUValidationError;
    gpu.resolvePop('validation', validation);
    gpu.resolvePop('out-of-memory', null);
    await assert.rejects(creation, error => {
      assert.ok(error instanceof Error);
      assert.equal(error.cause, validation);
      return true;
    });
    assert.deepEqual(gpu.textureRecords.map(item => item.destroyCalls), [1, 1]);
    assert.deepEqual(gpu.bufferRecords.map(item => item.destroyCalls), [1, 1]);
    assert.deepEqual(gpu.scopes, []);
  } finally {
    restoreGpuGlobals(previous);
  }
});

test('a rejected scope pop rolls back and preserves the caller-owned outer scope', async () => {
  const gpu = mockGpu({ deferredPops: true });
  const previous = installGpuGlobals();
  gpu.device.pushErrorScope('out-of-memory');
  try {
    const creation = createCascadedDirectionalShadowMaps(gpu.device, options);
    assert.deepEqual(gpu.popFilters, ['out-of-memory', 'validation']);
    assert.deepEqual(gpu.scopes, ['out-of-memory']);

    const rejected = new Error('validation pop promise rejected');
    gpu.rejectPop('validation', rejected);
    gpu.resolvePop('out-of-memory', null);
    await assert.rejects(creation, error => {
      assert.ok(error instanceof Error);
      assert.equal(error.cause, rejected);
      return true;
    });
    assert.deepEqual(gpu.scopes, ['out-of-memory']);
    assert.deepEqual(gpu.textureRecords.map(item => item.destroyCalls), [1, 1]);
    assert.deepEqual(gpu.bufferRecords.map(item => item.destroyCalls), [1, 1]);

    const outerPop = gpu.device.popErrorScope();
    gpu.resolvePop('out-of-memory', null);
    await outerPop;
    assert.deepEqual(gpu.scopes, []);
  } finally {
    restoreGpuGlobals(previous);
  }
});

test('a synchronous second scope-push failure drains only the helper scope and preserves the outer scope', async () => {
  const gpu = mockGpu({ throwOnPushCall: 3 });
  const previous = installGpuGlobals();
  gpu.device.pushErrorScope('out-of-memory');
  try {
    await assert.rejects(createCascadedDirectionalShadowMaps(gpu.device, options), /simulated push failure/);
    assert.deepEqual(gpu.popFilters, ['validation']);
    assert.deepEqual(gpu.scopes, ['out-of-memory']);
    assert.deepEqual(gpu.textureRecords, []);
    assert.deepEqual(gpu.bufferRecords, []);
    await gpu.device.popErrorScope();
    assert.deepEqual(gpu.scopes, []);
  } finally {
    restoreGpuGlobals(previous);
  }
});

test('successful resources reject encoding after device loss and caller destroy frees owned maps exactly once', async () => {
  const gpu = mockGpu();
  const previous = installGpuGlobals();
  try {
    const maps = await createCascadedDirectionalShadowMaps(gpu.device, options);
    assert.equal(gpu.textureRecords.length, 2);
    assert.equal(gpu.bufferRecords.length, 2);

    gpu.lose();
    await Promise.resolve();
    assert.throws(() => maps.renderCastersAndSubmit([], []), /device was lost/);

    maps.destroy();
    maps.destroy();
    assert.deepEqual(gpu.textureRecords.map(item => item.destroyCalls), [1, 1]);
    assert.deepEqual(gpu.bufferRecords.map(item => item.destroyCalls), [1, 1]);
    assert.throws(() => maps.renderCastersAndSubmit([], []), /destroyed/);
  } finally {
    restoreGpuGlobals(previous);
  }
});
