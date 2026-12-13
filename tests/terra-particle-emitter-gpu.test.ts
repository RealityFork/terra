import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleEmitterGpuSampler,
  TerraParticleEmitterGpuError,
} from '../src/terra/particles/particle-emitter-gpu.ts';

const pointConfig = {
  seed: 1,
  shape: 'point',
  origin: [0, 0, 0],
  radius: 0,
  direction: [0, 0, 1],
  speed: { min: 1, max: 2 },
  lifetime: { min: 1, max: 2 },
};

interface Deferred<T> {
  readonly promise: Promise<T>;
  resolve(value: T): void;
}

function deferred<T>(): Deferred<T> {
  let resolvePromise!: (value: T) => void;
  const promise = new Promise<T>((resolve) => { resolvePromise = resolve; });
  return { promise, resolve: resolvePromise };
}

interface MockOptions {
  readonly maxStorageBufferBindingSize?: number;
  readonly maxComputeWorkgroupsPerDimension?: number;
  readonly scopeErrors?: Readonly<Record<string, GPUError>>;
  readonly throwOnScopePush?: number;
  readonly lost?: Promise<GPUDeviceLostInfo>;
}

function makeMockDevice(options: MockOptions = {}): {
  readonly device: GPUDevice;
  readonly createdBuffers: { destroyCount: number }[];
  readonly openScopes: string[];
  readonly getSubmitCount: () => number;
} {
  const createdBuffers: { destroyCount: number }[] = [];
  const openScopes: string[] = [];
  let submitCount = 0;
  let scopePushCount = 0;
  const errors = new Map(Object.entries(options.scopeErrors ?? {}));
  const limits = {
    maxBufferSize: 1024 * 1024,
    maxStorageBufferBindingSize: options.maxStorageBufferBindingSize ?? 1024 * 1024,
    maxComputeWorkgroupsPerDimension: options.maxComputeWorkgroupsPerDimension ?? 65_535,
  };
  const fake: Record<string, unknown> = {
    limits,
    lost: options.lost ?? new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer() {},
      submit() { submitCount += 1; },
    },
    pushErrorScope(filter: string) {
      scopePushCount += 1;
      if (scopePushCount === options.throwOnScopePush) throw new Error('simulated pushErrorScope failure');
      openScopes.push(filter);
    },
    popErrorScope() {
      const filter = openScopes.pop();
      if (!filter) throw new Error('popErrorScope must have a matching pushErrorScope');
      const error = errors.get(filter);
      if (error) errors.delete(filter);
      return Promise.resolve(error);
    },
    createBuffer() {
      const state = { destroyCount: 0 };
      createdBuffers.push(state);
      return { destroy() { state.destroyCount += 1; } };
    },
    createShaderModule() {
      return { getCompilationInfo: async () => ({ messages: [] }) };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  };
  return {
    device: fake as unknown as GPUDevice,
    createdBuffers,
    openScopes,
    getSubmitCount: () => submitCount,
  };
}

test('rejects output exceeding storage binding limit before allocating GPU resources', async () => {
  const mock = makeMockDevice({ maxStorageBufferBindingSize: 47 });
  await assert.rejects(
    createTerraParticleEmitterGpuSampler(mock.device, pointConfig, 0, 1),
    TerraParticleEmitterGpuError,
  );
  assert.equal(mock.createdBuffers.length, 0);
  assert.equal(mock.openScopes.length, 0);
});

test('rejects batches exceeding dispatch workgroup limits before allocation', async () => {
  const mock = makeMockDevice({ maxComputeWorkgroupsPerDimension: 1 });
  await assert.rejects(
    createTerraParticleEmitterGpuSampler(mock.device, pointConfig, 0, 65),
    /maxComputeWorkgroupsPerDimension/,
  );
  assert.equal(mock.createdBuffers.length, 0);
});

test('captures buffer allocation out-of-memory errors and destroys partial resources', async () => {
  const mock = makeMockDevice({
    scopeErrors: {
      'out-of-memory': { message: 'simulated allocation failure' } as GPUOutOfMemoryError,
    },
  });
  await assert.rejects(
    createTerraParticleEmitterGpuSampler(mock.device, pointConfig, 0, 1),
    /emitter buffer allocation failed: simulated allocation failure/,
  );
  assert.equal(mock.createdBuffers.length, 2);
  assert.ok(mock.createdBuffers.every((buffer) => buffer.destroyCount === 1));
  assert.equal(mock.openScopes.length, 0);
});

test('captures buffer validation errors and destroys partially created buffers', async () => {
  const mock = makeMockDevice({
    scopeErrors: {
      validation: { message: 'simulated buffer validation failure' } as GPUValidationError,
    },
  });
  await assert.rejects(
    createTerraParticleEmitterGpuSampler(mock.device, pointConfig, 0, 1),
    /emitter buffer validation failed: simulated buffer validation failure/,
  );
  assert.ok(mock.createdBuffers.every((buffer) => buffer.destroyCount === 1));
  assert.equal(mock.openScopes.length, 0);
});

test('second error-scope push failure balances allocation and pipeline scopes', async () => {
  const allocation = makeMockDevice({ throwOnScopePush: 2 });
  await assert.rejects(
    createTerraParticleEmitterGpuSampler(allocation.device, pointConfig, 0, 1),
    /simulated pushErrorScope failure/,
  );
  assert.equal(allocation.openScopes.length, 0, 'allocation OOM scope is popped when validation push fails');
  assert.equal(allocation.createdBuffers.length, 0);

  const pipeline = makeMockDevice({ throwOnScopePush: 4 });
  await assert.rejects(
    createTerraParticleEmitterGpuSampler(pipeline.device, pointConfig, 0, 1),
    /simulated pushErrorScope failure/,
  );
  assert.equal(pipeline.openScopes.length, 0, 'pipeline OOM scope is popped when validation push fails');
  assert.ok(pipeline.createdBuffers.every((buffer) => buffer.destroyCount === 1));
});

test('dispose is idempotent and blocks later dispatch', async () => {
  const mock = makeMockDevice();
  const sampler = await createTerraParticleEmitterGpuSampler(mock.device, pointConfig, 0, 4);
  sampler.dispose();
  sampler.dispose();
  assert.ok(mock.createdBuffers.every((buffer) => buffer.destroyCount === 1));
  assert.throws(() => sampler.dispatch(), /has been disposed/);
  assert.equal(mock.getSubmitCount(), 0);
});

test('device loss makes an already created sampler unavailable', async () => {
  const lost = deferred<GPUDeviceLostInfo>();
  const mock = makeMockDevice({ lost: lost.promise });
  const sampler = await createTerraParticleEmitterGpuSampler(mock.device, pointConfig, 0, 4);
  lost.resolve({ reason: 'unknown', message: 'simulated loss' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.throws(() => sampler.dispatch(), /device was lost/);
  sampler.dispose();
  assert.equal(mock.getSubmitCount(), 0);
});

test('returns a usable sampler when setup scopes report no validation or allocation errors', async () => {
  const mock = makeMockDevice();
  const sampler = await createTerraParticleEmitterGpuSampler(mock.device, pointConfig, 0, 4);
  sampler.dispatch();
  assert.equal(mock.getSubmitCount(), 1);
  assert.equal(mock.openScopes.length, 0);
  sampler.dispose();
});
