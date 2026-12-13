import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuSkinningDeformer,
  type GltfGpuSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';
import {
  createGltfIndirectSkinningDeformer,
  type GltfIndirectSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

type ScopeFilter = GPUErrorFilter | 'caller-owned';

interface FakeBuffer {
  readonly size: number;
  readonly usage: number;
  mapState: GPUBufferMapState;
  destroyCount: number;
  data: ArrayBuffer;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface Deferred<T> {
  readonly promise: Promise<T>;
  resolve(value: T): void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

interface MockOptions {
  readonly deferScopePops?: boolean;
  readonly throwPushFilter?: GPUErrorFilter;
  readonly reportBufferError?: { readonly index: number; readonly filter: GPUErrorFilter; readonly error: GPUError };
  readonly throwCreateBufferAt?: number;
  readonly syncPopThrowFilter?: GPUErrorFilter;
  readonly asyncPopRejectFilter?: GPUErrorFilter;
}

function mockDevice(options: MockOptions = {}) {
  const stack: ScopeFilter[] = ['caller-owned'];
  const pushes: ScopeFilter[] = [];
  const pops: ScopeFilter[] = [];
  const buffers: FakeBuffer[] = [];
  const gates = new Map<GPUErrorFilter, Deferred<GPUError | null>>();
  const pendingErrors = new Map<GPUErrorFilter, GPUError>();
  const device = {
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: { writeBuffer() {} },
    pushErrorScope(filter: GPUErrorFilter) {
      if (filter === options.throwPushFilter) throw new Error('synthetic scope push failure');
      pushes.push(filter);
      stack.push(filter);
    },
    popErrorScope(): Promise<GPUError | null> {
      const filter = stack.pop();
      if (!filter || filter === 'caller-owned') throw new Error('attempted to pop the caller-owned scope');
      pops.push(filter);
      if (filter === options.syncPopThrowFilter) throw new Error('synchronous pop failure');
      if (filter === options.asyncPopRejectFilter) return Promise.reject(new Error('asynchronous pop rejection'));
      if (options.deferScopePops) {
        let gate = gates.get(filter);
        if (!gate) {
          gate = deferred<GPUError | null>();
          gates.set(filter, gate);
        }
        return gate.promise;
      }
      return Promise.resolve(pendingErrors.get(filter) ?? null);
    },
    createBuffer(descriptor: GPUBufferDescriptor): FakeBuffer {
      if (buffers.length === options.throwCreateBufferAt) throw new Error('synthetic allocation throw');
      const buffer: FakeBuffer = {
        size: descriptor.size,
        usage: descriptor.usage,
        mapState: descriptor.mappedAtCreation ? 'mapped' : 'unmapped',
        destroyCount: 0,
        data: new ArrayBuffer(descriptor.size),
        getMappedRange() { return this.data; },
        unmap() { this.mapState = 'unmapped'; },
        destroy() { this.destroyCount += 1; },
      };
      buffers.push(buffer);
      if (options.reportBufferError?.index === buffers.length - 1) {
        pendingErrors.set(options.reportBufferError.filter, options.reportBufferError.error);
      }
      return buffer;
    },
    createShaderModule() { return {}; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  };
  return {
    device: device as unknown as GPUDevice,
    stack, pushes, pops, buffers, gates, pendingErrors,
  };
}

function directSource(): GltfGpuSkinningSource {
  return {
    positions: new Float32Array([0, 0, 0]),
    normals: new Float32Array([0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0]),
    jointCount: 1,
  };
}

function indirectSource(): GltfIndirectSkinningSource {
  return {
    ...directSource(),
    indices: new Uint16Array([0, 0, 0]),
  };
}

const factories = [
  {
    name: 'direct',
    create: (device: GPUDevice) => createGltfGpuSkinningDeformer(device, directSource()),
  },
  {
    name: 'indirect',
    create: (device: GPUDevice) => createGltfIndirectSkinningDeformer(device, indirectSource()),
  },
] as const;

function gpuError(message: string): GPUError {
  return { message } as GPUError;
}

test('both skinning factories pop validation then OOM synchronously before awaiting either result and roll back deferred OOM', async () => {
  for (const factory of factories) {
    const fake = mockDevice({
      deferScopePops: true,
      reportBufferError: { index: 5, filter: 'out-of-memory', error: gpuError('deferred allocation OOM') },
    });
    const pending = factory.create(fake.device);

    assert.deepEqual(fake.pushes, ['out-of-memory', 'validation'], factory.name);
    assert.deepEqual(fake.pops, ['validation', 'out-of-memory'], factory.name);
    assert.deepEqual(fake.stack, ['caller-owned'], 'helper scopes are already popped before awaiting');
    assert.ok(fake.buffers.every((buffer) => buffer.destroyCount === 0), 'candidate waits for scope results before cleanup');

    fake.gates.get('validation')!.resolve(null);
    fake.gates.get('out-of-memory')!.resolve(fake.pendingErrors.get('out-of-memory')!);
    await assert.rejects(pending, /out of memory: deferred allocation OOM/);
    assert.ok(fake.buffers.length > 5);
    assert.ok(fake.buffers.every((buffer) => buffer.destroyCount === 1), 'all partial candidate buffers are destroyed');
    assert.deepEqual(fake.stack, ['caller-owned']);
    assert.deepEqual(fake.pops, ['validation', 'out-of-memory'], 'no cleanup pop consumes the caller scope');
  }
});

test('both skinning factories reject deferred validation errors and clean all allocations', async () => {
  for (const factory of factories) {
    const fake = mockDevice({
      deferScopePops: true,
      reportBufferError: { index: 4, filter: 'validation', error: gpuError('deferred validation') },
    });
    const pending = factory.create(fake.device);

    assert.deepEqual(fake.pops, ['validation', 'out-of-memory']);
    fake.gates.get('validation')!.resolve(fake.pendingErrors.get('validation')!);
    fake.gates.get('out-of-memory')!.resolve(null);
    await assert.rejects(pending, /validation failed: deferred validation/);
    assert.ok(fake.buffers.every((buffer) => buffer.destroyCount === 1));
    assert.deepEqual(fake.stack, ['caller-owned']);
  }
});

test('both skinning factories preserve allocation errors while synchronously draining scopes', async () => {
  for (const factory of factories) {
    const fake = mockDevice({ throwCreateBufferAt: 5, syncPopThrowFilter: 'validation' });
    await assert.rejects(factory.create(fake.device), /synthetic allocation throw/);
    assert.deepEqual(fake.pops, ['validation', 'out-of-memory']);
    assert.deepEqual(fake.stack, ['caller-owned']);
    assert.ok(fake.buffers.length > 0);
    assert.ok(fake.buffers.every((buffer) => buffer.destroyCount === 1));
  }
});

test('both skinning factories drain the outer OOM scope when validation-scope push throws', async () => {
  for (const factory of factories) {
    const fake = mockDevice({ throwPushFilter: 'validation' });
    await assert.rejects(factory.create(fake.device), /synthetic scope push failure/);
    assert.deepEqual(fake.pushes, ['out-of-memory']);
    assert.deepEqual(fake.pops, ['out-of-memory']);
    assert.deepEqual(fake.stack, ['caller-owned']);
    assert.equal(fake.buffers.length, 0);
  }
});

test('both skinning factories drain rejected pop promises without popping caller scopes twice', async () => {
  for (const factory of factories) {
    const fake = mockDevice({ asyncPopRejectFilter: 'validation' });
    await assert.rejects(factory.create(fake.device), /asynchronous pop rejection/);
    assert.deepEqual(fake.pops, ['validation', 'out-of-memory']);
    assert.deepEqual(fake.stack, ['caller-owned']);
    assert.ok(fake.buffers.length > 0);
    assert.ok(fake.buffers.every((buffer) => buffer.destroyCount === 1));
  }
});
