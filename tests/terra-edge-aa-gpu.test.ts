import assert from 'node:assert/strict';
import test from 'node:test';
import {
  EDGE_AA_GPU_PARAMS_BYTES,
  EDGE_AA_GPU_RGBA_STRIDE_BYTES,
  EdgeAaGpuError,
  createEdgeAaGpuPass,
  validateEdgeAaGpuConfig,
  validateEdgeAaLdrPixels,
} from '../src/terra/postprocess/edge-aa-gpu.ts';

const limits = {
  maxBufferSize: 1 << 26,
  maxUniformBufferBindingSize: 65536,
  maxStorageBufferBindingSize: 1 << 25,
  maxComputeWorkgroupsPerDimension: 65535,
  maxStorageBuffersPerShaderStage: 8,
};

test('calculates exact RGBA32F storage sizes and ceil-divided 8x8 dispatch dimensions', () => {
  const config = validateEdgeAaGpuConfig({ width: 17, height: 9, colorSpace: 'srgb' }, limits);
  assert.equal(EDGE_AA_GPU_RGBA_STRIDE_BYTES, 16);
  assert.equal(EDGE_AA_GPU_PARAMS_BYTES, 32);
  assert.equal(config.pixelCount, 153);
  assert.equal(config.bufferBytes, 153 * 16);
  assert.equal(config.workgroupsX, 3);
  assert.equal(config.workgroupsY, 2);
  assert.equal(config.colorSpace, 'srgb');
});

test('rejects malformed dimensions, unknown color space and over-budget images', () => {
  assert.throws(() => validateEdgeAaGpuConfig({ width: 0, height: 1, colorSpace: 'linear' }), EdgeAaGpuError);
  assert.throws(() => validateEdgeAaGpuConfig({ width: 1, height: 1, colorSpace: 'display-p3' as never }), /colorSpace/);
  assert.throws(() => validateEdgeAaGpuConfig({ width: 2049, height: 2049, colorSpace: 'linear' }), /pixel count exceeds/);
  assert.throws(() => validateEdgeAaGpuConfig({ width: Number.MAX_SAFE_INTEGER, height: 2, colorSpace: 'linear' }), /pixel count exceeds/);
});

test('rejects buffer and dispatch requirements that exceed device limits', () => {
  assert.throws(() => validateEdgeAaGpuConfig({ width: 4, height: 4, colorSpace: 'linear' }, { ...limits, maxBufferSize: 128 }), /maxBufferSize/);
  assert.throws(() => validateEdgeAaGpuConfig({ width: 4, height: 4, colorSpace: 'linear' }, { ...limits, maxUniformBufferBindingSize: 16 }), /maxUniformBufferBindingSize/);
  assert.throws(() => validateEdgeAaGpuConfig({ width: 4, height: 4, colorSpace: 'linear' }, { ...limits, maxStorageBufferBindingSize: 128 }), /maxStorageBufferBindingSize/);
  assert.throws(() => validateEdgeAaGpuConfig({ width: 65, height: 1, colorSpace: 'linear' }, { ...limits, maxComputeWorkgroupsPerDimension: 8 }), /maxComputeWorkgroupsPerDimension/);
  assert.throws(() => validateEdgeAaGpuConfig({ width: 4, height: 4, colorSpace: 'linear' }, { ...limits, maxStorageBuffersPerShaderStage: 1 }), /two storage buffers/);
});

test('validates packed tone-mapped LDR RGBA data before CPU upload', () => {
  validateEdgeAaLdrPixels(new Float32Array([0.2, 0.4, 0.6, 1]), 1);
  assert.throws(() => validateEdgeAaLdrPixels(new Float32Array([0, 0, 0]), 1), /configured dimensions/);
  assert.throws(() => validateEdgeAaLdrPixels(new Float32Array([0, 0, 1.1, 1]), 1), /finite and in/);
  assert.throws(() => validateEdgeAaLdrPixels(new Float32Array([0, 0, Number.NaN, 1]), 1), /finite/);
});

interface MockScope {
  readonly filter: GPUErrorFilter;
  error: GPUError | null;
}

interface MockEdgeGpu {
  readonly device: GPUDevice;
  readonly buffers: { destroyCalls: number }[];
  readonly scopes: MockScope[];
  setBufferFailure(value: { readonly index: number; readonly filter: GPUErrorFilter; readonly error: GPUError } | { readonly index: number; readonly thrown: Error }): void;
  setBindGroupError(value: { readonly filter: GPUErrorFilter; readonly error: GPUError }): void;
}

function mockEdgeGpu(): MockEdgeGpu {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 },
  });
  const scopes: MockScope[] = [];
  const buffers: { destroyCalls: number }[] = [];
  let bufferCount = 0;
  let bufferFailure: Parameters<MockEdgeGpu['setBufferFailure']>[0] | undefined;
  let bindGroupError: Parameters<MockEdgeGpu['setBindGroupError']>[0] | undefined;
  const capture = (filter: GPUErrorFilter, error: GPUError): void => {
    for (let index = scopes.length - 1; index >= 0; index -= 1) {
      if (scopes[index]!.filter === filter) {
        scopes[index]!.error ??= error;
        return;
      }
    }
  };
  const device = {
    limits,
    queue: { writeBuffer() {} },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push({ filter, error: null }); },
    async popErrorScope() { return scopes.pop()!.error; },
    createBuffer() {
      bufferCount += 1;
      if (bufferFailure?.index === bufferCount) {
        if ('thrown' in bufferFailure) throw bufferFailure.thrown;
        capture(bufferFailure.filter, bufferFailure.error);
      }
      const buffer = { destroyCalls: 0, destroy() { this.destroyCalls += 1; } };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() {
      if (bindGroupError) capture(bindGroupError.filter, bindGroupError.error);
      return {};
    },
  } as unknown as GPUDevice;
  return {
    device,
    buffers,
    scopes,
    setBufferFailure(value) { bufferFailure = value; },
    setBindGroupError(value) { bindGroupError = value; },
  };
}

async function rejectedPass(mock: MockEdgeGpu): Promise<EdgeAaGpuError> {
  try {
    await createEdgeAaGpuPass(mock.device, { width: 2, height: 2, colorSpace: 'linear' });
    assert.fail('Expected Edge AA GPU pass creation to reject.');
  } catch (error) {
    assert.ok(error instanceof EdgeAaGpuError);
    return error;
  }
}

test('detects deferred allocation OOM and destroys every created buffer', async () => {
  const mock = mockEdgeGpu();
  const oom = new Error('deferred edge AA OOM') as GPUError;
  mock.setBufferFailure({ index: 2, filter: 'out-of-memory', error: oom });

  const error = await rejectedPass(mock);

  assert.equal(error.cause, oom);
  assert.equal(mock.buffers.length, 3);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1, 1, 1]);
  assert.equal(mock.scopes.length, 0);
});

test('detects deferred bind group validation and cleans up partial resources', async () => {
  const mock = mockEdgeGpu();
  const validation = new Error('deferred binding validation') as GPUError;
  mock.setBindGroupError({ filter: 'validation', error: validation });

  const error = await rejectedPass(mock);

  assert.equal(error.cause, validation);
  assert.equal(mock.buffers.length, 3);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1, 1, 1]);
  assert.equal(mock.scopes.length, 0);
});

test('retains synchronous allocation failure as cause and balances scopes', async () => {
  const mock = mockEdgeGpu();
  const thrown = new Error('synchronous buffer creation failure');
  mock.setBufferFailure({ index: 2, thrown });

  const error = await rejectedPass(mock);

  assert.equal(error.cause, thrown);
  assert.equal(mock.buffers.length, 1);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1]);
  assert.equal(mock.scopes.length, 0);
});

test('parallel factories pop both scopes before awaiting independent shader compilations', async () => {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 },
  });
  const scopes: MockScope[] = [];
  const buffers: Array<{ id: number; destroyCalls: number }> = [];
  const compilations: Array<{ resolve(info: GPUCompilationInfo): void }> = [];
  let signalBothCreated!: () => void;
  const bothCreated = new Promise<void>((resolve) => { signalBothCreated = resolve; });
  let nextBufferId = 0;
  const capture = (filter: GPUErrorFilter, error: GPUError): void => {
    for (let index = scopes.length - 1; index >= 0; index -= 1) {
      if (scopes[index]!.filter === filter) {
        scopes[index]!.error ??= error;
        return;
      }
    }
  };
  const device = {
    limits,
    queue: { writeBuffer() {} },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push({ filter, error: null }); },
    popErrorScope() { return Promise.resolve(scopes.pop()!.error); },
    createBuffer() {
      const buffer = {
        id: ++nextBufferId,
        destroyCalls: 0,
        destroy() { this.destroyCalls += 1; },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      let resolve!: (info: GPUCompilationInfo) => void;
      const info = new Promise<GPUCompilationInfo>((done) => { resolve = done; });
      compilations.push({ resolve });
      if (compilations.length === 2) signalBothCreated();
      return { getCompilationInfo() { return info; } };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      const firstBinding = descriptor.entries[0]!.resource as { buffer: { id: number } };
      if (firstBinding.buffer.id === 4) {
        capture('validation', new Error('second factory validation') as GPUError);
      }
      return {};
    },
  } as unknown as GPUDevice;

  const firstFactory = createEdgeAaGpuPass(device, { width: 2, height: 2, colorSpace: 'linear' });
  const secondFactory = createEdgeAaGpuPass(device, { width: 2, height: 2, colorSpace: 'linear' });
  await bothCreated;
  assert.equal(scopes.length, 0, 'both synchronous allocation scopes must be popped before compilation waits');

  compilations[1]!.resolve({ messages: [] } as GPUCompilationInfo);
  const secondResult = await Promise.allSettled([secondFactory]);
  assert.equal(secondResult[0]!.status, 'rejected');
  if (secondResult[0]!.status !== 'rejected') assert.fail('second factory should receive its own validation error');
  assert.ok(secondResult[0]!.reason instanceof EdgeAaGpuError);
  assert.equal(secondResult[0]!.reason.cause instanceof Error, true);
  assert.match((secondResult[0]!.reason.cause as Error).message, /second factory validation/);
  assert.equal(scopes.length, 0);

  compilations[0]!.resolve({ messages: [] } as GPUCompilationInfo);
  const firstPass = await firstFactory;
  firstPass.dispose();
  assert.equal(scopes.length, 0);
  assert.deepEqual(buffers.map((buffer) => buffer.destroyCalls), [1, 1, 1, 1, 1, 1]);
});
