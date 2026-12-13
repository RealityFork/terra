import assert from 'node:assert/strict';
import test from 'node:test';
import { SsaoGpuPass, validateSsaoGpuSize, type SsaoGpuLimits } from '../src/terra/postprocess/ssao-gpu.ts';

const limits: SsaoGpuLimits = {
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxUniformBufferBindingSize: 64 * 1024,
  maxComputeWorkgroupsPerDimension: 65_535,
  maxStorageBuffersPerShaderStage: 8,
};

test('plans packed depth, vec4 normals, output and 8x8 dispatch sizes', () => {
  assert.deepEqual(validateSsaoGpuSize(32, 24, limits), {
    pixelCount: 768,
    depthBytes: 3_072,
    normalBytes: 12_288,
    outputBytes: 3_072,
    workgroupsX: 4,
    workgroupsY: 3,
  });
});

test('rejects invalid dimensions and the reference pixel cap', () => {
  assert.throws(() => validateSsaoGpuSize(0, 24, limits), /positive safe integers/);
  assert.throws(() => validateSsaoGpuSize(2_147_483_648, 1, limits), /pixel count exceeds limit/);
  assert.throws(() => validateSsaoGpuSize(2_049, 2_049, limits), /pixel count exceeds limit/);
});

test('rejects device buffer, uniform, workgroup and storage-slot limits', () => {
  assert.throws(() => validateSsaoGpuSize(32, 24, { ...limits, maxStorageBufferBindingSize: 4_000 }), /maxStorageBufferBindingSize/);
  assert.throws(() => validateSsaoGpuSize(32, 24, { ...limits, maxBufferSize: 10_000 }), /maxBufferSize/);
  assert.throws(() => validateSsaoGpuSize(32, 24, { ...limits, maxUniformBufferBindingSize: 128 }), /maxUniformBufferBindingSize/);
  assert.throws(() => validateSsaoGpuSize(512, 512, { ...limits, maxComputeWorkgroupsPerDimension: 10 }), /maxComputeWorkgroupsPerDimension/);
  assert.throws(() => validateSsaoGpuSize(32, 24, { ...limits, maxStorageBuffersPerShaderStage: 2 }), /three storage buffers/);
});

interface MockScope {
  readonly filter: GPUErrorFilter;
  error: GPUError | null;
}

interface MockGpu {
  readonly device: GPUDevice;
  readonly buffers: { destroyCalls: number }[];
  readonly events: string[];
  readonly uploads: ArrayBuffer[];
  readonly scopes: MockScope[];
  readonly failBufferAt?: { readonly index: number; readonly filter: GPUErrorFilter; readonly error: GPUError } | { readonly index: number; readonly thrown: Error };
  readonly bindGroupError?: { readonly filter: GPUErrorFilter; readonly error: GPUError };
  setFailBufferAt(value: MockGpu['failBufferAt']): void;
  setBindGroupError(value: MockGpu['bindGroupError']): void;
  deferScopePops(value: boolean): void;
  setFirstPipelineValidationError(error: GPUError): void;
}

function mockGpu(): MockGpu {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 },
  });
  const scopes: MockScope[] = [];
  const buffers: { destroyCalls: number }[] = [];
  const events: string[] = [];
  const uploads: ArrayBuffer[] = [];
  let bufferCount = 0;
  let failBufferAt: MockGpu['failBufferAt'];
  let bindGroupError: MockGpu['bindGroupError'];
  let deferredScopePops = false;
  let firstPipelineValidationError: GPUError | undefined;
  let pipelineCount = 0;
  const pendingScopePops: (() => void)[] = [];
  const capture = (filter: GPUErrorFilter, error: GPUError): void => {
    for (let index = scopes.length - 1; index >= 0; index -= 1) {
      if (scopes[index]!.filter === filter) {
        scopes[index]!.error ??= error;
        return;
      }
    }
  };
  const device = {
    limits: {
      maxBufferSize: limits.maxBufferSize,
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxUniformBufferBindingSize: limits.maxUniformBufferBindingSize,
      maxComputeWorkgroupsPerDimension: limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
    },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push({ filter, error: null }); },
    popErrorScope() {
      const popped = scopes.pop()!;
      if (!deferredScopePops) return Promise.resolve(popped.error);
      return new Promise<GPUError | null>((resolve) => {
        pendingScopePops.push(() => resolve(popped.error));
      });
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline() {
      pipelineCount += 1;
      if (pipelineCount === 1 && firstPipelineValidationError) {
        capture('validation', firstPipelineValidationError);
      }
      return { getBindGroupLayout() { return {}; } };
    },
    createBuffer() {
      bufferCount += 1;
      const allocation = failBufferAt;
      if (allocation && allocation.index === bufferCount) {
        if ('thrown' in allocation) throw allocation.thrown;
        capture(allocation.filter, allocation.error);
      }
      const buffer = { destroyCalls: 0, destroy() { this.destroyCalls += 1; } };
      buffers.push(buffer);
      return buffer;
    },
    createBindGroup() {
      if (bindGroupError) capture(bindGroupError.filter, bindGroupError.error);
      return {};
    },
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, data: ArrayBuffer) {
        events.push('writeBuffer');
        uploads.push(data);
      },
      submit() { events.push('submit'); },
    },
    createCommandEncoder() {
      events.push('createCommandEncoder');
      return {
        beginComputePass() {
          events.push('beginComputePass');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x: number, y: number) { events.push(`dispatch:${x}x${y}`); },
            end() { events.push('endComputePass'); },
          };
        },
        finish() { events.push('finish'); return {}; },
      };
    },
  } as unknown as GPUDevice;
  return {
    device,
    buffers,
    scopes,
    events,
    uploads,
    pendingScopePops,
    get failBufferAt() { return failBufferAt; },
    get bindGroupError() { return bindGroupError; },
    setFailBufferAt(value) { failBufferAt = value; },
    setBindGroupError(value) { bindGroupError = value; },
    deferScopePops(value) { deferredScopePops = value; },
    setFirstPipelineValidationError(error) { firstPipelineValidationError = error; },
  };
}

async function rejectedCreate(mock: MockGpu): Promise<Error> {
  try {
    await SsaoGpuPass.create(mock.device, 2, 2);
    assert.fail('Expected SSAO GPU resource creation to reject.');
  } catch (error) {
    return error as Error;
  }
}

function nestedCause(error: unknown, depth = 0): unknown {
  if (!(error instanceof Error) || depth > 4) return error;
  return error.cause === undefined ? error : nestedCause(error.cause, depth + 1);
}

test('parallel SSAO creation pops both scopes before awaiting either result', async () => {
  const mock = mockGpu();
  mock.deferScopePops(true);
  const firstScopeError = new Error('first pipeline validation error') as GPUError;
  mock.setFirstPipelineValidationError(firstScopeError);

  const firstCreate = SsaoGpuPass.create(mock.device, 2, 2);
  const secondCreate = SsaoGpuPass.create(mock.device, 2, 2);
  const firstSettled = firstCreate.then(
    (value) => ({ status: 'fulfilled' as const, value }),
    (reason: unknown) => ({ status: 'rejected' as const, reason }),
  );
  const secondSettled = secondCreate.then(
    (value) => ({ status: 'fulfilled' as const, value }),
    (reason: unknown) => ({ status: 'rejected' as const, reason }),
  );

  const releaseScopePops = async (expected: number): Promise<void> => {
    for (let attempt = 0; mock.pendingScopePops.length < expected && attempt < 20; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    assert.equal(mock.pendingScopePops.length, expected, 'all current pops should be issued before waiting');
    const ready = mock.pendingScopePops.splice(0);
    for (const release of ready) release();
  };

  await releaseScopePops(4);
  await releaseScopePops(2);
  const [first, second] = await Promise.all([firstSettled, secondSettled]);

  assert.equal(first.status, 'rejected');
  if (first.status === 'rejected') assert.equal(nestedCause(first.reason), firstScopeError);
  assert.equal(second.status, 'fulfilled');
  if (second.status === 'fulfilled') second.value.dispose();
  assert.equal(mock.scopes.length, 0);
});

test('detects deferred out-of-memory allocation errors and releases partial buffers', async () => {
  const mock = mockGpu();
  const allocationError = new Error('deferred GPU allocation failure') as GPUError;
  mock.setFailBufferAt({ index: 2, filter: 'out-of-memory', error: allocationError });

  const error = await rejectedCreate(mock);

  assert.match(error.message, /partial buffers were released/);
  assert.equal(nestedCause(error), allocationError);
  assert.equal(mock.buffers.length, 4);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1, 1, 1, 1]);
  assert.equal(mock.scopes.length, 0);
});

test('detects deferred bind group validation errors and releases all buffers', async () => {
  const mock = mockGpu();
  const validationError = new Error('deferred bind group validation failure') as GPUError;
  mock.setBindGroupError({ filter: 'validation', error: validationError });

  const error = await rejectedCreate(mock);

  assert.match(error.message, /partial buffers were released/);
  assert.equal(nestedCause(error), validationError);
  assert.equal(mock.buffers.length, 4);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1, 1, 1, 1]);
  assert.equal(mock.scopes.length, 0);
});

test('preserves synchronous allocation causes and pops both scopes after a throw', async () => {
  const mock = mockGpu();
  const thrown = new Error('synchronous createBuffer throw');
  mock.setFailBufferAt({ index: 3, thrown });

  const error = await rejectedCreate(mock);

  assert.equal(nestedCause(error), thrown);
  assert.equal(mock.buffers.length, 2);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1, 1]);
  assert.equal(mock.scopes.length, 0);
});

function validGpuInput(depth = new Float32Array(4).fill(1)): SsaoInput {
  return {
    width: 2,
    height: 2,
    depth,
    normals: new Float32Array(12),
    projection: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, -1 / 9, 0,
      0, 0, -1 / 9, 1,
    ]),
    inverseProjection: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, -9, 0,
      0, 0, -1, 1,
    ]),
  };
}

test('rejects radius and bias that overflow or underflow Float32 before any queue work', async () => {
  const mock = mockGpu();
  const pass = await SsaoGpuPass.create(mock.device, 2, 2);
  for (const options of [
    { radius: 1e100, bias: 0 },
    { radius: 1e-50, bias: 0 },
    { radius: 1, bias: 1e-50 },
    { radius: 1, bias: 0.99999999 },
  ]) {
    assert.throws(() => pass.encode(validGpuInput(), options), /Float32 packing/);
  }
  assert.deepEqual(mock.events, []);
  pass.dispose();
});

test('rejects matrix entries that overflow Float32 despite a valid double matrix pair', async () => {
  const mock = mockGpu();
  const pass = await SsaoGpuPass.create(mock.device, 2, 2);
  const input = validGpuInput();
  const projection = Float64Array.from(input.projection);
  const inverseProjection = Float64Array.from(input.inverseProjection);
  projection[0] = 1e100;
  inverseProjection[0] = 1e-100;

  assert.throws(
    () => pass.encode({ ...input, projection, inverseProjection }, { radius: 1, bias: 0 }),
    /projection\[0\].*Float32/,
  );
  assert.deepEqual(mock.events, []);
  pass.dispose();
});

test('copies SharedArrayBuffer depth before writeBuffer and preserves queue ordering', async () => {
  const mock = mockGpu();
  const pass = await SsaoGpuPass.create(mock.device, 2, 2);
  const sharedDepth = new Float32Array(new SharedArrayBuffer(4 * 4));
  sharedDepth.fill(1);
  const input = validGpuInput(sharedDepth);
  const firstResult = pass.encode(input, { radius: 1, bias: 0 });
  const secondResult = pass.encode(input, { radius: 1, bias: 0 });

  assert.equal(firstResult, pass.outputBuffer);
  assert.equal(secondResult, pass.outputBuffer);
  assert.equal(mock.uploads.length, 6);
  assert.ok(mock.uploads.every((buffer) => buffer instanceof ArrayBuffer));
  assert.deepEqual(mock.events, [
    'writeBuffer', 'writeBuffer', 'writeBuffer', 'createCommandEncoder', 'beginComputePass',
    'dispatch:1x1', 'endComputePass', 'finish', 'submit',
    'writeBuffer', 'writeBuffer', 'writeBuffer', 'createCommandEncoder', 'beginComputePass',
    'dispatch:1x1', 'endComputePass', 'finish', 'submit',
  ]);
  pass.dispose();
  pass.dispose();
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1, 1, 1, 1]);
});

