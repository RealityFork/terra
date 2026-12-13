import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraBloomGpuResources,
  TerraBloomGpuError,
  type TerraBloomGpuConfig,
} from '../src/terra/postprocess/bloom-gpu.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const options = { threshold: 1, knee: 0.5, radius: 2, intensity: 0.75 };

interface MockBuffer {
  readonly size: number;
  readonly usage: number;
  readonly label: string;
  destroyed: number;
  destroy(): void;
}

function makeDevice(overrides: {
  readonly limits?: Partial<GPUDevice['limits']>;
  readonly failBufferAt?: number;
  readonly validationError?: GPUError | null;
  readonly outOfMemoryError?: GPUError | null;
  readonly failBindGroupAt?: number;
  readonly failDestroyAt?: number;
} = {}) {
  const buffers: MockBuffer[] = [];
  const writes: { buffer: GPUBuffer; offset: number; bytes: number }[] = [];
  const passes: { label?: string; pipeline?: string; groups: number[]; dispatch?: number[] }[] = [];
  let createBufferCalls = 0;
  let createBindGroupCalls = 0;
  let destroyCalls = 0;
  let pushScopes = 0;
  let popScopes = 0;
  const scopeStack: string[] = [];
  const scopeTypes: string[] = [];
  const limits = {
    maxBufferSize: 256 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65535,
    maxStorageBuffersPerShaderStage: 8,
    ...overrides.limits,
  };
  const device = {
    limits,
    queue: {
      writeBuffer(buffer: GPUBuffer, offset: number, data: ArrayBufferView | ArrayBuffer): void {
        const bytes = data instanceof ArrayBuffer ? data.byteLength : data.byteLength;
        writes.push({ buffer, offset, bytes });
      },
    },
    pushErrorScope(type: string): void { pushScopes += 1; scopeStack.push(type); scopeTypes.push(type); },
    async popErrorScope(): Promise<GPUError | null> {
      popScopes += 1;
      const type = scopeStack.pop();
      return type === 'out-of-memory' ? overrides.outOfMemoryError ?? null : overrides.validationError ?? null;
    },
    createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
      createBufferCalls += 1;
      if (overrides.failBufferAt === createBufferCalls) throw new Error('injected createBuffer failure');
      const buffer: MockBuffer = {
        size: descriptor.size,
        usage: descriptor.usage,
        label: descriptor.label ?? '',
        destroyed: 0,
        destroy() {
          this.destroyed += 1;
          destroyCalls += 1;
          if (overrides.failDestroyAt === destroyCalls) throw new Error(`injected destroy failure ${destroyCalls}`);
        },
      };
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    createShaderModule(): GPUShaderModule { return {} as GPUShaderModule; },
    async createComputePipelineAsync(descriptor: GPUComputePipelineDescriptor): Promise<GPUComputePipeline> {
      const entryPoint = descriptor.compute?.entryPoint ?? '';
      return {
        entryPoint,
        getBindGroupLayout() { return {} as GPUBindGroupLayout; },
      } as unknown as GPUComputePipeline;
    },
    createBindGroup(): GPUBindGroup {
      createBindGroupCalls += 1;
      if (overrides.failBindGroupAt === createBindGroupCalls) throw new Error('injected createBindGroup failure');
      return {} as GPUBindGroup;
    },
  } as unknown as GPUDevice;
  return { device, buffers, writes, passes, scopeTypes, get pushScopes() { return pushScopes; }, get popScopes() { return popScopes; } };
}

function inputBuffer(size: number, usage = STORAGE): GPUBuffer {
  return { size, usage } as unknown as GPUBuffer;
}
function config(overrides: Partial<TerraBloomGpuConfig> = {}): TerraBloomGpuConfig {
  return {
    width: 8,
    height: 4,
    inputFormat: 'rgba32float',
    outputFormat: 'rgba32float',
    inputBuffer: inputBuffer(8 * 4 * 16),
    options,
    ...overrides,
  };
}
function encoderFor(passes: ReturnType<typeof makeDevice>['passes']): GPUCommandEncoder {
  return {
    beginComputePass(descriptor?: GPUComputePassDescriptor): GPUComputePassEncoder {
      const record: { label?: string; pipeline?: string; groups: number[]; dispatch?: number[] } = {
        label: descriptor?.label,
        groups: [],
      };
      passes.push(record);
      return {
        setPipeline(pipeline: GPUComputePipeline) { record.pipeline = (pipeline as unknown as { entryPoint: string }).entryPoint; },
        setBindGroup(index: number) { record.groups.push(index); },
        dispatchWorkgroups(...counts: number[]) { record.dispatch = counts; },
        end() {},
      } as unknown as GPUComputePassEncoder;
    },
  } as unknown as GPUCommandEncoder;
}

test('creates bounded RGBA32F resources and only owns its intermediates/output', async () => {
  const mock = makeDevice();
  const source = config().inputBuffer;
  const resources = await createTerraBloomGpuResources(mock.device, config({ inputBuffer: source }));
  assert.equal(resources.width, 8);
  assert.equal(resources.height, 4);
  assert.equal(resources.inputFormat, 'rgba32float');
  assert.equal(resources.outputFormat, 'rgba32float');
  assert.equal(resources.inputByteLength, 8 * 4 * 16);
  assert.equal(resources.outputByteLength, 8 * 4 * 16);
  assert.equal(resources.glowByteLength, 4 * 2 * 16);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.size), [128, 128, 128, 512, 32]);
  assert.equal(mock.writes.length, 1);
  assert.equal(mock.writes[0]?.bytes, 32);
  const params = mock.buffers.find((buffer) => buffer.label === 'Terra bloom parameters');
  assert.ok(params);
  assert.equal(params.usage, UNIFORM | COPY_DST, 'queue.writeBuffer requires COPY_DST on the uniform buffer');
  resources.dispose();
  resources.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
  assert.equal((source as unknown as MockBuffer).destroyed ?? 0, 0);
});

test('encodes reusable passes in downsample, X blur, Y blur, composite order', async () => {
  const mock = makeDevice();
  const resources = await createTerraBloomGpuResources(mock.device, config());
  const encoder = encoderFor(mock.passes);
  resources.encode(encoder);
  resources.updateOptions({ ...options, intensity: 0 });
  resources.encode(encoder);
  assert.deepEqual(mock.passes.map((pass) => pass.pipeline), [
    'downsample', 'blurX', 'blurY', 'composite',
    'downsample', 'blurX', 'blurY', 'composite',
  ]);
  assert.deepEqual(mock.passes[0]?.dispatch, [1, 1]);
  assert.deepEqual(mock.passes[3]?.dispatch, [1, 1]);
  assert.equal(mock.writes.length, 2, 'updateOptions writes a fresh 32-byte parameter block');
  assert.equal(mock.writes[1]?.bytes, 32);
  resources.dispose();
  assert.throws(() => resources.encode(encoder), TerraBloomGpuError);
  assert.throws(() => resources.updateOptions(options), TerraBloomGpuError);
});

test('rejects undersized buffers, unsupported formats and GPU limits before allocation', async () => {
  const source = inputBuffer(8 * 4 * 16 - 4);
  const smallInput = makeDevice();
  await assert.rejects(
    createTerraBloomGpuResources(smallInput.device, config({ inputBuffer: source })),
    /inputBuffer must contain/,
  );
  assert.equal(smallInput.buffers.length, 0);

  const wrongUsage = makeDevice();
  await assert.rejects(
    createTerraBloomGpuResources(wrongUsage.device, config({
      inputBuffer: inputBuffer(8 * 4 * 16, 0x04),
    })),
    /inputBuffer must have STORAGE usage/,
  );
  assert.equal(wrongUsage.buffers.length, 0);

  const badFormat = makeDevice();
  await assert.rejects(
    createTerraBloomGpuResources(badFormat.device, config({ outputFormat: 'rgba16float' as 'rgba32float' })),
    /must both be rgba32float/,
  );
  assert.equal(badFormat.buffers.length, 0);

  const limited = makeDevice({ limits: { maxStorageBufferBindingSize: 128 } });
  await assert.rejects(createTerraBloomGpuResources(limited.device, config()), /exceed device/);
  assert.equal(limited.buffers.length, 0);

  const bufferLimited = makeDevice({ limits: { maxBufferSize: 128 } });
  await assert.rejects(createTerraBloomGpuResources(bufferLimited.device, config()), /exceed device/);
  assert.equal(bufferLimited.buffers.length, 0);

  const workgroupLimited = makeDevice({ limits: { maxComputeWorkgroupsPerDimension: 1 } });
  await assert.rejects(
    createTerraBloomGpuResources(workgroupLimited.device, config({
      width: 16,
      height: 8,
      inputBuffer: inputBuffer(16 * 8 * 16),
    })),
    /dispatch exceeds maxComputeWorkgroupsPerDimension/,
  );
  assert.equal(workgroupLimited.buffers.length, 0);
});

test('partial creation failure pops validation scope and destroys only allocated buffers', async () => {
  const mock = makeDevice({ failBufferAt: 3 });
  const source = config().inputBuffer;
  await assert.rejects(createTerraBloomGpuResources(mock.device, config({ inputBuffer: source })), /injected createBuffer failure/);
  assert.equal(mock.buffers.length, 2);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1, 1]);
  assert.equal(mock.pushScopes, 2);
  assert.equal(mock.popScopes, 2);
  assert.deepEqual(mock.scopeTypes, ['validation', 'out-of-memory']);
  assert.equal((source as unknown as MockBuffer).destroyed ?? 0, 0);
});

test('OOM errors from setup allocation scopes clean up resources', async () => {
  const outOfMemoryError = { message: 'mock allocation exhausted' } as GPUError;
  const mock = makeDevice({ outOfMemoryError });
  await assert.rejects(
    createTerraBloomGpuResources(mock.device, config()),
    (error: unknown) => {
      assert.match(String(error), /mock allocation exhausted/);
      assert.equal(((error as Error).cause as GPUError).message, 'mock allocation exhausted');
      return true;
    },
  );
  assert.equal(mock.popScopes, 2);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
});

test('bind group creation failure preserves its cause and cleanup continues after destroy failure', async () => {
  const mock = makeDevice({ failBindGroupAt: 2, failDestroyAt: 1 });
  await assert.rejects(
    createTerraBloomGpuResources(mock.device, config()),
    (error: unknown) => {
      const rootCause = (error as Error).cause as Error;
      assert.equal(rootCause.message, 'injected createBindGroup failure');
      return true;
    },
  );
  assert.equal(mock.popScopes, 4, 'allocation and bind group phases each close both scopes');
  assert.equal(mock.buffers.length, 5);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1, 1, 1, 1, 1]);
});

test('WebGPU validation errors after setup clean up resources and close the scope', async () => {
  const validationError = { message: 'mock validation failure' } as GPUError;
  const mock = makeDevice({ validationError });
  await assert.rejects(
    createTerraBloomGpuResources(mock.device, config()),
    (error: unknown) => {
      assert.match(String(error), /WebGPU bloom setup failed: mock validation failure/);
      assert.equal(((error as Error).cause as GPUError).message, 'mock validation failure');
      return true;
    },
  );
  assert.equal(mock.popScopes, 2);
  assert.deepEqual(mock.scopeTypes, ['validation', 'out-of-memory']);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
});
