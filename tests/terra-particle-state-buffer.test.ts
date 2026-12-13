import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraParticleSimulation, TerraParticleError } from '../src/terra/particles/particle-gpu.ts';

function mockDevice(options: {
  readonly failBufferAt?: number;
  readonly oomError?: GPUError | null;
  readonly compilationGate?: Promise<void>;
} = {}) {
  const buffers: Array<{
    descriptor: GPUBufferDescriptor;
    size: number;
    usage: number;
    destroyed: number;
    data: ArrayBuffer;
    getMappedRange(): ArrayBuffer;
    unmap(): void;
    destroy(): void;
  }> = [];
  const submissions: Array<{ commands: unknown[] }> = [];
  const errorScopes: string[] = [];
  let allocationScopeSnapshot: string[] | undefined;
  let lose!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lose = resolve; });
  let writeCount = 0;
  let compilationCalls = 0;
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
    },
    lost,
    createBuffer(descriptor: GPUBufferDescriptor) {
      allocationScopeSnapshot ??= [...errorScopes];
      if (options.failBufferAt === buffers.length + 1) throw new Error('mock buffer allocation failed');
      const buffer = {
        descriptor,
        size: descriptor.size,
        usage: descriptor.usage!,
        destroyed: 0,
        data: new ArrayBuffer(descriptor.size),
        getMappedRange() { return buffer.data; },
        unmap() {},
        destroy() { buffer.destroyed += 1; },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { async getCompilationInfo() {
        compilationCalls += 1;
        await options.compilationGate;
        return { messages: [] };
      } };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    pushErrorScope(filter: string) { errorScopes.push(filter); },
    async popErrorScope() {
      const filter = errorScopes.pop();
      return filter === 'out-of-memory' ? options.oomError ?? null : null;
    },
    createCommandEncoder() {
      const commands: unknown[] = [];
      return {
        beginComputePass() {
          return {
            setPipeline() { commands.push('pipeline'); },
            setBindGroup() { commands.push('bindGroup'); },
            dispatchWorkgroups(count: number) { commands.push(`dispatch:${count}`); },
            end() { commands.push('endCompute'); },
          };
        },
        copyBufferToBuffer(source: unknown, sourceOffset: number, destination: unknown, destinationOffset: number, size: number) {
          commands.push({ copy: [source, sourceOffset, destination, destinationOffset, size] });
        },
        finish() { return { commands }; },
      } as unknown as GPUCommandEncoder;
    },
    queue: {
      writeBuffer() { writeCount += 1; },
      submit(commandBuffers: unknown[]) { submissions.push(commandBuffers[0] as { commands: unknown[] }); },
    },
  } as unknown as GPUDevice;
  return {
    device,
    lose,
    buffers,
    submissions,
    get allocationScopeSnapshot() { return allocationScopeSnapshot; },
    get openScopeCount() { return errorScopes.length; },
    get compilationCalls() { return compilationCalls; },
    get writeCount() { return writeCount; },
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((accept) => { resolve = accept; });
  return { promise, resolve };
}

test('exposes a simulation-owned renderable state buffer and submits compute before later draws', async () => {
  const mock = mockDevice();
  const capacity = 16;
  const sim = await createTerraParticleSimulation(mock.device, capacity, 123);
  const state = sim.stateBuffer;
  assert.equal(state, mock.buffers[0]);
  assert.equal(mock.buffers[0]!.descriptor.size, capacity * 48);
  const usage = mock.buffers[0]!.descriptor.usage!;
  assert.ok((usage & 0x80) !== 0, 'compute and vertex stages bind state as STORAGE');
  assert.ok((usage & 0x04) !== 0, 'state requires COPY_SRC for diagnostics');
  assert.ok((usage & 0x08) !== 0, 'state requires COPY_DST for initialization');

  sim.step(1 / 60, 4);
  assert.equal(mock.writeCount, 1);
  assert.equal(mock.submissions.length, 1);
  assert.deepEqual(mock.submissions[0]!.commands, ['pipeline', 'bindGroup', 'dispatch:1', 'endCompute']);

  const drawCommand = { label: 'illustrative draw command' };
  mock.device.queue.submit([drawCommand as unknown as GPUCommandBuffer]);
  assert.equal(mock.submissions.length, 2);
  assert.equal(mock.submissions[1] as unknown, drawCommand);

  const destination = mock.device.createBuffer({
    size: capacity * 48,
    usage: 0x08,
  });
  const encoder = mock.device.createCommandEncoder();
  sim.copyState(encoder, destination);
  assert.equal(mock.buffers[2]!.descriptor.size, capacity * 48);
  const copyCommands = (encoder as unknown as { finish(): { commands: unknown[] } }).finish().commands;
  const copy = copyCommands[0] as { copy: unknown[] };
  assert.equal(copy.copy[0], state);
  assert.equal(copy.copy[4], capacity * 48);

  const rejectedCopyEncoder = mock.device.createCommandEncoder();
  const badUsage = mock.device.createBuffer({ size: capacity * 48, usage: 0x04 });
  const undersized = mock.device.createBuffer({ size: capacity * 48 - 4, usage: 0x08 });
  assert.throws(() => sim.copyState(rejectedCopyEncoder, badUsage), /COPY_DST/);
  assert.throws(() => sim.copyState(rejectedCopyEncoder, undersized), /size must be at least/);
  assert.equal((rejectedCopyEncoder as unknown as { finish(): { commands: unknown[] } }).finish().commands.length, 0);

  sim.dispose();
  sim.dispose();
  assert.equal(mock.buffers[0]!.destroyed, 1);
  assert.equal(mock.buffers[1]!.destroyed, 1);
  assert.throws(() => sim.step(0, 0), TerraParticleError);
  assert.throws(() => sim.copyState(mock.device.createCommandEncoder(), destination), /disposed/);
});

test('partial GPU buffer allocation failure destroys already-created particle state', async () => {
  const mock = mockDevice({ failBufferAt: 2 });
  await assert.rejects(createTerraParticleSimulation(mock.device, 8, 99), /mock buffer allocation failed/);
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0]!.destroyed, 1);
  assert.deepEqual(mock.allocationScopeSnapshot, ['out-of-memory', 'validation']);
});

test('out-of-memory scope is checked and partial allocations are cleaned up', async () => {
  const mock = mockDevice({ oomError: { message: 'mock out of memory' } as GPUError });
  await assert.rejects(createTerraParticleSimulation(mock.device, 8, 99), /GPU allocation failed: mock out of memory/);
  assert.equal(mock.buffers.length, 2);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1, 1]);
});

test('parallel factories do not overlap device error scopes while compilation is pending', async () => {
  const gate = deferred<void>();
  const mock = mockDevice({ compilationGate: gate.promise });
  const firstPromise = createTerraParticleSimulation(mock.device, 8, 11);
  assert.equal(mock.openScopeCount, 0, 'first factory must close scopes before its first await');
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(mock.compilationCalls, 1);
  assert.equal(mock.openScopeCount, 0, 'first factory must close scopes before awaiting compilation');

  const secondPromise = createTerraParticleSimulation(mock.device, 8, 12);
  assert.equal(mock.openScopeCount, 0, 'second factory must close scopes before its first await');
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(mock.compilationCalls, 2);
  assert.equal(mock.openScopeCount, 0, 'second factory must close scopes before awaiting compilation');

  gate.resolve();
  const [first, second] = await Promise.all([firstPromise, secondPromise]);
  assert.equal(mock.openScopeCount, 0);
  first.dispose();
  second.dispose();
});

test('device loss disables future steps and state copies while preserving idempotent disposal', async () => {
  const mock = mockDevice();
  const simulation = await createTerraParticleSimulation(mock.device, 8, 99);
  mock.lose({ reason: 'unknown', message: 'device removed' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.throws(() => simulation.step(0.01, 1), /device has been lost/);
  const encoder = mock.device.createCommandEncoder();
  const destination = mock.device.createBuffer({ size: 8 * 48, usage: 0x08 });
  assert.throws(() => simulation.copyState(encoder, destination), /device has been lost/);
  simulation.dispose();
  simulation.dispose();
  assert.equal(mock.buffers[0]!.destroyed, 1);
  assert.equal(mock.buffers[1]!.destroyed, 1);
});
