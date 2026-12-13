import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleCompactor,
  TerraParticleCompactionError,
  validateTerraParticleCompactionCapacity,
} from '../src/terra/particles/particle-compaction.ts';

function mockDevice(options: { deferCompilation?: boolean } = {}) {
  const buffers: Array<{ descriptor: GPUBufferDescriptor; size: number; usage: number; destroyed: number; destroy(): void }> = [];
  let resolveCompilationInfo!: (info: { messages: [] }) => void;
  let notifyCompilationStarted!: () => void;
  const compilationStarted = new Promise<void>((resolve) => { notifyCompilationStarted = resolve; });
  const deferredCompilationInfo = new Promise<{ messages: [] }>((resolve) => { resolveCompilationInfo = resolve; });
  let pipelineCreations = 0;
  const submissions: Array<{ commands: unknown[] }> = [];
  const bindGroups: GPUBindGroupDescriptor[] = [];
  const scopes: string[] = [];
  let lose!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lose = resolve; });
  const device = {
    limits: { maxBufferSize: 4 << 20, maxStorageBufferBindingSize: 1 << 20, maxComputeWorkgroupsPerDimension: 64 },
    lost,
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = {
        descriptor,
        size: descriptor.size,
        usage: descriptor.usage!,
        destroyed: 0,
        destroy() { buffer.destroyed += 1; },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { getCompilationInfo() {
        if (options.deferCompilation) {
          notifyCompilationStarted();
          return deferredCompilationInfo;
        }
        return Promise.resolve({ messages: [] });
      } };
    },
    createBindGroupLayout(descriptor: GPUBindGroupLayoutDescriptor) { return { descriptor }; },
    createPipelineLayout(descriptor: GPUPipelineLayoutDescriptor) { return { descriptor }; },
    createComputePipeline(descriptor: GPUComputePipelineDescriptor) { pipelineCreations += 1; return { descriptor }; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) { bindGroups.push(descriptor); return { descriptor }; },
    pushErrorScope(filter: string) { scopes.push(filter); },
    async popErrorScope() { scopes.pop(); return null; },
    createCommandEncoder() {
      const commands: unknown[] = [];
      return {
        clearBuffer(buffer: unknown, offset: number, size?: number) { commands.push({ clear: [buffer, offset, size] }); },
        beginComputePass(descriptor: GPUComputePassDescriptor) {
          commands.push({ begin: descriptor.label });
          return {
            setPipeline(pipeline: unknown) { commands.push({ pipeline }); },
            setBindGroup(index: number, bindGroup: unknown) { commands.push({ bindGroup: [index, bindGroup] }); },
            dispatchWorkgroups(count: number) { commands.push({ dispatch: count }); },
            end() { commands.push('end'); },
          };
        },
        finish() { return { commands }; },
      } as unknown as GPUCommandEncoder;
    },
    queue: {
      writeBuffer() {},
      submit(commandBuffers: Array<{ commands: unknown[] }>) { submissions.push(commandBuffers[0]!); },
    },
  } as unknown as GPUDevice;
  const source = { size: 2 << 20, usage: 0x80, destroyed: 0, destroy() { this.destroyed += 1; } } as unknown as GPUBuffer;
  return {
    device, source, buffers, submissions, bindGroups, lose,
    compilationStarted,
    resolveCompilationInfo,
    get pipelineCreations() { return pipelineCreations; },
    get openScopeCount() { return scopes.length; },
  };
}

test('capacity sizing is bounded by buffer and dispatch limits', () => {
  assert.deepEqual(validateTerraParticleCompactionCapacity(1), { particleBytes: 48, slotBytes: 4, workgroups: 1 });
  assert.deepEqual(validateTerraParticleCompactionCapacity(65), { particleBytes: 3120, slotBytes: 260, workgroups: 2 });
  assert.throws(() => validateTerraParticleCompactionCapacity(0), TerraParticleCompactionError);
  assert.throws(() => validateTerraParticleCompactionCapacity(0x1_0000_0000), TerraParticleCompactionError);
  assert.throws(() => validateTerraParticleCompactionCapacity(65, {
    maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 200, maxComputeWorkgroupsPerDimension: 64,
  }), /maxStorageBufferBindingSize/);
  assert.throws(() => validateTerraParticleCompactionCapacity(4097, {
    maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20, maxComputeWorkgroupsPerDimension: 64,
  }), /maxComputeWorkgroupsPerDimension/);
});

test('compactor allocates bounded output/indirect buffers and submits reset, compact, finalize in order', async () => {
  const mock = mockDevice();
  const capacity = 8;
  const compactor = await createTerraParticleCompactor(mock.device, mock.source, capacity);
  assert.equal(compactor.compactedSlots, mock.buffers[0]);
  assert.equal(mock.buffers[0]!.size, capacity * 4);
  assert.equal(mock.buffers[0]!.usage, 0x80 | 0x04 | 0x08);
  assert.equal(compactor.indirectArgsBuffer, mock.buffers[2]);
  assert.equal(mock.buffers[2]!.size, 16);
  assert.equal(mock.buffers[2]!.usage, 0x80 | 0x100 | 0x04 | 0x08);
  assert.equal(mock.buffers[1]!.size, 4);
  assert.equal(mock.buffers[3]!.size, 16);
  assert.equal(mock.openScopeCount, 0);
  assert.ok(mock.source.size > mock.device.limits.maxStorageBufferBindingSize);
  const sourceBinding = mock.bindGroups[0]!.entries[0]!.resource as GPUBufferBinding;
  assert.equal(sourceBinding.buffer, mock.source);
  assert.equal(sourceBinding.offset, 0);
  assert.equal(sourceBinding.size, capacity * 48);

  compactor.compact();
  const commands = mock.submissions[0]!.commands;
  assert.deepEqual((commands[0] as { clear: unknown[] }).clear, [mock.buffers[1], 0, 4]);
  assert.deepEqual((commands[1] as { clear: unknown[] }).clear, [mock.buffers[2], 0, 16]);
  assert.deepEqual(commands.slice(2).filter((entry) => (entry as { dispatch?: number }).dispatch !== undefined), [
    { dispatch: 1 }, { dispatch: 1 },
  ]);
  assert.deepEqual((commands[2] as { begin: string }).begin, 'append active particle slot indices');
  assert.deepEqual((commands[7] as { begin: string }).begin, 'finalize indirect particle draw arguments');

  compactor.reset();
  assert.equal(mock.submissions.length, 2, 'reset is an ordered queue submission');
  compactor.dispose();
  compactor.dispose();
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1, 1, 1, 1]);
  assert.equal(mock.source.destroyed, 0, 'source particle buffer remains caller-owned');
  assert.throws(() => compactor.compact(), /disposed/);
  assert.throws(() => compactor.reset(), /disposed/);
});

test('source state layout requirements and lost-device lifecycle are enforced', async () => {
  const mock = mockDevice();
  await assert.rejects(
    createTerraParticleCompactor(mock.device, { size: 8 * 48, usage: 0x04 } as GPUBuffer, 8),
    /requires STORAGE/,
  );
  await assert.rejects(
    createTerraParticleCompactor(mock.device, { size: 8 * 48 - 4, usage: 0x80 } as GPUBuffer, 8),
    /must be at least/,
  );
  const compactor = await createTerraParticleCompactor(mock.device, mock.source, 8);
  mock.lose({ reason: 'unknown', message: 'device removed' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.throws(() => compactor.compact(), /device has been lost/);
  assert.throws(() => compactor.reset(), /device has been lost/);
  compactor.dispose();
});

test('device loss while compilation info is pending rejects compactor setup and releases owned buffers', async () => {
  const mock = mockDevice({ deferCompilation: true });
  const pending = createTerraParticleCompactor(mock.device, mock.source, 8);
  await mock.compilationStarted;
  mock.lose({ reason: 'unknown', message: 'device removed during compilation' } as GPUDeviceLostInfo);
  mock.resolveCompilationInfo({ messages: [] });

  await assert.rejects(pending, /device was lost during compactor setup/);
  assert.equal(mock.pipelineCreations, 0, 'pipeline creation must not continue after async setup observes loss');
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyed), [1, 1, 1, 1]);
  assert.equal(mock.source.destroyed, 0, 'pending factory does not take ownership of source state');
});
