import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraTemporalHistoryGpu,
  type TerraTemporalHistoryCurrentBuffers,
  type TerraTemporalHistoryGpuConfig,
} from '../src/terra/gi/temporal/gi-temporal-history-gpu.ts';

const STORAGE = 0x80;
const COPY_DST = 0x08;
const limits = {
  maxBufferSize: 16_000_000,
  maxStorageBufferBindingSize: 16_000_000,
  maxUniformBufferBindingSize: 48,
  maxComputeWorkgroupsPerDimension: 128,
  maxStorageBuffersPerShaderStage: 8,
};

let nextInputId = 100;
function callerBuffers(width: number, height: number): TerraTemporalHistoryCurrentBuffers {
  const pixels = width * height;
  const make = (size: number, extraUsage = 0) => ({
    id: nextInputId++,
    size,
    usage: STORAGE | COPY_DST | extraUsage,
  }) as GPUBuffer;
  return {
    currentRadiance: make(pixels * 16),
    currentDepth: make(pixels * 4, 0x04),
    currentNormals: make(pixels * 16, 0x04),
    historyUv: make(pixels * 8),
  };
}
function config(width: number, height: number): TerraTemporalHistoryGpuConfig {
  return { width, height, buffers: callerBuffers(width, height) };
}

function makeMockDevice() {
  let nextBufferId = 1;
  const buffers: Array<{ id: number; size: number; usage: number; destroyed: boolean; label?: string }> = [];
  const bindGroups: Array<{ entries: Array<{ binding: number; resource: { buffer: { id: number } } }> }> = [];
  const submissions: Array<Array<{ type: string; [key: string]: unknown }>> = [];
  const parameterWrites: Uint8Array[] = [];
  let onSubmittedWorkDoneCalls = 0;

  const device = {
    limits,
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer(_target: unknown, _offset: number, data: BufferSource): void {
        if (ArrayBuffer.isView(data)) {
          const view = data as ArrayBufferView;
          parameterWrites.push(new Uint8Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength)));
        }
      },
      submit(commandBuffers: Array<{ ops: Array<{ type: string; [key: string]: unknown }> }>): void {
        for (const commandBuffer of commandBuffers) submissions.push(commandBuffer.ops);
      },
      async onSubmittedWorkDone(): Promise<void> { onSubmittedWorkDoneCalls += 1; },
    },
    pushErrorScope(_filter: GPUErrorFilter): void {},
    async popErrorScope(): Promise<GPUError | null> { return null; },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = {
        id: nextBufferId++,
        size: descriptor.size,
        usage: descriptor.usage,
        label: descriptor.label,
        destroyed: false,
        destroy() { this.destroyed = true; },
      };
      buffers.push(buffer);
      return buffer;
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      const group = descriptor as unknown as {
        entries: Array<{ binding: number; resource: { buffer: { id: number } } }>;
      };
      bindGroups.push(group);
      return group;
    },
    createCommandEncoder() {
      const ops: Array<{ type: string; [key: string]: unknown }> = [];
      return {
        beginComputePass() {
          ops.push({ type: 'beginCompute' });
          return {
            setPipeline() {},
            setBindGroup(index: number, group: unknown) { ops.push({ type: 'bindGroup', index, group }); },
            dispatchWorkgroups(x: number, y: number, z: number) { ops.push({ type: 'dispatch', x, y, z }); },
            end() { ops.push({ type: 'endCompute' }); },
          };
        },
        copyBufferToBuffer(source: { id: number }, sourceOffset: number, destination: { id: number }, destinationOffset: number, size: number) {
          ops.push({ type: 'copy', source: source.id, sourceOffset, destination: destination.id, destinationOffset, size });
        },
        finish() { return { ops }; },
      };
    },
  } as unknown as GPUDevice;

  return { device, buffers, bindGroups, submissions, parameterWrites, getOnSubmittedWorkDoneCalls: () => onSubmittedWorkDoneCalls };
}

test('ping-pongs filtered radiance and current geometry in queue submission order', async () => {
  const mock = makeMockDevice();
  const initialConfig = config(3, 2);
  const helper = await createTerraTemporalHistoryGpu(mock.device, initialConfig);
  assert.equal(helper.historyValid, false);

  const firstOutput = helper.submitFrame();
  assert.equal(helper.historyValid, true);
  const secondOutput = helper.submitFrame();
  assert.notEqual(firstOutput, secondOutput);

  const firstOps = mock.submissions[0]!;
  const firstGroup = firstOps.find((op) => op.type === 'bindGroup')!.group as typeof mock.bindGroups[number];
  const firstCopies = firstOps.filter((op) => op.type === 'copy');
  assert.equal(firstGroup.entries.find((entry) => entry.binding === 3)!.resource.buffer.id, mock.buffers[0]!.id);
  assert.deepEqual(firstCopies.map((op) => [op.source, op.destination, op.size]), [
    [(firstOutput as unknown as { id: number }).id, mock.buffers[3]!.id, 3 * 2 * 16],
    [(initialConfig.buffers.currentDepth as unknown as { id: number }).id, mock.buffers[4]!.id, 3 * 2 * 4],
    [(initialConfig.buffers.currentNormals as unknown as { id: number }).id, mock.buffers[5]!.id, 3 * 2 * 16],
  ]);

  const secondOps = mock.submissions[1]!;
  const secondGroup = secondOps.find((op) => op.type === 'bindGroup')!.group as typeof mock.bindGroups[number];
  assert.equal(secondGroup.entries.find((entry) => entry.binding === 3)!.resource.buffer.id, mock.buffers[3]!.id);
  const secondCopies = secondOps.filter((op) => op.type === 'copy');
  assert.equal(secondCopies[0]!.destination, mock.buffers[0]!.id);
  assert.equal(secondCopies[0]!.source, (secondOutput as unknown as { id: number }).id);
  assert.equal(mock.submissions.length, 2);

  helper.reset();
  assert.equal(helper.historyValid, false);
  helper.submitFrame();
  const lastParameters = mock.parameterWrites.at(-1)!;
  assert.equal(new DataView(lastParameters.buffer).getUint32(32, true), 0);
  assert.equal(mock.submissions.length, 3);

  await helper.dispose();
  assert.equal(helper.available, false);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  assert.ok(mock.getOnSubmittedWorkDoneCalls() >= 1);
  assert.throws(() => helper.submitFrame(), /disposed/);
});

test('resize blocks frame submission, waits for queued work, recreates banks and resets validity', async () => {
  const mock = makeMockDevice();
  const helper = await createTerraTemporalHistoryGpu(mock.device, config(2, 2));
  helper.submitFrame();
  const resizing = helper.resize(config(4, 1));
  assert.throws(() => helper.submitFrame(), /resize is in progress/);
  await resizing;
  assert.equal(helper.width, 4);
  assert.equal(helper.height, 1);
  assert.equal(helper.historyValid, false);
  assert.ok(mock.getOnSubmittedWorkDoneCalls() >= 1);
  const priorBuffers = mock.buffers.slice(0, 10);
  helper.submitFrame();
  assert.ok(priorBuffers.every((buffer) => buffer.destroyed));
  await helper.dispose();
});

test('validates caller-owned STORAGE inputs before allocating helper resources', async () => {
  const mock = makeMockDevice();
  const invalid = config(2, 2);
  (invalid.buffers.historyUv as unknown as { usage: number }).usage = COPY_DST;
  await assert.rejects(createTerraTemporalHistoryGpu(mock.device, invalid), /historyUv must have STORAGE/);
  assert.equal(mock.buffers.length, 0);

  const missingCopySource = config(2, 2);
  (missingCopySource.buffers.currentDepth as unknown as { usage: number }).usage = STORAGE | COPY_DST;
  await assert.rejects(
    createTerraTemporalHistoryGpu(mock.device, missingCopySource),
    /currentDepth must have STORAGE and COPY_SRC usage/,
  );
  assert.equal(mock.buffers.length, 0);
});

test('pops validation and OOM scopes before awaiting either scope result', async () => {
  const mock = makeMockDevice();
  let resolveFirst!: (error: GPUError | null) => void;
  const delayed = new Promise<GPUError | null>((resolve) => { resolveFirst = resolve; });
  let popCount = 0;
  (mock.device as unknown as { popErrorScope(): Promise<GPUError | null> }).popErrorScope = () => {
    popCount += 1;
    return popCount === 1 ? delayed : Promise.resolve(null);
  };

  const creating = createTerraTemporalHistoryGpu(mock.device, config(1, 1));
  assert.equal(popCount, 2, 'both scopes must be popped synchronously before awaiting the first promise');
  resolveFirst(null);
  const helper = await creating;
  await helper.dispose();
});
