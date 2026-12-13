import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleEmitterSimulation,
  TerraParticleError,
} from '../src/terra/particles/particle-gpu.ts';

const emitterConfig = {
  seed: 0xffff_ffff,
  shape: 'point',
  origin: [7, 8, 9],
  radius: 0,
  direction: [0, 0, 1],
  speed: { min: 2, max: 2 },
  lifetime: { min: 10, max: 10 },
};

interface WriteRecord {
  readonly label: string;
  readonly bytes: ArrayBuffer;
}

interface SubmitRecord {
  readonly computePassLabels: string[];
  readonly dispatchCounts: number[];
}

function createMockDevice(options: { deferCompilationAt?: number } = {}): {
  readonly device: GPUDevice;
  readonly writes: WriteRecord[];
  readonly submits: SubmitRecord[];
  readonly buffers: { label: string; destroyCount: number }[];
  readonly compilationStarted: Promise<void>;
  resolveCompilationInfo(info: { messages: [] }): void;
  lose(info: GPUDeviceLostInfo): void;
  readonly pipelineCreations: number;
} {
  const writes: WriteRecord[] = [];
  const submits: SubmitRecord[] = [];
  const buffers: { label: string; destroyCount: number }[] = [];
  const labels = new WeakMap<object, string>();
  const scopes: string[] = [];
  let loseDevice!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { loseDevice = resolve; });
  let resolveCompilationInfo!: (info: { messages: [] }) => void;
  let notifyCompilationStarted!: () => void;
  const compilationStarted = new Promise<void>((resolve) => { notifyCompilationStarted = resolve; });
  const deferredCompilationInfo = new Promise<{ messages: [] }>((resolve) => { resolveCompilationInfo = resolve; });
  let moduleCount = 0;
  let pipelineCreations = 0;
  const limits = {
    maxBufferSize: 1024 * 1024,
    maxStorageBufferBindingSize: 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65_535,
  };
  const deviceMock: Record<string, unknown> = {
    limits,
    lost,
    queue: {
      writeBuffer(buffer: object, _offset: number, data: ArrayBuffer) {
        writes.push({ label: labels.get(buffer) ?? 'unknown', bytes: data.slice(0) });
      },
      submit(commandBuffers: Array<{ commands: Array<{ kind: string; label: string; dispatchCount: number }> }>) {
        for (const commandBuffer of commandBuffers) {
          submits.push({
            computePassLabels: commandBuffer.commands.filter((command) => command.kind === 'compute').map((command) => command.label),
            dispatchCounts: commandBuffer.commands.filter((command) => command.kind === 'compute').map((command) => command.dispatchCount),
          });
        }
      },
    },
    pushErrorScope(filter: string) { scopes.push(filter); },
    popErrorScope() {
      if (!scopes.pop()) throw new Error('unmatched GPU error scope pop');
      return Promise.resolve(null);
    },
    createBuffer(descriptor: { label?: string; size: number; usage: number; mappedAtCreation?: boolean }) {
      const state = { label: descriptor.label ?? '', destroyCount: 0 };
      const object = {
        label: state.label,
        size: descriptor.size,
        usage: descriptor.usage,
        destroy() { state.destroyCount += 1; },
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
      };
      labels.set(object, state.label);
      buffers.push(state);
      return object;
    },
    createShaderModule() {
      moduleCount += 1;
      return { getCompilationInfo: () => {
        if (moduleCount === options.deferCompilationAt) {
          notifyCompilationStarted();
          return deferredCompilationInfo;
        }
        return Promise.resolve({ messages: [] });
      } };
    },
    createComputePipeline() {
      pipelineCreations += 1;
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    createCommandEncoder(descriptor: { label?: string }) {
      const commands: Array<{ kind: string; label: string; dispatchCount: number }> = [];
      return {
        beginComputePass(passDescriptor: { label?: string }) {
          let dispatchCount = 0;
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(count: number) { dispatchCount = count; },
            end() { commands.push({ kind: 'compute', label: passDescriptor.label ?? '', dispatchCount }); },
          };
        },
        finish() { return { label: descriptor.label, commands }; },
      };
    },
  };
  return {
    device: deviceMock as unknown as GPUDevice,
    writes,
    submits,
    buffers,
    compilationStarted,
    resolveCompilationInfo,
    lose: loseDevice,
    get pipelineCreations() { return pipelineCreations; },
  };
}

function words(bytes: ArrayBuffer): number[] {
  const view = new DataView(bytes);
  return Array.from({ length: bytes.byteLength / 4 }, (_, index) => view.getUint32(index * 4, true));
}

test('integrated emitter uses bounded batches, advances ring and emission sequence, and submits one exclusive pass chain', async () => {
  const mock = createMockDevice();
  const simulation = await createTerraParticleEmitterSimulation(mock.device, 5, 123, emitterConfig, 4);
  assert.equal(simulation.emitterBatchCapacity, 4);

  simulation.stepWithEmitter(0, 3);
  simulation.stepWithEmitter(0, 1);
  simulation.stepWithEmitter(0, 2);

  assert.deepEqual(
    mock.submits.map((record) => record.computePassLabels),
    [
      ['generate seeded emitter samples', 'update particles from GPU emitter samples'],
      ['generate seeded emitter samples', 'update particles from GPU emitter samples'],
      ['generate seeded emitter samples', 'update particles from GPU emitter samples'],
    ],
  );
  assert.deepEqual(
    mock.submits.map((record) => record.dispatchCounts),
    [[1, 1], [1, 1], [1, 1]],
  );

  const emitterWrites = mock.writes.filter((write) => write.label === 'CPU/GPU emitter fixture params').slice(1);
  assert.deepEqual(emitterWrites.map((write) => [words(write.bytes)[0], words(write.bytes)[1], words(write.bytes)[2], words(write.bytes)[3]]), [
    [0xffff_ffff, 0, 3, 0],
    [0xffff_ffff, 0, 1, 3],
    [0xffff_ffff, 0, 2, 4],
  ]);
  const simulationWrites = mock.writes.filter((write) => write.label === 'terra particle step params');
  assert.deepEqual(simulationWrites.map((write) => [words(write.bytes)[8 / 4], words(write.bytes)[16 / 4], words(write.bytes)[12 / 4]]), [
    [0, 0, 3],
    [3, 3, 1],
    [4, 4, 2],
  ]);

  assert.throws(() => simulation.stepWithEmitter(0, 5), /spawnCount/);
  assert.equal(mock.submits.length, 3);
  simulation.dispose();
  simulation.dispose();
  assert.throws(() => simulation.stepWithEmitter(0, 1), /disposed/);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCount === 1));
});

test('zero emitter batch updates particles without dispatching a sample pass', async () => {
  const mock = createMockDevice();
  const simulation = await createTerraParticleEmitterSimulation(mock.device, 5, 123, emitterConfig, 4);
  simulation.stepWithEmitter(0.1, 0);
  assert.deepEqual(mock.submits[0]?.computePassLabels, ['update particles from GPU emitter samples']);
  assert.equal(mock.writes.filter((write) => write.label === 'CPU/GPU emitter fixture params').length, 1);
  simulation.dispose();
});

test('dynamic emitter and simulation dispatch sizes respect their different capacities', async () => {
  const mock = createMockDevice();
  const simulation = await createTerraParticleEmitterSimulation(mock.device, 130, 7, emitterConfig, 100);
  simulation.stepWithEmitter(0, 65);
  assert.deepEqual(mock.submits[0]?.dispatchCounts, [2, 3]);
  simulation.dispose();
});

test('ordinary step keeps its built-in spawn mode separate from emitter mode', async () => {
  const mock = createMockDevice();
  const simulation = await createTerraParticleEmitterSimulation(mock.device, 5, 123, emitterConfig, 4);
  simulation.step(0, 2);
  assert.deepEqual(mock.submits[0]?.computePassLabels, ['update particles and emit deterministic batch']);
  simulation.stepWithEmitter(0, 2);
  assert.deepEqual(mock.submits[1]?.computePassLabels, [
    'generate seeded emitter samples',
    'update particles from GPU emitter samples',
  ]);
  const dynamicEmitterWrite = mock.writes
    .filter((write) => write.label === 'CPU/GPU emitter fixture params')
    .at(-1);
  assert.equal(words(dynamicEmitterWrite!.bytes)[3], 2, 'emitter IDs continue after the built-in batch');
  simulation.dispose();
});

test('rejects emitter batch capacity larger than simulation before GPU allocation', async () => {
  const mock = createMockDevice();
  await assert.rejects(
    createTerraParticleEmitterSimulation(mock.device, 4, 1, emitterConfig, 5),
    TerraParticleError,
  );
  assert.equal(mock.buffers.length, 0);
});

test('device loss during pending simulation compilation rejects setup and disposes sampler and simulation buffers', async () => {
  const mock = createMockDevice({ deferCompilationAt: 2 });
  const pending = createTerraParticleEmitterSimulation(mock.device, 8, 42, emitterConfig, 4);
  await mock.compilationStarted;
  mock.lose({ reason: 'unknown', message: 'removed during particle compile' } as GPUDeviceLostInfo);
  mock.resolveCompilationInfo({ messages: [] });

  await assert.rejects(pending, /device was lost during particle initialization/);
  assert.equal(mock.pipelineCreations, 1, 'only emitter pipeline was created before loss; simulation pipeline must not start');
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCount === 1), 'partial setup is fully rolled back');
  assert.equal(mock.submits.length, 0);
});
