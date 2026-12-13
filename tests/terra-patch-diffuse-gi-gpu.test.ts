import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraPatchDiffuseGiGpuPass,
  createTerraPatchDiffuseGiSampledGpuPass,
  TerraPatchGiGpuError,
  validateTerraPatchGiGpuCapacity,
  type TerraPatchGiGpuLimits,
} from '../src/terra/gi/patch/patch-diffuse-gi-gpu.ts';
import type { TerraDiffusePatch, TerraGiTriangle } from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const limits: TerraPatchGiGpuLimits = {
  maxBufferSize: 1 << 20,
  maxStorageBufferBindingSize: 1 << 19,
  maxUniformBufferBindingSize: 256,
  maxComputeWorkgroupsPerDimension: 65535,
  maxStorageBuffersPerShaderStage: 8,
};
const patch: TerraDiffusePatch = {
  center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [1, 0.5, 0.25],
};
const blocker: TerraGiTriangle = {
  a: [-1, -1, 1], b: [1, -1, 1], c: [0, 1, 1],
};

function mockDevice(options: { readonly bufferErrorAt?: number; readonly compilationErrors?: boolean } = {}) {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 },
  });
  const buffers: { size: number; usage: number; destroyCalls: number; destroy(): void }[] = [];
  const events: string[] = [];
  const scopes: GPUErrorFilter[] = [];
  let lostResolve!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lostResolve = resolve; });
  const device = {
    limits,
    lost,
    queue: {
      writeBuffer(buffer: GPUBuffer, offset: number, data: ArrayBuffer | ArrayBufferView) {
        events.push('write:' + offset + ':' + (data instanceof ArrayBuffer ? data.byteLength : data.byteLength));
        assert.ok(buffer);
      },
      submit() { events.push('submit'); },
    },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); events.push('push:' + filter); },
    async popErrorScope() { events.push('pop:' + scopes.pop()); return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      if (options.bufferErrorAt === buffers.length + 1) throw new Error('mock allocation failure');
      const buffer = {
        size: descriptor.size,
        usage: descriptor.usage!,
        destroyCalls: 0,
        destroy() { this.destroyCalls += 1; },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return {
        async getCompilationInfo() {
          assert.equal(scopes.length, 0, 'async shader compilation must run outside error scopes');
          return {
            messages: options.compilationErrors
              ? [{ type: 'error', message: 'mock WGSL error' }]
              : [],
          };
        },
      };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      events.push('encoder');
      return {
        beginComputePass() {
          events.push('begin');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x: number) { events.push('dispatch:' + x); },
            end() { events.push('end'); },
          };
        },
        finish() { return {}; },
      };
    },
    destroy() {},
  } as unknown as GPUDevice;
  return { device, buffers, events, scopes, lose: () => lostResolve({ message: 'mock device lost' } as GPUDeviceLostInfo) };
}

test('plans bounded buffers and rejects capacities outside limits', () => {
  const plan = validateTerraPatchGiGpuCapacity(65, 0, limits);
  assert.equal(plan.patchBufferBytes, 65 * 64);
  assert.equal(plan.triangleBufferBytes, 48, 'empty blocker input still binds one inert record');
  assert.equal(plan.outputBufferBytes, 65 * 16);
  assert.equal(plan.workgroupsX, 2);
  assert.throws(() => validateTerraPatchGiGpuCapacity(129, 0), /patchCapacity/);
  assert.throws(() => validateTerraPatchGiGpuCapacity(1, 257), /triangleCapacity/);
  assert.throws(
    () => validateTerraPatchGiGpuCapacity(2, 0, { ...limits, maxStorageBufferBindingSize: 100 }),
    /maxStorageBufferBindingSize/,
  );
  assert.throws(
    () => validateTerraPatchGiGpuCapacity(1, 0, { ...limits, maxStorageBuffersPerShaderStage: 2 }),
    /three storage buffers/,
  );
});

test('queues caller patches and explicit blocker triangles before one dispatch without readback', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchDiffuseGiGpuPass(mock.device, 4, 2);
  assert.equal(mock.scopes.length, 0);
  mock.events.length = 0;

  const output = pass.encode([patch], [blocker]);

  assert.equal(output, pass.outputBuffer);
  assert.deepEqual(mock.events, [
    'write:0:64', 'write:0:48', 'write:0:16',
    'encoder', 'begin', 'dispatch:1', 'end', 'submit',
  ]);
  assert.equal(mock.buffers.length, 4, 'helper owns inputs, output and params; no readback buffer');
  pass.dispose();
  pass.dispose();
  assert.equal(mock.buffers.every((buffer) => buffer.destroyCalls === 1), true);
  assert.throws(() => pass.encode([patch], []), /disposed/);
});

test('allows empty blockers using the inert packed record and records triangleCount zero', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchDiffuseGiGpuPass(mock.device, 1, 0);
  mock.events.length = 0;
  pass.encode([patch], []);
  assert.deepEqual(mock.events.slice(0, 3), ['write:0:64', 'write:0:48', 'write:0:16']);
  pass.dispose();
});

test('rejects over-capacity and invalid user data before queue writes', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchDiffuseGiGpuPass(mock.device, 1, 1);
  mock.events.length = 0;
  assert.throws(() => pass.encode([patch, patch], []), TerraPatchGiGpuError);
  assert.throws(() => pass.encode([patch], [blocker, blocker]), TerraPatchGiGpuError);
  assert.throws(() => pass.encode(null as never, []), /patch count must be/);
  assert.throws(() => pass.encode([patch], null as never), /triangle count must be/);
  assert.throws(() => pass.encode([{ ...patch, radiance: [Number.NaN, 0, 0] }], []), /radiance/);
  assert.equal(mock.events.length, 0);
  pass.dispose();
});

test('captures synchronous allocation failures and releases partial resources', async () => {
  const mock = mockDevice({ bufferErrorAt: 3 });
  await assert.rejects(createTerraPatchDiffuseGiGpuPass(mock.device, 2, 1), /GI shader module and buffer allocation failed/);
  assert.equal(mock.buffers.length, 2);
  assert.deepEqual(mock.buffers.map((buffer) => buffer.destroyCalls), [1, 1]);
  assert.equal(mock.scopes.length, 0);
});

test('rejects shader compilation errors and cleans all allocated buffers', async () => {
  const mock = mockDevice({ compilationErrors: true });
  await assert.rejects(createTerraPatchDiffuseGiGpuPass(mock.device, 2, 1), /WGSL compilation failed/);
  assert.equal(mock.buffers.length, 4);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyCalls === 1), true);
  assert.equal(mock.scopes.length, 0);
});

test('parallel async factories keep device error scopes balanced and isolated', async () => {
  const mock = mockDevice();
  const [first, second] = await Promise.all([
    createTerraPatchDiffuseGiGpuPass(mock.device, 2, 1),
    createTerraPatchDiffuseGiGpuPass(mock.device, 3, 2),
  ]);
  assert.equal(mock.scopes.length, 0);
  assert.equal(mock.events.filter((event) => event.startsWith('push:')).length, 8);
  assert.equal(mock.events.filter((event) => event.startsWith('pop:')).length, 8);
  first.dispose();
  second.dispose();
});

test('marks a live pass unusable after device loss and releases owned buffers', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchDiffuseGiGpuPass(mock.device, 1, 0);
  mock.lose();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(pass.deviceLost, true);
  assert.equal(mock.buffers.every((buffer) => buffer.destroyCalls >= 1), true);
  assert.throws(() => pass.encode([patch], []), /device is lost/);
  pass.dispose();
});

test('sampled GPU pass validates caps before writes and submits seeded work', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchDiffuseGiSampledGpuPass(mock.device, 4, 2);
  mock.events.length = 0;
  assert.throws(() => pass.encode([patch], [], { samplesPerReceiver: 65, seed: 1 }), /samplesPerReceiver/);
  assert.throws(() => pass.encode([patch], [], { samplesPerReceiver: 1, seed: -1 }), /unsigned 32-bit/);
  assert.equal(mock.events.length, 0);

  const output = pass.encode([patch, { ...patch, center: [0, 0, 1] }], [], {
    samplesPerReceiver: 7,
    seed: 0xdeadbeef,
  });

  assert.equal(output, pass.outputBuffer);
  assert.deepEqual(mock.events, [
    'write:0:128', 'write:0:48', 'write:0:16',
    'encoder', 'begin', 'dispatch:1', 'end', 'submit',
  ]);
  pass.dispose();
  assert.equal(mock.buffers.every((buffer) => buffer.destroyCalls === 1), true);
});

test('sampled GPU pass handles one patch without sources and enforces sample caps at maximum capacity', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchDiffuseGiSampledGpuPass(mock.device, 128, 0);
  mock.events.length = 0;
  pass.encode([patch], [], { samplesPerReceiver: 64, seed: 7 });
  assert.ok(mock.events.includes('dispatch:1'));
  mock.events.length = 0;
  const many = Array.from({ length: 128 }, (_, index) => ({
    ...patch,
    center: [index, 0, 0] as const,
  }));
  assert.throws(() => pass.encode(many, [], { samplesPerReceiver: 65, seed: 7 }), /samplesPerReceiver/);
  assert.equal(mock.events.length, 0);
  pass.dispose();
});
