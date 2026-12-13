import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraPatchGiSpatialGpuPass,
  TerraPatchGiSpatialGpuError,
} from '../src/terra/gi/patch/patch-diffuse-gi-spatial-filter-gpu.ts';
import type { TerraDiffusePatch, TerraGiTriangle } from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const limits = {
  maxBufferSize: 1 << 20,
  maxStorageBufferBindingSize: 1 << 19,
  maxUniformBufferBindingSize: 256,
  maxComputeWorkgroupsPerDimension: 65535,
  maxStorageBuffersPerShaderStage: 8,
};
const patch: TerraDiffusePatch = {
  center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0],
};
const blocker: TerraGiTriangle = {
  a: [0, -1, -1], b: [0, 1, -1], c: [0, 1, 1],
};

function mockDevice() {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 },
  });
  const buffers: Array<{ size: number; usage: number; destroyCalls: number; destroy(): void }> = [];
  const events: string[] = [];
  const scopes: GPUErrorFilter[] = [];
  let lose!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lose = resolve; });
  const device = {
    limits,
    lost,
    queue: {
      writeBuffer(buffer: GPUBuffer, _offset: number, data: ArrayBuffer | ArrayBufferView) {
        events.push('write:' + (data instanceof ArrayBuffer ? data.byteLength : data.byteLength));
        assert.ok(buffer);
      },
      submit() { events.push('submit'); },
    },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); events.push('push:' + filter); },
    async popErrorScope() { events.push('pop:' + scopes.pop()); return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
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
      return { async getCompilationInfo() { assert.equal(scopes.length, 0); return { messages: [] }; } };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      events.push('bindgroup:' + descriptor.entries.length);
      return {};
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          events.push('begin');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(count: number) { events.push('dispatch:' + count); },
            end() { events.push('end'); },
          };
        },
        finish() { return {}; },
      };
    },
    destroy() {},
  } as unknown as GPUDevice;
  const input = {
    size: 4 * 16,
    usage: 1,
    destroyCalls: 0,
    destroy() { this.destroyCalls += 1; },
  } as unknown as GPUBuffer;
  return { device, buffers, events, scopes, input, lose: () => lose({ message: 'test device lost' } as GPUDeviceLostInfo) };
}

test('creates a bounded pass, binds caller storage and submits one filtered dispatch', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchGiSpatialGpuPass(mock.device, 4, 2, mock.input);
  mock.events.length = 0;
  const output = pass.encode(
    [patch, { ...patch, center: [0.5, 0, 0] }],
    [blocker],
    { radius: 1.5, minNormalDot: 0.8 },
  );
  assert.equal(output, pass.outputBuffer);
  assert.deepEqual(mock.events, [
    'write:128', 'write:48', 'write:16', 'begin', 'dispatch:1', 'end', 'submit',
  ]);
  assert.equal(mock.scopes.length, 0);
  pass.dispose();
  assert.equal(mock.buffers.every((buffer) => buffer.destroyCalls === 1), true);
  assert.equal(mock.input.destroyCalls, 0, 'caller owns the input buffer');
});

test('rejects bad capacities, options and geometry before writing to the queue', async () => {
  const mock = mockDevice();
  await assert.rejects(createTerraPatchGiSpatialGpuPass(mock.device, 4, 2, {
    ...mock.input, size: 4,
  } as GPUBuffer), /space for patchCapacity/);
  await assert.rejects(createTerraPatchGiSpatialGpuPass(mock.device, 4, 2, {
    ...mock.input, usage: 2,
  } as GPUBuffer), /STORAGE usage/);
  const pass = await createTerraPatchGiSpatialGpuPass(mock.device, 1, 0, mock.input);
  mock.events.length = 0;
  assert.throws(() => pass.encode([patch, patch], [], { radius: 1 }), /patchCapacity/);
  assert.throws(() => pass.encode([patch], [], { radius: 0 }), TerraPatchGiSpatialGpuError);
  assert.throws(() => pass.encode([patch], [], { radius: 1, minNormalDot: 1 }), /minNormalDot/);
  assert.equal(mock.events.length, 0);
  pass.dispose();
});

test('device loss cleans only owned resources and makes the pass unusable', async () => {
  const mock = mockDevice();
  const pass = await createTerraPatchGiSpatialGpuPass(mock.device, 2, 0, mock.input);
  mock.lose();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(pass.deviceLost, true);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCalls >= 1));
  assert.equal(mock.input.destroyCalls, 0);
  assert.throws(() => pass.encode([patch], [], { radius: 1 }), /device is lost/);
  pass.dispose();
});
