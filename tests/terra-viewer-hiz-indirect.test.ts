import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerHiZIndirectDrawFilter,
  packViewerHiZClusterDraws,
} from '../src/terra/viewer/geometry/viewer-hiz-indirect.ts';

function gpuConstants(): void {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, INDIRECT: 256, UNIFORM: 64 },
  });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { COMPUTE: 4 } });
}

test('draw metadata preserves fixed ranges and validates indexed draw bounds', () => {
  const bytes = packViewerHiZClusterDraws([
    { indexCount: 6, firstIndex: 12 },
    { indexCount: 3, firstIndex: 18, baseVertex: -2 },
  ]);
  const view = new DataView(bytes.buffer);
  assert.equal(view.getUint32(0, true), 6);
  assert.equal(view.getUint32(4, true), 12);
  assert.equal(view.getInt32(8, true), 0);
  assert.equal(view.getUint32(16, true), 3);
  assert.equal(view.getUint32(20, true), 18);
  assert.equal(view.getInt32(24, true), -2);
  assert.throws(() => packViewerHiZClusterDraws([{ indexCount: 4, firstIndex: 0 }]), /indexCount/);
  assert.throws(() => packViewerHiZClusterDraws([{ indexCount: 3, firstIndex: -1 }]), /firstIndex/);
  assert.throws(() => packViewerHiZClusterDraws([{ indexCount: 3, firstIndex: 0, baseVertex: 0x80000000 }]), /baseVertex/);
});

function mockDevice(featureAvailable: boolean, failBufferAt = -1) {
  const buffers: Array<{ destroyed: number }> = [];
  let creates = 0;
  let dispatches = 0;
  const device = {
    limits: {
      maxBufferSize: 1024 * 1024,
      maxStorageBufferBindingSize: 1024 * 1024,
      maxUniformBufferBindingSize: 64 * 1024,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    features: { has(name: string) { return name === 'indirect-first-instance' && featureAvailable; } },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer() {
      creates += 1;
      if (creates === failBufferAt) throw new Error('mock allocation error');
      const state = { destroyed: 0 };
      buffers.push(state);
      return { destroy() { state.destroyed += 1; } };
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipeline: () => ({}),
    createBindGroup: () => ({}),
    get dispatches() { return dispatches; },
    incrementDispatch() { dispatches += 1; },
  } as unknown as GPUDevice & { dispatches: number; incrementDispatch(): void };
  return { device, buffers, get creates() { return creates; } };
}

test('filter works without indirect-first-instance and always uses the zero-first-instance path', async () => {
  gpuConstants();
  const mock = mockDevice(false);
  const visibilityBuffer = { size: 8, usage: 128 } as GPUBuffer;
  const filter = await createViewerHiZIndirectDrawFilter(mock.device, visibilityBuffer, [
    { indexCount: 3, firstIndex: 0 },
    { indexCount: 3, firstIndex: 3 },
  ]);
  assert.equal(filter.indirectFirstInstanceFeatureAvailable, false);
  assert.equal(filter.usesZeroFirstInstance, true);
  let dispatches = 0;
  filter.encode({
    beginComputePass: () => ({
      setPipeline() {},
      setBindGroup() {},
      dispatchWorkgroups() { dispatches += 1; },
      end() {},
    }),
  } as unknown as GPUCommandEncoder);
  assert.equal(dispatches, 1);
  filter.dispose();
  filter.dispose();
  assert.ok(mock.buffers.length > 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
  assert.throws(() => filter.encode({} as GPUCommandEncoder), /disposed/);
});

test('filter reports an available optional feature without changing command contract', async () => {
  gpuConstants();
  const mock = mockDevice(true);
  const filter = await createViewerHiZIndirectDrawFilter(
    mock.device, { size: 4, usage: 128 } as GPUBuffer, [{ indexCount: 3, firstIndex: 0 }],
  );
  assert.equal(filter.indirectFirstInstanceFeatureAvailable, true);
  assert.equal(filter.usesZeroFirstInstance, true);
  filter.dispose();
});

test('filter rejects undersized/non-storage visibility and rolls back partial allocation', async () => {
  gpuConstants();
  const mock = mockDevice(false);
  await assert.rejects(
    createViewerHiZIndirectDrawFilter(mock.device, { size: 3, usage: 128 } as GPUBuffer, [
      { indexCount: 3, firstIndex: 0 },
    ]),
    /visibilityBuffer/,
  );
  await assert.rejects(
    createViewerHiZIndirectDrawFilter(mock.device, { size: 4, usage: 4 } as GPUBuffer, [
      { indexCount: 3, firstIndex: 0 },
    ]),
    /visibilityBuffer/,
  );
  assert.equal(mock.creates, 0);

  const partial = mockDevice(false, 2);
  await assert.rejects(
    createViewerHiZIndirectDrawFilter(partial.device, { size: 4, usage: 128 } as GPUBuffer, [
      { indexCount: 3, firstIndex: 0 },
    ]),
    /mock allocation error/,
  );
  assert.equal(partial.buffers.length, 1);
  assert.equal(partial.buffers[0]!.destroyed, 1);
});
