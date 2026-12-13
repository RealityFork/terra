import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildViewerHiZDepthPyramid,
  planViewerHiZPyramid,
} from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';

test('NPOT plan uses ceil reduction and retains a final 1x1 level', () => {
  const plan = planViewerHiZPyramid(5, 3);
  assert.deepEqual(plan.levels.map(({ width, height }) => [width, height]), [
    [5, 3], [3, 2], [2, 1], [1, 1],
  ]);
  assert.equal(plan.totalBytes, (15 + 6 + 2 + 1) * 4);
});

test('CPU max-reduction oracle conservatively preserves odd edge texels at every level', () => {
  const input = new Float32Array([
    0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9, 0.11,
    0.12, 0.13, 0.14, 0.15, 0.99,
  ]);
  const pyramid = buildViewerHiZDepthPyramid(5, 3, input);
  assert.deepEqual(pyramid.map(({ width, height }) => [width, height]), [
    [5, 3], [3, 2], [2, 1], [1, 1],
  ]);
  assert.deepEqual([...pyramid[1]!.data], [0.7, 0.9, 0.5, 0.13, 0.15, 0.99].map(Math.fround));
  assert.deepEqual([...pyramid[2]!.data], [0.9, 0.99].map(Math.fround));
  assert.deepEqual([...pyramid[3]!.data], [Math.fround(0.99)]);
  assert.equal(input[14], Math.fround(0.99), 'the oracle leaves caller input unchanged');
});

test('1x1 and thin dimensions produce complete pyramids without dropping samples', () => {
  const single = buildViewerHiZDepthPyramid(1, 1, new Float32Array([0.625]));
  assert.equal(single.length, 1);
  assert.deepEqual([...single[0]!.data], [0.625]);

  const column = buildViewerHiZDepthPyramid(1, 5, new Float32Array([0.1, 0.2, 0.9, 0.4, 0.5]));
  assert.deepEqual(column.map(({ width, height }) => [width, height]), [[1, 5], [1, 3], [1, 2], [1, 1]]);
  assert.deepEqual([...column.at(-1)!.data], [Math.fround(0.9)]);
});

test('planner rejects unsafe dimensions and GPU/aggregate budget overflow', () => {
  assert.throws(() => planViewerHiZPyramid(0, 4), /positive safe integers/);
  assert.throws(() => planViewerHiZPyramid(9, 4, { maxDimension: 8 }), /maxDimension/);
  assert.throws(() => planViewerHiZPyramid(8, 8, { maxBufferSize: 255 }), /buffer size limits/);
  assert.throws(() => planViewerHiZPyramid(8, 8, { maxStorageBufferBindingSize: 255 }), /buffer size limits/);
  assert.throws(() => planViewerHiZPyramid(8, 8, { maxTotalBytes: 300 }), /maxTotalBytes/);
});

test('CPU oracle rejects wrong shape and non-forward-Z values', () => {
  assert.throws(() => buildViewerHiZDepthPyramid(2, 2, new Float32Array([0, 1, 0])), /exactly width\*height/);
  assert.throws(() => buildViewerHiZDepthPyramid(2, 2, new Float32Array([0, 1, 0, Number.NaN])), /finite forward-Z/);
  assert.throws(() => buildViewerHiZDepthPyramid(2, 2, new Float32Array([0, 1, 0, 1.01])), /finite forward-Z/);
});

function installGpuMockConstants(): void {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 128, COPY_SRC: 4, UNIFORM: 64, COPY_DST: 8 },
  });
  Object.defineProperty(globalThis, 'GPUShaderStage', {
    configurable: true,
    value: { COMPUTE: 4 },
  });
}

function createMockDevice(failBufferAt = -1): {
  device: GPUDevice;
  buffers: Array<{ destroyed: number }>;
  getBufferCalls(): number;
} {
  const buffers: Array<{ destroyed: number }> = [];
  let bufferCalls = 0;
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups() {},
    end() {},
  };
  const device = {
    limits: {
      maxTextureDimension2D: 64,
      maxBufferSize: 1024 * 1024,
      maxStorageBufferBindingSize: 1024 * 1024,
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    popErrorScope: async () => null,
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipeline: () => ({}),
    createBindGroup: () => ({}),
    createBuffer() {
      bufferCalls += 1;
      if (bufferCalls === failBufferAt) throw new Error('mock allocation failure');
      const item = { destroyed: 0 };
      buffers.push(item);
      return { destroy() { item.destroyed += 1; } };
    },
    createCommandEncoder: () => ({ beginComputePass: () => pass }),
  } as unknown as GPUDevice;
  return { device, buffers, getBufferCalls: () => bufferCalls };
}

test('GPU resource lifecycle disposes idempotently and cleans partial allocation failures', async () => {
  installGpuMockConstants();
  const { createViewerHiZPyramid } = await import('../src/terra/viewer/geometry/viewer-hiz-pyramid.ts');
  const successful = createMockDevice();
  const pyramid = await createViewerHiZPyramid(successful.device, 3, 3, {} as GPUTextureView);
  let dispatches = 0;
  pyramid.encode({
    beginComputePass: () => ({
      setPipeline() {},
      setBindGroup() {},
      dispatchWorkgroups() { dispatches += 1; },
      end() {},
    }),
  } as unknown as GPUCommandEncoder);
  assert.equal(dispatches, pyramid.levels.length);
  pyramid.dispose();
  pyramid.dispose();
  assert.ok(successful.buffers.length > 0);
  assert.ok(successful.buffers.every((buffer) => buffer.destroyed === 1));
  assert.throws(() => pyramid.encode({} as GPUCommandEncoder), /disposed/);

  const partial = createMockDevice(3);
  await assert.rejects(
    createViewerHiZPyramid(partial.device, 3, 3, {} as GPUTextureView),
    /Could not create WebGPU Hi-Z pyramid: mock allocation failure/,
  );
  assert.equal(partial.getBufferCalls(), 3);
  assert.ok(partial.buffers.length > 0);
  assert.ok(partial.buffers.every((buffer) => buffer.destroyed === 1));
});
