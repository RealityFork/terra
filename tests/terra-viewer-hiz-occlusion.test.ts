import assert from 'node:assert/strict';
import test from 'node:test';
import { buildViewerHiZDepthPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';
import {
  createViewerHiZOcclusionPass,
  evaluateViewerHiZOcclusion,
  type ViewerHiZScreenBounds,
} from '../src/terra/viewer/geometry/viewer-hiz-occlusion.ts';

function flatDepth(width: number, height: number, depth: number) {
  return buildViewerHiZDepthPyramid(width, height, new Float32Array(width * height).fill(depth));
}

test('CPU predicate uses the maximum over every overlapping cell and requires depth separation', () => {
  const levels = flatDepth(4, 4, 0.25);
  const candidates: ViewerHiZScreenBounds[] = [
    { minX: 0, minY: 0, maxX: 2, maxY: 2, nearestDepth: 0.8 },
    { minX: 1, minY: 1, maxX: 3, maxY: 3, nearestDepth: 0.1 },
    { minX: 2, minY: 0, maxX: 4, maxY: 2, nearestDepth: 0.2500005 },
    { minX: 0, minY: 0, maxX: 4, maxY: 4, nearestDepth: 0.251 },
  ];
  const results = evaluateViewerHiZOcclusion(4, 4, levels, candidates);
  assert.deepEqual(results.map((result) => result.visible), [false, true, true, false]);
  assert.deepEqual(results.map((result) => result.reason), [
    'occluded', 'depth-visible', 'depth-visible', 'occluded',
  ]);
  assert.ok(results.every((result) => result.mipLevel !== undefined));
  assert.ok(results.every((result) => result.maximumOccluderDepth === Math.fround(0.25)));
});

test('near-plane, viewport, NaN, and malformed bounds fail open as visible', () => {
  const results = evaluateViewerHiZOcclusion(4, 3, flatDepth(4, 3, 0.1), [
    { minX: 0, minY: 0, maxX: 1, maxY: 1, nearestDepth: 0.9, crossesNearPlane: true },
    { minX: 3, minY: 1, maxX: 5, maxY: 2, nearestDepth: 0.9 },
    { minX: Number.NaN, minY: 0, maxX: 1, maxY: 1, nearestDepth: 0.9 },
    { minX: 0, minY: 0, maxX: 1, maxY: 1, nearestDepth: Number.NaN },
    { minX: 2, minY: 1, maxX: 2, maxY: 2, nearestDepth: 0.9 },
    null,
  ]);
  assert.deepEqual(results.map((result) => result.visible), [true, true, true, true, true, true]);
  assert.deepEqual(results.map((result) => result.reason), [
    'near-plane', 'outside-viewport', 'invalid-bounds', 'invalid-depth',
    'invalid-bounds', 'invalid-bounds',
  ]);
});

test('coarse mip query preserves a far depth sample anywhere under the screen rectangle', () => {
  const source = new Float32Array(8 * 8).fill(0.1);
  source[6 * 8 + 6] = 0.9;
  const levels = buildViewerHiZDepthPyramid(8, 8, source);
  const result = evaluateViewerHiZOcclusion(8, 8, levels, [
    { minX: 0, minY: 0, maxX: 8, maxY: 8, nearestDepth: 0.8 },
  ])[0]!;
  assert.equal(result.visible, true);
  assert.equal(result.maximumOccluderDepth, Math.fround(0.9));
  assert.ok((result.mipLevel ?? 0) > 0, 'query exercises a reduced pyramid level');
});

test('NPOT right and bottom edge bounds use retained edge texels', () => {
  const levels = flatDepth(5, 3, 0.5);
  const result = evaluateViewerHiZOcclusion(5, 3, levels, [
    { minX: 4.1, minY: 2.1, maxX: 5, maxY: 3, nearestDepth: 0.9 },
  ])[0]!;
  assert.equal(result.visible, false);
  assert.equal(result.reason, 'occluded');
  assert.equal(result.maximumOccluderDepth, Math.fround(0.5));
});

test('pyramid mismatch fails open and bias validation rejects unsafe values', () => {
  const result = evaluateViewerHiZOcclusion(5, 3, flatDepth(4, 3, 0.5), [
    { minX: 0, minY: 0, maxX: 1, maxY: 1, nearestDepth: 0.9 },
  ])[0]!;
  assert.deepEqual(result, { visible: true, reason: 'pyramid-mismatch' });
  assert.throws(() => evaluateViewerHiZOcclusion(4, 4, flatDepth(4, 4, 0.2), [], { depthBias: -0.1 }), /depthBias/);
  assert.throws(() => evaluateViewerHiZOcclusion(4, 4, flatDepth(4, 4, 0.2), [], { depthBias: Number.NaN }), /depthBias/);
});

function installGpuConstants(): void {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64 },
  });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { COMPUTE: 4 } });
}

function fakeDevice(failAt = -1) {
  const buffers: Array<{ destroyed: number }> = [];
  let createBufferCount = 0;
  let writeCount = 0;
  const device = {
    limits: {
      maxBufferSize: 1024 * 1024,
      maxStorageBufferBindingSize: 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: { writeBuffer() { writeCount += 1; } },
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer() {
      createBufferCount += 1;
      if (createBufferCount === failAt) throw new Error('mock buffer failure');
      const state = { destroyed: 0 };
      buffers.push(state);
      return { destroy() { state.destroyed += 1; } };
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipeline: () => ({}),
    createBindGroup: () => ({}),
  } as unknown as GPUDevice;
  return {
    device,
    buffers,
    get createBufferCount() { return createBufferCount; },
    get writeCount() { return writeCount; },
  };
}

function mockGpuPyramid() {
  return {
    width: 4,
    height: 4,
    levels: [
      { width: 4, height: 4, byteLength: 64, buffer: {} as GPUBuffer },
      { width: 2, height: 2, byteLength: 16, buffer: {} as GPUBuffer },
      { width: 1, height: 1, byteLength: 4, buffer: {} as GPUBuffer },
    ],
  };
}

test('GPU pass dispatches each mip, updates fixed-size query lists, and disposes idempotently', async () => {
  installGpuConstants();
  const device = fakeDevice();
  const candidates: ViewerHiZScreenBounds[] = [
    { minX: 0, minY: 0, maxX: 1, maxY: 1, nearestDepth: 0.8 },
    { minX: 1, minY: 1, maxX: 4, maxY: 4, nearestDepth: 0.1 },
  ];
  const pass = await createViewerHiZOcclusionPass(device.device, mockGpuPyramid(), candidates);
  let dispatches = 0;
  pass.encode({
    beginComputePass: () => ({
      setPipeline() {},
      setBindGroup() {},
      dispatchWorkgroups() { dispatches += 1; },
      end() {},
    }),
  } as unknown as GPUCommandEncoder, candidates);
  assert.equal(pass.queryCount, 2);
  assert.equal(pass.resultByteLength, 8);
  assert.equal(dispatches, 3);
  assert.ok(device.writeCount >= 5, 'initial/current query and each mip params are uploaded');
  pass.dispose();
  pass.dispose();
  assert.ok(device.buffers.length > 0);
  assert.ok(device.buffers.every((buffer) => buffer.destroyed === 1));
  assert.throws(() => pass.encode({} as GPUCommandEncoder, candidates), /disposed/);
});

test('GPU pass rejects configured caps before allocation and rolls back partial allocations', async () => {
  installGpuConstants();
  const overCap = fakeDevice();
  const candidates = Array.from({ length: 2 }, () => ({
    minX: 0, minY: 0, maxX: 1, maxY: 1, nearestDepth: 0.8,
  }));
  await assert.rejects(
    createViewerHiZOcclusionPass(overCap.device, mockGpuPyramid(), candidates, { maxCandidateCount: 1 }),
    /maxCandidateCount/,
  );
  assert.equal(overCap.createBufferCount, 0);

  const partial = fakeDevice(2);
  await assert.rejects(
    createViewerHiZOcclusionPass(partial.device, mockGpuPyramid(), candidates),
    /mock buffer failure/,
  );
  assert.equal(partial.buffers.length, 1);
  assert.equal(partial.buffers[0]!.destroyed, 1);
});
