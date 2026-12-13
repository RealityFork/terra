import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraTemporalGpuPass,
  validateTerraTemporalGpuConfig,
  type TerraTemporalGpuBuffers,
  type TerraTemporalGpuConfig,
  type TerraTemporalGpuLimits,
} from '../src/terra/gi/temporal/gi-temporal-accumulation-gpu.ts';

const STORAGE = 0x80;
const limits: TerraTemporalGpuLimits = {
  maxBufferSize: 16_000_000,
  maxStorageBufferBindingSize: 16_000_000,
  maxUniformBufferBindingSize: 48,
  maxComputeWorkgroupsPerDimension: 128,
  maxStorageBuffersPerShaderStage: 8,
};
function makeConfig(): TerraTemporalGpuConfig {
  const sizes: Record<keyof TerraTemporalGpuBuffers, number> = {
    currentRadiance: 9 * 7 * 16,
    currentDepth: 9 * 7 * 4,
    currentNormals: 9 * 7 * 16,
    historyRadiance: 5 * 3 * 16,
    historyDepth: 5 * 3 * 4,
    historyNormals: 5 * 3 * 16,
    historyUv: 9 * 7 * 8,
  };
  const buffers = Object.fromEntries(
    Object.entries(sizes).map(([name, size]) => [name, { size, usage: STORAGE }]),
  ) as unknown as TerraTemporalGpuBuffers;
  return { width: 9, height: 7, historyWidth: 5, historyHeight: 3, buffers };
}

test('validates padded-storage contracts and odd-dimension workgroup rounding', () => {
  assert.deepEqual(validateTerraTemporalGpuConfig(makeConfig(), limits), {
    pixelCount: 63,
    historyPixelCount: 15,
    currentRadianceBytes: 63 * 16,
    historyRadianceBytes: 15 * 16,
    workgroupsX: 2,
    workgroupsY: 1,
  });
});

test('binds validated input prefixes when caller buffers exceed storage binding limits', async () => {
  const inputNames: (keyof TerraTemporalGpuBuffers)[] = [
    'currentRadiance', 'currentDepth', 'currentNormals',
    'historyRadiance', 'historyDepth', 'historyNormals', 'historyUv',
  ];
  const buffers = Object.fromEntries(inputNames.map((name) => [
    name,
    { size: 128, usage: STORAGE, destroy() {} },
  ])) as unknown as TerraTemporalGpuBuffers;
  const smallLimits = {
    maxBufferSize: 1024,
    maxStorageBufferBindingSize: 64,
    maxUniformBufferBindingSize: 48,
    maxComputeWorkgroupsPerDimension: 128,
    maxStorageBuffersPerShaderStage: 8,
  };
  const config: TerraTemporalGpuConfig = {
    width: 1, height: 1, historyWidth: 1, historyHeight: 1, buffers,
  };
  let capturedEntries: Array<{ binding: number; resource: { buffer: GPUBuffer; size?: number } }> = [];
  const device = {
    limits: smallLimits,
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    popErrorScope: async () => null,
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBuffer: (descriptor: { size: number; usage: number }) => ({
      size: descriptor.size, usage: descriptor.usage, destroy() {},
    }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: (descriptor: { entries: Array<{ binding: number; resource: unknown }> }) => {
      capturedEntries = descriptor.entries.map((entry) => ({
        binding: entry.binding,
        resource: entry.resource as { buffer: GPUBuffer; size?: number },
      }));
      return {};
    },
  } as unknown as GPUDevice;

  const pass = await createTerraTemporalGpuPass(device, config);
  assert.deepEqual(
    capturedEntries.slice(0, 7).map((entry) => entry.resource.size),
    [16, 4, 16, 16, 4, 16, 8],
  );
  pass.dispose();
});

test('rejects low storage-buffer, uniform and dispatch limits', () => {
  assert.throws(() => validateTerraTemporalGpuConfig(makeConfig(), { ...limits, maxStorageBuffersPerShaderStage: 7 }), /eight storage buffers/);
  assert.throws(() => validateTerraTemporalGpuConfig(makeConfig(), { ...limits, maxUniformBufferBindingSize: 47 }), /maxUniformBufferBindingSize/);
  assert.throws(() => validateTerraTemporalGpuConfig(makeConfig(), { ...limits, maxComputeWorkgroupsPerDimension: 1 }), /maxComputeWorkgroupsPerDimension/);
});

test('rejects undersized or non-storage input buffers and excessive history size', () => {
  const undersized = makeConfig();
  (undersized.buffers.currentRadiance as unknown as { size: number }).size = 1;
  assert.throws(() => validateTerraTemporalGpuConfig(undersized, limits), /currentRadiance buffer must contain/);
  const wrongUsage = makeConfig();
  (wrongUsage.buffers.historyUv as unknown as { usage: number }).usage = 0x08;
  assert.throws(() => validateTerraTemporalGpuConfig(wrongUsage, limits), /historyUv buffer must have STORAGE/);
  assert.throws(() => validateTerraTemporalGpuConfig(
    { ...makeConfig(), historyWidth: 5000, historyHeight: 1000 }, limits,
  ), /pixel counts must not exceed/);
});

test('rejects invalid bounded history options', () => {
  assert.throws(() => validateTerraTemporalGpuConfig({ ...makeConfig(), options: { historyWeight: 0.99 } }, limits), /historyWeight/);
  assert.throws(() => validateTerraTemporalGpuConfig({ ...makeConfig(), options: { normalDotThreshold: 1.1 } }, limits), /normalDotThreshold/);
  assert.throws(() => validateTerraTemporalGpuConfig({ ...makeConfig(), options: { neighborhoodClampExpansion: Number.MAX_VALUE } }, limits), /Float32/);
});
