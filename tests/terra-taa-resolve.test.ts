import assert from 'node:assert/strict';
import test from 'node:test';
import {
  resolveTerraTaaImage,
  TerraTaaResolveError,
  TERRA_TAA_MAX_PIXELS,
  TERRA_TAA_RESOLVE_WGSL,
  validateTerraTaaGpuConfig,
  type TerraTaaGpuConfig,
} from '../src/terra/postprocess/taa-resolve.ts';

function frame(width: number, height: number, overrides: Partial<Parameters<typeof resolveTerraTaaImage>[0]> = {}) {
  const count = width * height;
  return {
    width, height,
    historyWidth: width, historyHeight: height,
    historyValid: true,
    currentColor: new Float32Array(count * 4).fill(0.5),
    currentDepth: new Float32Array(count).fill(2),
    motion: new Float32Array(count * 2),
    historyColor: new Float32Array(count * 4).fill(0.5),
    historyDepth: new Float32Array(count).fill(2),
    ...overrides,
  };
}

test('reset returns current linear RGBA exactly and resize requires invalidated history', () => {
  const currentColor = new Float32Array([0.2, 0.3, 0.4, 0.7]);
  const reset = resolveTerraTaaImage({
    width: 1, height: 1, historyWidth: 1, historyHeight: 1,
    historyValid: false, currentColor, currentDepth: new Float32Array([0]),
    motion: new Float32Array([0, 0]),
  });
  assert.deepEqual([...reset], [...currentColor]);
  assert.throws(
    () => resolveTerraTaaImage({
      ...frame(1, 1), currentColor: new Float32Array(0), historyValid: false,
    }),
    /currentColor must be Float32 RGBA/,
  );
  assert.throws(
    () => resolveTerraTaaImage({
      ...frame(1, 1), historyWidth: 2, historyColor: new Float32Array(8), historyDepth: new Float32Array(2),
    }),
    /valid history must match current dimensions/,
  );
});

test('neighborhood clamp limits a one-pixel history outlier and keeps current alpha', () => {
  const input = frame(1, 1, {
    currentColor: new Float32Array([0.2, 0.4, 0.6, 0.25]),
    historyColor: new Float32Array([0.8, 0.6, 0.4, 1]),
    historyWeight: 0.5,
    neighborhoodExpansion: 0,
  });
  assert.deepEqual([...resolveTerraTaaImage(input)], [...input.currentColor]);
});

test('reprojection samples prior pixel from backward motion and clamps to local neighborhood', () => {
  const input = frame(3, 1, {
    currentColor: new Float32Array([
      0.1, 0.1, 0.1, 1,
      0.5, 0.5, 0.5, 1,
      0.9, 0.9, 0.9, 1,
    ]),
    historyColor: new Float32Array([
      0.2, 0.2, 0.2, 1,
      0.3, 0.3, 0.3, 1,
      8, 8, 8, 1,
    ]),
    motion: new Float32Array([0, 0, 1, 0, 0, 0]),
    historyWeight: 0.5,
    neighborhoodExpansion: 0,
  });
  const output = resolveTerraTaaImage(input);
  assert.equal(output[4], Math.fround(0.5 * 0.5 + 0.9 * 0.5));
  assert.equal(output[8], Math.fround(0.9));
});

test('depth disocclusion, background, and out-of-frame motion reject history', () => {
  const input = frame(3, 1, {
    currentColor: new Float32Array([
      0.2, 0.2, 0.2, 1,
      0.4, 0.4, 0.4, 1,
      0.6, 0.6, 0.6, 1,
    ]),
    historyColor: new Float32Array(12).fill(1),
    historyDepth: new Float32Array([20, 20, 2]),
    currentDepth: new Float32Array([2, 2, 2]),
    motion: new Float32Array([0, 0, 0, 0, 100, 0]),
    relativeDepthThreshold: 0.01,
    neighborhoodExpansion: 1,
  });
  assert.deepEqual([...resolveTerraTaaImage(input)], [...input.currentColor]);
});

test('last pixel centers remain valid on all frame edges', () => {
  const input = frame(3, 1, {
    currentColor: new Float32Array([
      0, 0, 0, 1,
      1, 1, 1, 1,
      0, 0, 0, 1,
    ]),
    historyColor: new Float32Array(12).fill(1),
    historyDepth: new Float32Array([2, 2, 2]),
    historyWeight: 0.5,
    neighborhoodExpansion: 0,
  });
  const output = resolveTerraTaaImage(input);
  assert.equal(output[0], 0.5, 'left edge should accept history at center x=0.5');
  assert.equal(output[8], 0.5, 'right edge should accept history at center x=width-0.5');
});

test('invalid current color fails closed to transparent black; malformed array lengths reject', () => {
  const input = frame(2, 1, {
    currentColor: new Float32Array([0.2, 0.4, 0.6, 1, NaN, 0, 0, 1]),
    historyColor: new Float32Array(8).fill(1),
  });
  assert.deepEqual([...resolveTerraTaaImage(input).slice(4)], [0, 0, 0, 0]);
  assert.throws(
    () => resolveTerraTaaImage({ ...input, motion: new Float32Array(3) }),
    /motion must have two Float32 values/,
  );
});

test('bounded dimensions, parameters, and resize/reset flags are validated', () => {
  assert.throws(
    () => resolveTerraTaaImage({ ...frame(1, 1), historyWeight: 0.96 }),
    /historyWeight must be finite/,
  );
  assert.throws(
    () => resolveTerraTaaImage({ ...frame(1, 1), relativeDepthThreshold: -0.1 }),
    /relativeDepthThreshold/,
  );
  assert.throws(
    () => resolveTerraTaaImage({
      width: TERRA_TAA_MAX_PIXELS + 1, height: 1,
      historyWidth: TERRA_TAA_MAX_PIXELS + 1, historyHeight: 1,
      historyValid: false, currentColor: new Float32Array(0), currentDepth: new Float32Array(0), motion: new Float32Array(0),
    }),
    /must not exceed/,
  );
});

test('GPU config checks six storage bindings, capacities, and separate output ownership', () => {
  const buffers = {
    currentColor: { size: 64, usage: 0x80 } as GPUBuffer,
    currentDepth: { size: 16, usage: 0x80 } as GPUBuffer,
    motion: { size: 32, usage: 0x80 } as GPUBuffer,
    historyColor: { size: 64, usage: 0x80 } as GPUBuffer,
    historyDepth: { size: 16, usage: 0x80 } as GPUBuffer,
    outputColor: { size: 64, usage: 0x80 } as GPUBuffer,
  };
  const config: TerraTaaGpuConfig = {
    width: 2, height: 2, historyWidth: 2, historyHeight: 2, historyValid: true, buffers,
  };
  const limits = {
    maxBufferSize: 1024, maxStorageBufferBindingSize: 1024, maxUniformBufferBindingSize: 32,
    maxComputeWorkgroupsPerDimension: 8, maxStorageBuffersPerShaderStage: 6,
  };
  assert.equal(validateTerraTaaGpuConfig(config, limits).pixelCount, 4);
  assert.throws(
    () => validateTerraTaaGpuConfig(config, { ...limits, maxStorageBuffersPerShaderStage: 5 }),
    /six storage buffers/,
  );
  assert.throws(
    () => validateTerraTaaGpuConfig({ ...config, buffers: { ...buffers, motion: { size: 4, usage: 0x80 } as GPUBuffer } }, limits),
    /motion buffer must contain/,
  );
  assert.throws(
    () => validateTerraTaaGpuConfig({ ...config, buffers: { ...buffers, outputColor: buffers.currentColor } }, limits),
    /must not alias/,
  );
});

test('WGSL compute path exposes the documented bounded bindings and compute entry point', () => {
  for (const binding of ['0', '1', '2', '3', '4', '5', '6']) {
    assert.ok(TERRA_TAA_RESOLVE_WGSL.includes('@binding(' + binding + ')'));
  }
  assert.ok(TERRA_TAA_RESOLVE_WGSL.includes('@workgroup_size(8, 8, 1)'));
  assert.ok(TERRA_TAA_RESOLVE_WGSL.includes('fn main(@builtin(global_invocation_id)'));
});
