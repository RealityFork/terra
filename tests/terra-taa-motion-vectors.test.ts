import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeTerraTaaMotionVectors,
  packTerraTaaMotionParams,
  projectTerraTaaMotionSample,
  TERRA_TAA_MOTION_INVALID_SENTINEL,
  TERRA_TAA_MOTION_PARAMS_BYTES,
  TERRA_TAA_MOTION_WGSL,
  validateTerraTaaMotionGpuConfig,
  type TerraTaaMotionInput,
} from '../src/terra/postprocess/taa-motion-vectors.ts';

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function translated(x = 0, y = 0, z = 0): Float32Array {
  const matrix = identity();
  matrix[12] = x;
  matrix[13] = y;
  matrix[14] = z;
  return matrix;
}
function input(overrides: Partial<TerraTaaMotionInput> = {}): TerraTaaMotionInput {
  return {
    positions: new Float32Array([0, 0, 0.5, 1]),
    currentModel: identity(),
    previousModel: identity(),
    currentViewProjection: identity(),
    previousViewProjection: identity(),
    width: 8,
    height: 8,
    ...overrides,
  };
}

test('backward pixel motion uses previous minus current and flips NDC y for top-left pixels', () => {
  const data = input({ currentModel: translated(0.25, 0.25) });
  const sample = projectTerraTaaMotionSample(data, [0, 0, 0.5, 1]);
  assert.deepEqual(sample, { motionX: -1, motionY: 1, valid: true });
  assert.deepEqual([...computeTerraTaaMotionVectors(data)], [-1, 1, 1, 0]);
});

test('camera view-projection movement contributes to the same backward convention', () => {
  const data = input({ currentViewProjection: translated(0.5, 0) });
  const sample = projectTerraTaaMotionSample(data, [0, 0, 0.5, 1]);
  assert.equal(sample.motionX, -2);
  assert.equal(sample.motionY, 0);
  assert.equal(sample.valid, true);
});

test('behind-camera, outside WebGPU depth range, zero w and non-finite vertices fail closed', () => {
  const behindPrevious = computeTerraTaaMotionVectors(input({
    previousModel: translated(0, 0, -1),
    positions: new Float32Array([0, 0, 0.5, 1]),
  }));
  assert.deepEqual([...behindPrevious], [TERRA_TAA_MOTION_INVALID_SENTINEL, TERRA_TAA_MOTION_INVALID_SENTINEL, 0, 0]);

  const zeroW = computeTerraTaaMotionVectors(input({ positions: new Float32Array([0, 0, 0.5, 0]) }));
  assert.equal(zeroW[2], 0);
  const outOfDepth = computeTerraTaaMotionVectors(input({ positions: new Float32Array([0, 0, 1.5, 1]) }));
  assert.equal(outOfDepth[2], 0);
  const nonFinite = computeTerraTaaMotionVectors(input({ positions: new Float32Array([NaN, 0, 0.5, 1]) }));
  assert.equal(nonFinite[2], 0);
  assert.equal(nonFinite[0], TERRA_TAA_MOTION_INVALID_SENTINEL);
});

test('large displacement beyond TAA resolver bound emits a finite rejected sentinel', () => {
  const data = input({
    currentModel: translated(400_000, 0),
    previousModel: identity(),
  });
  const result = computeTerraTaaMotionVectors(data);
  assert.equal(result[2], 0);
  assert.ok(Number.isFinite(result[0]));
  assert.ok(result[0]! > 1_048_576);
});

test('invalid matrices, viewport and packed input dimensions are rejected', () => {
  assert.throws(() => computeTerraTaaMotionVectors(input({ currentModel: new Float32Array(15) })), /16-value/);
  const nonFinite = identity(); nonFinite[0] = Infinity;
  assert.throws(() => computeTerraTaaMotionVectors(input({ previousModel: nonFinite })), /finite float32/);
  assert.throws(() => computeTerraTaaMotionVectors(input({ width: 0 })), /viewport/);
  assert.throws(() => computeTerraTaaMotionVectors(input({ positions: new Float32Array([0, 1, 2]) })), /homogeneous vec4/);
  assert.throws(() => computeTerraTaaMotionVectors(input({ positions: new Float32Array(0) })), /non-empty/);
});

test('uniform packing has four column-major matrices followed by viewport and count', () => {
  const data = input({ currentModel: translated(3, -2, 1) });
  const packed = packTerraTaaMotionParams(data);
  assert.equal(packed.byteLength, TERRA_TAA_MOTION_PARAMS_BYTES);
  const floats = new Float32Array(packed.buffer, packed.byteOffset, 64);
  assert.equal(floats[12], 3);
  assert.equal(floats[13], -2);
  assert.equal(floats[14], 1);
  const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
  assert.equal(view.getUint32(256, true), 8);
  assert.equal(view.getUint32(260, true), 8);
  assert.equal(view.getUint32(264, true), 1);
  assert.equal(view.getUint32(268, true), 0);
});

test('GPU config validates bounded input/output buffers, usages, limits and aliasing', () => {
  const positions = { size: 64, usage: 0x80 } as GPUBuffer;
  const output = { size: 64, usage: 0x80 } as GPUBuffer;
  const config = { width: 8, height: 8, sampleCount: 4, buffers: { positions, output } };
  const limits = {
    maxBufferSize: 4096,
    maxStorageBufferBindingSize: 4096,
    maxUniformBufferBindingSize: 512,
    maxComputeWorkgroupsPerDimension: 64,
    maxStorageBuffersPerShaderStage: 2,
  };
  assert.deepEqual(validateTerraTaaMotionGpuConfig(config, limits), {
    sampleCount: 4, inputBytes: 64, outputBytes: 64, workgroups: 1,
  });
  assert.throws(
    () => validateTerraTaaMotionGpuConfig({ ...config, buffers: { positions, output: positions } }, limits),
    /must be distinct/,
  );
  assert.throws(
    () => validateTerraTaaMotionGpuConfig({ ...config, sampleCount: 5 }, limits),
    /too small/,
  );
  assert.throws(
    () => validateTerraTaaMotionGpuConfig(config, { ...limits, maxUniformBufferBindingSize: 256 }),
    /parameters exceed/,
  );
});

test('WGSL exposes the documented point projection, clip rejection and backward delta', () => {
  assert.ok(TERRA_TAA_MOTION_WGSL.includes('@workgroup_size(64, 1, 1)'));
  assert.ok(TERRA_TAA_MOTION_WGSL.includes('currentViewProjection * (params.currentModel * localPosition)'));
  assert.ok(TERRA_TAA_MOTION_WGSL.includes('previousViewProjection * (params.previousModel * localPosition)'));
  assert.ok(TERRA_TAA_MOTION_WGSL.includes('previousPixel - currentPixel'));
  assert.ok(TERRA_TAA_MOTION_WGSL.includes('v.w > 1.0e-7'));
  assert.ok(TERRA_TAA_MOTION_WGSL.includes('0.5 - currentNdc.y * 0.5'));
});
