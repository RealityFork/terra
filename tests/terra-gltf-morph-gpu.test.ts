import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfGpuMorphError,
  validateGltfGpuMorphSource,
  validateGltfGpuMorphWeights,
  type GltfGpuMorphSource,
} from '../src/terra/gltf/animation/gltf-morph-gpu.ts';

function source(overrides: Partial<GltfGpuMorphSource> = {}): GltfGpuMorphSource {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1]),
    targets: [{
      positionDeltas: new Float32Array([1, 0, 0, 0, 1, 0]),
      normalDeltas: new Float32Array([0, 1, -1, 0, 1, -1]),
    }],
    ...overrides,
  };
}

const roomyLimits = {
  maxBufferSize: 1 << 20,
  maxStorageBufferBindingSize: 1 << 20,
  maxComputeWorkgroupsPerDimension: 64,
};

test('validates packed xyz source and computes conservative GPU sizes', () => {
  assert.deepEqual(validateGltfGpuMorphSource(source(), roomyLimits), {
    vertexCount: 2,
    targetCount: 1,
    outputBytes: 32,
    targetBytes: 32,
    weightBytes: 16,
  });
});

test('accepts an empty target set and counts buffers that still need minimum allocation', () => {
  const validated = validateGltfGpuMorphSource(source({ targets: [] }), roomyLimits);
  assert.equal(validated.targetCount, 0);
  assert.equal(validated.targetBytes, 16);
  assert.equal(validated.weightBytes, 16);
});

test('supports omitted per-target deltas', () => {
  const valid = source({ targets: [{}] });
  assert.equal(validateGltfGpuMorphSource(valid, roomyLimits).targetBytes, 32);
});

test('rejects malformed vertex arrays and target counts', () => {
  assert.throws(() => validateGltfGpuMorphSource(source({ positions: new Float32Array([0, 1]) })), GltfGpuMorphError);
  assert.throws(() => validateGltfGpuMorphSource(source({ normals: new Float32Array([0, 0, 1]) })), /length must equal/);
  assert.throws(() => validateGltfGpuMorphSource(source({ positions: new Float32Array() })), /at least one vertex/);
  assert.throws(() => validateGltfGpuMorphSource(source({
    targets: [{ positionDeltas: new Float32Array([0, 0, 0]) }],
  })), /length must equal/);
});

test('rejects non-finite and Float32-overflowing source components', () => {
  assert.throws(() => validateGltfGpuMorphSource(source({
    positions: new Float32Array([0, 0, Infinity, 1, 0, 0]),
  })), /finite Float32/);
  assert.throws(() => validateGltfGpuMorphSource(source({
    positions: new Float32Array([0, 0, 0, 1, 0, 0]),
    targets: [{ positionDeltas: new Float32Array([0, NaN, 0, 0, 0, 0]) }],
  })), /finite Float32/);
});

test('checks storage, allocation and workgroup limits before GPU creation', () => {
  assert.throws(
    () => validateGltfGpuMorphSource(source(), { ...roomyLimits, maxStorageBufferBindingSize: 16 }),
    /maxStorageBufferBindingSize/,
  );
  assert.throws(
    () => validateGltfGpuMorphSource(source(), { ...roomyLimits, maxBufferSize: 16 }),
    /maxBufferSize/,
  );
  const manyVertices = new Float32Array(65 * 3);
  const many = source({
    positions: manyVertices,
    normals: new Float32Array(manyVertices.length).fill(1),
    targets: [],
  });
  assert.throws(
    () => validateGltfGpuMorphSource(many, { ...roomyLimits, maxComputeWorkgroupsPerDimension: 1 }),
    /maxComputeWorkgroupsPerDimension/,
  );
});

test('validates target weight count, sign, zero and f32 range', () => {
  const packed = validateGltfGpuMorphWeights([-1, 0], 2);
  assert.equal(packed[0], -1);
  assert.equal(packed[1], 0);
  assert.throws(() => validateGltfGpuMorphWeights([1], 2), /length must equal/);
  assert.throws(() => validateGltfGpuMorphWeights([Number.NaN], 1), /finite Float32/);
  assert.throws(() => validateGltfGpuMorphWeights([Number.MAX_VALUE], 1), /finite Float32/);
});
