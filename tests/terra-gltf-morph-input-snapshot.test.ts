import assert from 'node:assert/strict';
import { runInNewContext } from 'node:vm';
import test from 'node:test';
import {
  GltfGpuMorphError,
  createGltfGpuMorphDeformer,
  validateGltfGpuMorphSource,
  type GltfGpuMorphSource,
} from '../src/terra/gltf/animation/gltf-morph-gpu.ts';

class MockBuffer {
  readonly data: ArrayBuffer;
  destroyed = false;
  constructor(readonly label: string, size: number) { this.data = new ArrayBuffer(size); }
  getMappedRange(): ArrayBuffer { return this.data; }
  unmap(): void {}
  destroy(): void { this.destroyed = true; }
}

function mockDevice() {
  const buffers: MockBuffer[] = [];
  let createBufferCalls = 0;
  const device = {
    limits: {
      maxStorageBuffersPerShaderStage: 8,
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
    },
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(descriptor: { label: string; size: number }) {
      createBufferCalls += 1;
      const buffer = new MockBuffer(descriptor.label, descriptor.size);
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    async createComputePipelineAsync() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
  };
  return {
    device: device as unknown as GPUDevice,
    buffers,
    get createBufferCalls() { return createBufferCalls; },
  };
}

function readF32(buffer: MockBuffer): number[] {
  return Array.from(new Float32Array(buffer.data));
}

test('deformer snapshots getter-backed source once and uploads only its validated snapshot', async () => {
  const basePositions = new Float32Array([1, 2, 3]);
  const poisonPositions = new Float32Array([Number.NaN, 2, 3]);
  const baseNormals = new Float32Array([0, 0, 1]);
  const positionDelta = new Float32Array([4, 5, 6]);
  const counts = { positions: 0, normals: 0, targets: 0, delta: 0 };
  const target = Object.defineProperty({}, 'positionDeltas', {
    get() {
      counts.delta += 1;
      return counts.delta === 1 ? positionDelta : new Float32Array([Number.NaN, 0, 0]);
    },
  });
  const input = Object.defineProperties({}, {
    positions: { get() { counts.positions += 1; return counts.positions === 1 ? basePositions : poisonPositions; } },
    normals: { get() { counts.normals += 1; return baseNormals; } },
    targets: { get() { counts.targets += 1; return [target]; } },
  }) as GltfGpuMorphSource;
  const mock = mockDevice();

  const deformer = await createGltfGpuMorphDeformer(mock.device, input);

  assert.deepEqual(counts, { positions: 1, normals: 1, targets: 1, delta: 1 });
  assert.deepEqual(readF32(mock.buffers[0]!), [1, 2, 3, 0]);
  assert.deepEqual(readF32(mock.buffers[2]!), [4, 5, 6, 0]);
  deformer.dispose();
});

test('uses intrinsic typed-array length and buffer instead of subclass overrides', () => {
  const values = new Float32Array([0, 0, 0, 1, 0, 0]);
  Object.defineProperty(values, 'length', { configurable: true, get: () => 3 });
  Object.defineProperty(values, 'buffer', {
    configurable: true,
    get: () => new SharedArrayBuffer(24),
  });
  Object.defineProperty(values, 'slice', {
    configurable: true,
    value: () => new Float32Array([Number.NaN, 0, 0]),
  });
  const candidate: GltfGpuMorphSource = {
    positions: values,
    normals: new Float32Array([0, 0, 1, 0, 0, 1]),
    targets: [],
  };

  assert.equal(validateGltfGpuMorphSource(candidate).vertexCount, 2);
});

test('rejects SharedArrayBuffer-backed base and target data before GPU allocation', async (t) => {
  if (typeof SharedArrayBuffer === 'undefined') {
    t.skip('SharedArrayBuffer is unavailable in this runtime');
    return;
  }
  const shared = new Float32Array(new SharedArrayBuffer(24));
  shared.set([0, 0, 0, 1, 0, 0]);

  assert.throws(() => validateGltfGpuMorphSource(sourceWithPositions(shared)), /SharedArrayBuffer/);
  assert.throws(() => validateGltfGpuMorphSource(sourceWithTarget(shared)), /SharedArrayBuffer/);

  const mock = mockDevice();
  await assert.rejects(createGltfGpuMorphDeformer(mock.device, sourceWithPositions(shared)), GltfGpuMorphError);
  assert.equal(mock.createBufferCalls, 0);
});

test('rejects cross-realm SharedArrayBuffer-backed data', (t) => {
  if (typeof SharedArrayBuffer === 'undefined') {
    t.skip('SharedArrayBuffer is unavailable in this runtime');
    return;
  }
  const foreignBuffer = runInNewContext('new SharedArrayBuffer(24)') as SharedArrayBuffer;
  const values = new Float32Array(foreignBuffer);
  values.set([0, 0, 0, 1, 0, 0]);

  assert.throws(() => validateGltfGpuMorphSource(sourceWithPositions(values)), /SharedArrayBuffer/);
});

test('source arrays are detached from caller mutations after validation', () => {
  const positions = new Float32Array([0, 0, 0]);
  const candidate = sourceWithPositions(positions);
  assert.equal(validateGltfGpuMorphSource(candidate).vertexCount, 1);
  positions[0] = Number.NaN;
  assert.throws(() => validateGltfGpuMorphSource(candidate), /finite Float32/);
});

function sourceWithPositions(positions: Float32Array): GltfGpuMorphSource {
  return {
    positions,
    normals: new Float32Array([0, 0, 1, 0, 0, 1]).subarray(0, positions.length),
    targets: [],
  };
}

function sourceWithTarget(positionDeltas: Float32Array): GltfGpuMorphSource {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1]),
    targets: [{ positionDeltas }],
  };
}
