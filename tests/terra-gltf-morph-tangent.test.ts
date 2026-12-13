import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuMorphTangentDeformer,
  estimateGltfMorphTangentGpuBufferBytes,
  GltfMorphTangentError,
  morphGltfTangentsCpu,
  type GltfMorphTangentSource,
} from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

function fixture(): GltfMorphTangentSource {
  return {
    tangents: new Float32Array([
      1, 0, 0, 1,
      0, 1, 0, -1,
      0, 0, 1, 1,
    ]),
    targets: [
      new Float32Array([
        -1, 1, 0,
        1, 0, 1,
        -1, 0, 0,
      ]),
      new Float32Array([
        0, -1, 0,
        0, 0, -1,
        0, 0, 0,
      ]),
    ],
  };
}

test('CPU tangent morph accumulates xyz, normalizes, and preserves handedness exactly', () => {
  const source = fixture();
  const before = source.tangents.slice();
  const result = morphGltfTangentsCpu(source, [0.5, 0.5]).tangents;

  assert.equal(result.length, 12);
  assert.equal(result[3], 1);
  assert.equal(result[7], -1);
  assert.equal(result[11], 1);
  for (let vertex = 0; vertex < 3; vertex += 1) {
    const offset = vertex * 4;
    const length = Math.hypot(result[offset]!, result[offset + 1]!, result[offset + 2]!);
    assert.ok(Math.abs(length - 1) <= 2e-7);
  }
  assert.deepEqual(source.tangents, before);
});

test('a target cannot alter tangent handedness and xyz normalization follows all weighted deltas', () => {
  const source: GltfMorphTangentSource = {
    tangents: new Float32Array([1, 0, 0, -1]),
    targets: [new Float32Array([0, 1, 0])],
  };
  const output = morphGltfTangentsCpu(source, [1]).tangents;
  assert.ok(Math.abs(output[0]! - Math.SQRT1_2) < 1e-7);
  assert.ok(Math.abs(output[1]! - Math.SQRT1_2) < 1e-7);
  assert.equal(output[2], 0);
  assert.equal(output[3], -1);
});

test('rejects invalid handedness, malformed arrays, nonfinite values, and zero/near-zero results', () => {
  assert.throws(() => morphGltfTangentsCpu({
    tangents: new Float32Array([1, 0, 0, 0]),
    targets: [],
  }, []), /w must be exactly/);
  assert.throws(() => morphGltfTangentsCpu({
    tangents: new Float32Array([1, 0, 0, 1]),
    targets: [new Float32Array([0, 1])],
  }, [1]), /length must equal/);
  assert.throws(() => morphGltfTangentsCpu({
    tangents: new Float32Array([1, 0, 0, 1]),
    targets: [new Float32Array([-1, 0, 0])],
  }, [1]), /zero, near-zero/);
  assert.throws(() => morphGltfTangentsCpu({
    tangents: new Float32Array([Number.NaN, 0, 0, 1]),
    targets: [],
  }, []), /finite Float32/);
  assert.throws(() => morphGltfTangentsCpu(fixture(), [Number.POSITIVE_INFINITY, 0]), /finite Float32/);
});

test('rejects SharedArrayBuffer input and oversized GPU plans before creating buffers', async () => {
  if (typeof SharedArrayBuffer !== 'undefined') {
    const shared = new Float32Array(new SharedArrayBuffer(16));
    shared.set([1, 0, 0, 1]);
    assert.throws(() => morphGltfTangentsCpu({ tangents: shared, targets: [] }, []), /SharedArrayBuffer/);
  }
  const mock = mockDevice();
  await assert.rejects(
    createGltfGpuMorphTangentDeformer(mock.device, fixture(), { maxGpuBufferBytes: 16 }),
    /maxGpuBufferBytes/,
  );
  assert.equal(mock.buffers.length, 0);
});

test('GPU helper scopes setup synchronously, writes weights before compute and disposes owned buffers', async () => {
  const mock = mockDevice();
  const deformer = await createGltfGpuMorphTangentDeformer(mock.device, fixture());
  const encoder = mock.device.createCommandEncoder();
  deformer.updateWeights([0.5, 0.5]);
  deformer.encode(encoder);
  deformer.copyStatus(encoder, mock.destinationBuffer);
  mock.device.queue.submit([encoder.finish()]);
  assert.deepEqual(mock.events.filter((event) =>
    event === 'writeBuffer' || event === 'clear TANGENT morph status' ||
    event === 'morph TANGENT xyz and preserve w' || event === 'copyStatus' || event === 'submit'), [
    'writeBuffer', 'clear TANGENT morph status', 'morph TANGENT xyz and preserve w', 'copyStatus', 'submit',
  ]);
  deformer.dispose();
  deformer.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('GPU helper rolls back allocated buffers on bind-group creation failure', async () => {
  const mock = mockDevice({ failBindGroup: true });
  await assert.rejects(createGltfGpuMorphTangentDeformer(mock.device, fixture()), /bind group failed/);
  assert.ok(mock.buffers.length > 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  assert.equal(
    mock.events.filter((event) => event.startsWith('push:')).length,
    mock.events.filter((event) => event === 'pop').length,
  );
});

test('buffer estimate is bounded and includes zero-target minimum allocation', () => {
  assert.equal(estimateGltfMorphTangentGpuBufferBytes(1, 0), 84);
  assert.throws(() => estimateGltfMorphTangentGpuBufferBytes(Number.MAX_SAFE_INTEGER, 1), GltfMorphTangentError);
});

interface MockBuffer {
  readonly label: string;
  readonly size: number;
  destroyed: boolean;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

function mockDevice(options: { readonly failBindGroup?: boolean } = {}) {
  const events: string[] = [];
  const buffers: MockBuffer[] = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer() { events.push('writeBuffer'); },
      submit() { events.push('submit'); },
    },
    pushErrorScope(kind: string) { events.push('push:' + kind); },
    async popErrorScope() { events.push('pop'); return null; },
    createBuffer(descriptor: { label: string; size: number; usage: number }) {
      const buffer = {
        label: descriptor.label,
        size: descriptor.size,
        destroyed: false,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { buffer.destroyed = true; },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    async createComputePipelineAsync() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() {
      if (options.failBindGroup) throw new Error('bind group failed');
      return {};
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer() { events.push('copyStatus'); },
        beginComputePass(descriptor?: GPUComputePassDescriptor) {
          events.push(descriptor?.label ?? 'compute');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  } as unknown as GPUDevice;
  const destinationBuffer = {
    label: 'diagnostic destination',
    size: 4,
    destroyed: false,
    getMappedRange() { return new ArrayBuffer(4); },
    unmap() {},
    destroy() {},
  } as unknown as GPUBuffer;
  return { device, events, buffers, destinationBuffer };
}
