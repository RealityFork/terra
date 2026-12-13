import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfIndirectSkinningDeformer,
  type GltfIndirectSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

interface MockBuffer {
  readonly size: number;
  readonly usage: number;
  readonly data: ArrayBuffer;
  mapState: GPUBufferMapState;
  destroyCount: number;
  unmapCount: number;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

function source(): GltfIndirectSkinningSource {
  return {
    positions: new Float32Array([0, 0, 0]),
    normals: new Float32Array([0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0]),
    indices: new Uint16Array([0, 0, 0]),
    jointCount: 1,
  };
}

function mockDevice(options: {
  readonly getMappedRangeError?: Error;
  readonly unmapError?: Error;
  readonly destroyError?: Error;
  readonly popError?: Error;
} = {}): { readonly device: GPUDevice; readonly buffers: MockBuffer[]; readonly pops: number[] } {
  const buffers: MockBuffer[] = [];
  const pops: number[] = [];
  const device = {
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: { writeBuffer() {} },
    pushErrorScope(_filter: GPUErrorFilter) {},
    async popErrorScope() {
      pops.push(1);
      if (options.popError) throw options.popError;
      return null;
    },
    createBuffer(descriptor: GPUBufferDescriptor): MockBuffer {
      const buffer: MockBuffer = {
        size: descriptor.size,
        usage: descriptor.usage,
        data: new ArrayBuffer(descriptor.size),
        mapState: descriptor.mappedAtCreation ? 'mapped' : 'unmapped',
        destroyCount: 0,
        unmapCount: 0,
        getMappedRange(): ArrayBuffer {
          if (options.getMappedRangeError) throw options.getMappedRangeError;
          return this.data;
        },
        unmap(): void {
          this.unmapCount += 1;
          if (options.unmapError) throw options.unmapError;
          this.mapState = 'unmapped';
        },
        destroy(): void {
          this.destroyCount += 1;
          if (options.destroyError) throw options.destroyError;
        },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() { return {}; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  };
  return { device: device as unknown as GPUDevice, buffers, pops };
}

test('indirect mapped-range failure destroys the untracked buffer and preserves the primary error', async () => {
  const primary = new Error('indirect getMappedRange failed');
  const fake = mockDevice({
    getMappedRangeError: primary,
    popError: new Error('scope cleanup failed'),
    destroyError: new Error('destroy cleanup failed'),
  });

  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, source()),
    (error) => error === primary,
  );
  assert.equal(fake.buffers.length, 1);
  assert.equal(fake.buffers[0]!.destroyCount, 1);
  assert.equal(fake.buffers[0]!.unmapCount, 1);
  assert.equal(fake.pops.length, 2);
});

test('indirect dispose releases retained CPU snapshots deterministically without GC', async () => {
  const fake = mockDevice();
  const deformer = await createGltfIndirectSkinningDeformer(fake.device, source());
  assert.equal(deformer.cpuSnapshotBytes, 62);
  assert.equal(deformer.retainedCpuSnapshotBytes, deformer.cpuSnapshotBytes);

  deformer.dispose();
  assert.equal(deformer.retainedCpuSnapshotBytes, 0);
  assert.equal(deformer.cpuSnapshotBytes, 62, 'creation metadata remains available after disposal');
  assert.ok(fake.buffers.length > 0);
  assert.ok(fake.buffers.every((buffer) => buffer.destroyCount === 1));

  deformer.dispose();
  assert.equal(deformer.retainedCpuSnapshotBytes, 0);
  assert.throws(() => deformer.updatePose(new Float32Array([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
  ])), /disposed/);
});

test('indirect input snapshot ignores subclass slice overrides and validates the owned copies', async () => {
  class SpoofedFloat32Array extends Float32Array {
    override slice(): Float32Array { return new Float32Array(this.length).fill(Number.NaN); }
  }
  class SpoofedUint32Array extends Uint32Array {
    override slice(): Uint32Array { return new Uint32Array(this.length).fill(99); }
  }
  class SpoofedUint16Array extends Uint16Array {
    override slice(): Uint16Array { return new Uint16Array(this.length).fill(99); }
  }

  const valid = source();
  const fake = mockDevice();
  const deformer = await createGltfIndirectSkinningDeformer(fake.device, {
    ...valid,
    positions: new SpoofedFloat32Array(valid.positions),
    normals: new SpoofedFloat32Array(valid.normals),
    jointIndices0: new SpoofedUint32Array(valid.jointIndices0),
    weights0: new SpoofedFloat32Array(valid.weights0),
    indices: new SpoofedUint16Array(valid.indices),
  });

  assert.deepEqual(Array.from(new Uint32Array(fake.buffers[2]!.data)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(new Float32Array(fake.buffers[3]!.data)), [1, 0, 0, 0]);
  assert.deepEqual(Array.from(new Uint16Array(fake.buffers.at(-1)!.data).subarray(0, 3)), [0, 0, 0]);
  deformer.dispose();
});

test('indirect SharedArrayBuffer source is copied once and later mutations cannot affect uploaded snapshots', async () => {
  if (typeof SharedArrayBuffer === 'undefined') return;
  const valid = source();
  const positions = new Float32Array(new SharedArrayBuffer(valid.positions.byteLength));
  const normals = new Float32Array(new SharedArrayBuffer(valid.normals.byteLength));
  const joints = new Uint32Array(new SharedArrayBuffer(valid.jointIndices0.byteLength));
  const weights = new Float32Array(new SharedArrayBuffer(valid.weights0.byteLength));
  const indices = new Uint16Array(new SharedArrayBuffer(valid.indices.byteLength));
  positions.set(valid.positions);
  normals.set(valid.normals);
  joints.set(valid.jointIndices0);
  weights.set(valid.weights0);
  indices.set(valid.indices);

  const fake = mockDevice();
  const deformer = await createGltfIndirectSkinningDeformer(fake.device, {
    positions, normals, jointIndices0: joints, weights0: weights, indices, jointCount: 1,
  });
  positions[0] = Number.NaN;
  normals.fill(0);
  joints[0] = 99;
  weights.fill(0);
  indices[0] = 99;

  assert.deepEqual(Array.from(new Float32Array(fake.buffers[0]!.data).subarray(0, 4)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(new Uint32Array(fake.buffers[2]!.data)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(new Float32Array(fake.buffers[3]!.data)), [1, 0, 0, 0]);
  assert.deepEqual(Array.from(new Uint16Array(fake.buffers.at(-1)!.data).subarray(0, 3)), [0, 0, 0]);
  deformer.dispose();
});

test('indirect unmap failure destroys the mapped buffer and preserves the primary error', async () => {
  const primary = new Error('indirect unmap failed');
  const fake = mockDevice({ unmapError: primary });

  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, source()),
    (error) => error === primary,
  );
  assert.equal(fake.buffers.length, 1);
  assert.equal(fake.buffers[0]!.destroyCount, 1);
  assert.equal(fake.buffers[0]!.unmapCount, 2);
  assert.equal(fake.pops.length, 2);
});
