import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuSkinningDeformer,
  type GltfGpuSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';

interface MockBuffer {
  readonly size: number;
  readonly usage: number;
  mapState: GPUBufferMapState;
  destroyCount: number;
  unmapCount: number;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

function source(): GltfGpuSkinningSource {
  return {
    positions: new Float32Array([0, 0, 0]),
    normals: new Float32Array([0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0]),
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
        mapState: descriptor.mappedAtCreation ? 'mapped' : 'unmapped',
        destroyCount: 0,
        unmapCount: 0,
        getMappedRange(): ArrayBuffer {
          if (options.getMappedRangeError) throw options.getMappedRangeError;
          return new ArrayBuffer(this.size);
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

test('mapped-range failure destroys the untracked buffer and preserves the first error', async () => {
  const primary = new Error('getMappedRange failed');
  const fake = mockDevice({
    getMappedRangeError: primary,
    popError: new Error('scope cleanup failed'),
    destroyError: new Error('destroy cleanup failed'),
  });

  await assert.rejects(
    createGltfGpuSkinningDeformer(fake.device, source()),
    (error) => error === primary,
  );
  assert.equal(fake.buffers.length, 1);
  assert.equal(fake.buffers[0]!.destroyCount, 1);
  assert.equal(fake.buffers[0]!.mapState, 'unmapped', 'best-effort unmap is attempted before destruction');
  assert.equal(fake.buffers[0]!.unmapCount, 1);
  assert.equal(fake.pops.length, 2, 'validation and OOM scopes are both popped');
});

test('unmap failure destroys the mapped buffer and preserves the original unmap error', async () => {
  const primary = new Error('unmap failed');
  const fake = mockDevice({ unmapError: primary });

  await assert.rejects(
    createGltfGpuSkinningDeformer(fake.device, source()),
    (error) => error === primary,
  );
  assert.equal(fake.buffers.length, 1);
  assert.equal(fake.buffers[0]!.destroyCount, 1);
  assert.equal(fake.buffers[0]!.unmapCount, 2, 'one best-effort retry is made before destruction');
  assert.equal(fake.pops.length, 2);
});

test('dispose releases retained CPU preflight snapshots deterministically without GC', async () => {
  const fake = mockDevice();
  const deformer = await createGltfGpuSkinningDeformer(fake.device, source());
  assert.ok(deformer.cpuSnapshotBytes > 0);
  assert.equal(deformer.retainedCpuSnapshotBytes, deformer.cpuSnapshotBytes);

  deformer.dispose();
  assert.equal(deformer.retainedCpuSnapshotBytes, 0);
  assert.equal(deformer.cpuSnapshotBytes, 56, 'creation metadata remains available after disposal');
  assert.ok(fake.buffers.every((buffer) => buffer.destroyCount === 1));

  deformer.dispose();
  assert.equal(deformer.retainedCpuSnapshotBytes, 0);
  assert.throws(() => deformer.updatePose(new Float32Array([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
  ])), /disposed/);
});
