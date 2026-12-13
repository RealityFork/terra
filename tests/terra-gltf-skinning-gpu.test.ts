import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuSkinningDeformer,
  GltfGpuSkinningError,
  validateGltfGpuSkinningPose,
  validateGltfGpuSkinningSource,
  type GltfGpuSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';

function source(): GltfGpuSkinningSource {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 1,
  };
}

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

interface FakeBuffer {
  size: number;
  usage: number;
  mapState: GPUBufferMapState;
  destroyed: number;
  data: ArrayBuffer;
  destroy(): void;
}

function fakeDevice(): { device: GPUDevice; created: FakeBuffer[]; writes: number[]; submits: number[] } {
  class FakeBufferImpl implements FakeBuffer {
    size: number;
    usage: number;
    mapState: GPUBufferMapState = 'unmapped';
    destroyed = 0;
    data: ArrayBuffer;
    constructor(descriptor: GPUBufferDescriptor) {
      this.size = descriptor.size;
      this.usage = descriptor.usage;
      this.data = new ArrayBuffer(this.size);
      if (descriptor.mappedAtCreation) this.mapState = 'mapped';
    }
    getMappedRange(): ArrayBuffer { return this.data; }
    unmap(): void { this.mapState = 'unmapped'; }
    destroy(): void { this.destroyed += 1; }
  }
  const created: FakeBuffer[] = [];
  const writes: number[] = [];
  const submits: number[] = [];
  const device = {
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: {
      writeBuffer(buffer: FakeBuffer, offset: number, data: ArrayBufferView) {
        writes.push(buffer.size);
        new Uint8Array(buffer.data, offset, data.byteLength).set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
      },
      submit(commands: readonly unknown[]) { submits.push(commands.length); },
    },
    createBuffer(descriptor: GPUBufferDescriptor) { const buffer = new FakeBufferImpl(descriptor); created.push(buffer); return buffer; },
    createShaderModule() { return {}; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
    pushErrorScope() {},
    async popErrorScope() { return null; },
  };
  return { device: device as unknown as GPUDevice, created, writes, submits };
}

function encoderProbe(): { encoder: GPUCommandEncoder; dispatched: number[]; copied: number[]; descriptors: GPUComputePassDescriptor[] } {
  const dispatched: number[] = [];
  const copied: number[] = [];
  const descriptors: GPUComputePassDescriptor[] = [];
  const encoder = {
    beginComputePass(descriptor?: GPUComputePassDescriptor) {
      descriptors.push(descriptor ?? {});
      return {
        setPipeline() {},
        setBindGroup() {},
        dispatchWorkgroups(count: number) { dispatched.push(count); },
        end() {},
      };
    },
    copyBufferToBuffer(_src: unknown, _srcOffset: number, _dst: unknown, _dstOffset: number, size: number) { copied.push(size); },
    finish() { return {} as GPUCommandBuffer; },
  };
  return { encoder: encoder as unknown as GPUCommandEncoder, dispatched, copied, descriptors };
}

test('source validation rejects malformed attributes and enforces snapshot cap', () => {
  const valid = source();
  assert.deepEqual(validateGltfGpuSkinningSource(valid), { vertexCount: 3, jointCount: 1, snapshotBytes: 168 });
  assert.throws(() => validateGltfGpuSkinningSource(valid, 100), /snapshot exceeds/);
  assert.throws(() => validateGltfGpuSkinningSource({ ...valid, normals: new Float32Array(6) }), /mismatched vertex/);
  assert.throws(() => validateGltfGpuSkinningSource({ ...valid, jointIndices0: new Uint32Array(11) }), /mismatched vertex/);
  assert.throws(() => validateGltfGpuSkinningSource({ ...valid, weights0: new Float32Array([1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]) }), /sum to one/);
  assert.throws(() => validateGltfGpuSkinningSource({ ...valid, weights0: new Float32Array(valid.weights0.length) }), /sum to one/);
  assert.throws(() => validateGltfGpuSkinningSource({ ...valid, jointIndices0: new Uint32Array([1, 0, 0, 0, ...valid.jointIndices0.slice(4)]) }), /out of range/);
});

test('source validation rejects duplicate positive joint influences and allows zero-weight duplicates', () => {
  const valid = source();
  assert.doesNotThrow(() => validateGltfGpuSkinningSource(valid));
  assert.throws(() => validateGltfGpuSkinningSource({
    ...valid,
    weights0: new Float32Array([0.5, 0.5, 0, 0, ...valid.weights0.slice(4)]),
  }), /repeats with non-zero weights/);
});

test('source weight tolerance matches the CPU validator at Float32 boundaries', () => {
  const valid = source();
  validateGltfGpuSkinningSource({
    ...valid,
    jointCount: 2,
    jointIndices0: new Uint32Array([0, 1, 0, 0, ...valid.jointIndices0.slice(4)]),
    weights0: new Float32Array([0.5, 0.5000001192092896, 0, 0, ...valid.weights0.slice(4)]),
  });
  validateGltfGpuSkinningSource({
    ...valid,
    weights0: new Float32Array([1.0000001192092896, 0, 0, 0, ...valid.weights0.slice(4)]),
  });
  assert.throws(() => validateGltfGpuSkinningSource({
    ...valid,
    weights0: new Float32Array([1.000000238418579, 0, 0, 0, ...valid.weights0.slice(4)]),
  }), /sum to one/);
  assert.throws(() => validateGltfGpuSkinningSource({
    ...valid,
    jointCount: 2,
    jointIndices0: new Uint32Array([0, 1, 0, 0, ...valid.jointIndices0.slice(4)]),
    weights0: new Float32Array([0.5000029802322388, 0.5, 0, 0, ...valid.weights0.slice(4)]),
  }), /sum to one/);
});

test('pose preflight accepts reflected transforms and rejects singular/non-affine poses', () => {
  const reflected = identity();
  reflected[0] = -1;
  validateGltfGpuSkinningPose(source(), reflected);
  const singular = identity();
  singular[10] = 0;
  assert.throws(() => validateGltfGpuSkinningPose(source(), singular), /singular\/ill-conditioned/);
  const projective = identity();
  projective[3] = 1e-6;
  assert.throws(() => validateGltfGpuSkinningPose(source(), projective), /affine/);
  assert.throws(() => validateGltfGpuSkinningPose(source(), new Float32Array(15)), /MAT4/);
});

test('deformer reuses buffers with submit-before-update pose sequencing and disposes idempotently', async () => {
  const fake = fakeDevice();
  const deformer = await createGltfGpuSkinningDeformer(fake.device, source());
  const outputPositions = deformer.positionsBuffer;
  const outputNormals = deformer.normalsBuffer;
  const beforeBuffers = fake.created.length;
  const beforePose = encoderProbe();
  assert.throws(() => deformer.encode(beforePose.encoder), /updatePose/);

  const pose0 = encoderProbe();
  deformer.updatePose(identity());
  deformer.encode(pose0.encoder);
  assert.equal('timestampWrites' in pose0.descriptors[0], false, 'default path must not attach timestamp queries');
  fake.device.queue.submit([pose0.encoder.finish()]);

  const timestampProbe = encoderProbe();
  const querySet = {} as GPUQuerySet;
  const timestampWrites: GPUComputePassTimestampWrites = {
    querySet,
    beginningOfPassWriteIndex: 4,
    endOfPassWriteIndex: 5,
  };
  deformer.updatePose(identity());
  deformer.encode(timestampProbe.encoder, timestampWrites);
  assert.equal(timestampProbe.descriptors[0].timestampWrites, timestampWrites, 'diagnostic descriptor is forwarded unchanged');
  fake.device.queue.submit([timestampProbe.encoder.finish()]);

  const translated = identity();
  translated[12] = 2;
  const pose1 = encoderProbe();
  deformer.updatePose(translated);
  deformer.encode(pose1.encoder);
  fake.device.queue.submit([pose1.encoder.finish()]);

  const reflected = identity();
  reflected[0] = -1;
  const pose2 = encoderProbe();
  deformer.updatePose(reflected);
  deformer.encode(pose2.encoder);
  const statusTarget = fake.device.createBuffer({ size: 8, usage: 0x08 });
  deformer.copyValidationStatus(pose2.encoder, statusTarget, 4);
  fake.device.queue.submit([pose2.encoder.finish()]);

  assert.equal(deformer.positionsBuffer, outputPositions);
  assert.equal(deformer.normalsBuffer, outputNormals);
  assert.equal(fake.created.length, beforeBuffers + 1);
  assert.deepEqual([pose0.dispatched[0], pose1.dispatched[0], pose2.dispatched[0]], [1, 1, 1]);
  assert.deepEqual(fake.submits, [1, 1, 1, 1]);
  assert.equal(fake.writes.length, 8);
  assert.deepEqual(pose2.copied, [4]);
  assert.throws(() => deformer.copyValidationStatus(pose2.encoder, statusTarget, 2), /aligned/);
  const owned = fake.created.filter((buffer) => buffer !== statusTarget);
  deformer.dispose();
  deformer.dispose();
  assert.ok(owned.every((buffer) => buffer.destroyed === 1));
  assert.throws(() => deformer.updatePose(identity()), /disposed/);
  assert.throws(() => deformer.encode(pose2.encoder), /disposed/);
});

test('invalid source fails before any GPU allocation', async () => {
  const fake = fakeDevice();
  const bad = { ...source(), jointCount: 0 };
  await assert.rejects(createGltfGpuSkinningDeformer(fake.device, bad), GltfGpuSkinningError);
  assert.equal(fake.created.length, 0);
});
