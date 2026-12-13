import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfIndirectSkinningDeformer,
  GltfIndirectSkinningError,
  type GltfIndirectSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

interface FakeBuffer {
  size: number; usage: number; mapState: GPUBufferMapState; destroyed: number; data: ArrayBuffer;
  getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void;
}
function fakeDevice(): {
  device: GPUDevice; buffers: FakeBuffer[]; writes: number; submissions: number;
  clears: number; passes: number; dispatches: number[]; passDescriptors: GPUComputePassDescriptor[]; state: { writes: number; submissions: number; clears: number; passes: number; dispatches: number[]; passDescriptors: GPUComputePassDescriptor[] };
} {
  class Buffer implements FakeBuffer {
    size: number; usage: number; mapState: GPUBufferMapState = 'unmapped'; destroyed = 0; data: ArrayBuffer;
    constructor(descriptor: GPUBufferDescriptor) {
      if (descriptor.mappedAtCreation && descriptor.size % 4 !== 0) throw new Error('mappedAtCreation size must be multiple of four');
      this.size = descriptor.size; this.usage = descriptor.usage; this.data = new ArrayBuffer(this.size);
      if (descriptor.mappedAtCreation) this.mapState = 'mapped';
    }
    getMappedRange(): ArrayBuffer { return this.data; }
    unmap(): void { this.mapState = 'unmapped'; }
    destroy(): void { this.destroyed += 1; }
  }
  const buffers: Buffer[] = [];
  const state = { writes: 0, submissions: 0, clears: 0, passes: 0, dispatches: [] as number[], passDescriptors: [] as GPUComputePassDescriptor[] };
  const device = {
    limits: { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 20, maxComputeWorkgroupsPerDimension: 65535 },
    queue: {
      writeBuffer(buffer: Buffer, offset: number, data: ArrayBufferView) {
        state.writes += 1;
        new Uint8Array(buffer.data, offset, data.byteLength).set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
      },
      submit(commands: readonly unknown[]) { state.submissions += commands.length; },
    },
    createBuffer(descriptor: GPUBufferDescriptor) { const b = new Buffer(descriptor); buffers.push(b); return b; },
    createShaderModule() { return {}; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
    pushErrorScope() {},
    async popErrorScope() { return null; },
  };
  const values = {
    device: device as unknown as GPUDevice,
    buffers,
    state,
    get writes() { return state.writes; },
    get submissions() { return state.submissions; },
    get clears() { return state.clears; },
    get passes() { return state.passes; },
    dispatches: state.dispatches,
    passDescriptors: state.passDescriptors,
  };
  return values;
}
function source(): GltfIndirectSkinningSource {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
    weights0: new Float32Array([0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0]),
    indices: new Uint16Array([0, 1, 2]),
    jointCount: 2,
  };
}
function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function encoderProbe(fake: ReturnType<typeof fakeDevice>): GPUCommandEncoder {
  return {
    clearBuffer() { fake.state.clears += 1; },
    beginComputePass(descriptor?: GPUComputePassDescriptor) {
      fake.state.passes += 1;
      fake.state.passDescriptors.push(descriptor ?? {});
      return {
        setPipeline() {}, setBindGroup() {},
        dispatchWorkgroups(count: number) { fake.state.dispatches.push(count); },
        end() {},
      };
    },
    copyBufferToBuffer() {},
    finish() { return {} as GPUCommandBuffer; },
  } as unknown as GPUCommandEncoder;
}

test('source validation checks the indexed draw template, array bounds, and snapshot cap before allocation', async () => {
  const fake = fakeDevice();
  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, { ...source(), indices: new Uint16Array([0, 1, 3]) }),
    /missing vertex/,
  );
  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, { ...source(), indices: new Uint16Array([0, 1]) }),
    /triangle list/,
  );
  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, source(), { maxCpuSnapshotBytes: 1 }),
    /snapshot exceeds/,
  );
  assert.equal(fake.buffers.length, 0);
});

test('source validation rejects duplicate positive joint influences and allows zero-weight duplicates', async () => {
  const fake = fakeDevice();
  const valid = source();
  const accepted = await createGltfIndirectSkinningDeformer(fake.device, valid);
  accepted.dispose();
  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, {
      ...valid,
      jointIndices0: new Uint32Array([0, 0, 0, 0, ...valid.jointIndices0.slice(4)]),
      weights0: new Float32Array([0.25, 0.25, 0.5, 0, ...valid.weights0.slice(4)]),
    }),
    /repeats with non-zero weights/,
  );
});

test('source weight tolerance matches the shared Float32 boundary', async () => {
  const fake = fakeDevice();
  const valid = source();
  const accepted = await createGltfIndirectSkinningDeformer(fake.device, {
    ...valid,
    jointIndices0: new Uint32Array([0, 1, 0, 0, ...valid.jointIndices0.slice(4)]),
    weights0: new Float32Array([0.5, 0.5000001192092896, 0, 0, ...valid.weights0.slice(4)]),
  });
  accepted.dispose();

  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, {
      ...valid,
      weights0: new Float32Array([1.000000238418579, 0, 0, 0, ...valid.weights0.slice(4)]),
    }),
    /sum to one/,
  );
  await assert.rejects(
    createGltfIndirectSkinningDeformer(fake.device, {
      ...valid,
      jointIndices0: new Uint32Array([0, 1, 0, 0, ...valid.jointIndices0.slice(4)]),
      weights0: new Float32Array([0.5000029802322388, 0.5, 0, 0, ...valid.weights0.slice(4)]),
    }),
    /sum to one/,
  );
});

test('pose upload is O(joints) preflight and encode emits clear, skin, then finalize', async () => {
  const fake = fakeDevice();
  const api = await createGltfIndirectSkinningDeformer(fake.device, source());
  assert.equal(api.indexFormat, 'uint16');
  assert.equal(api.indexCount, 3);
  assert.equal(api.indexBuffer.size, 8, '3 uint16 indices require a padded 8-byte mapped allocation');
  assert.equal(api.drawIndirectBuffer.size, 20);
  assert.throws(() => api.encodeFrame(encoderProbe(fake)), /updatePose/);

  const encoder0 = encoderProbe(fake);
  api.updatePose(new Float32Array([...identity(), ...identity()]));
  api.encodeFrame(encoder0);
  assert.equal(fake.state.passDescriptors.some((descriptor) => 'timestampWrites' in descriptor), false, 'default path creates no timestamp descriptors');
  fake.device.queue.submit([encoder0.finish()]);
  assert.equal(fake.clears, 1);

  const timestampEncoder = encoderProbe(fake);
  api.updatePose(new Float32Array([...identity(), ...identity()]));
  const skinTimestamp = {
    querySet: {} as GPUQuerySet,
    beginningOfPassWriteIndex: 0,
    endOfPassWriteIndex: 1,
  } satisfies GPUComputePassTimestampWrites;
  const finalizeTimestamp = {
    querySet: skinTimestamp.querySet,
    beginningOfPassWriteIndex: 2,
    endOfPassWriteIndex: 3,
  } satisfies GPUComputePassTimestampWrites;
  api.encodeFrame(timestampEncoder, { skin: skinTimestamp, finalize: finalizeTimestamp });
  assert.equal(fake.state.passDescriptors[2].timestampWrites, skinTimestamp);
  assert.equal(fake.state.passDescriptors[3].timestampWrites, finalizeTimestamp);
  fake.device.queue.submit([timestampEncoder.finish()]);
  assert.equal(fake.passes, 4);
  assert.deepEqual(fake.dispatches, [1, 1, 1, 1]);

  const nonAffine = new Float32Array([...identity(), ...identity()]);
  nonAffine[3] = 0.01;
  assert.throws(() => api.updatePose(nonAffine), /affine/);
  const nonFinite = new Float32Array([...identity(), ...identity()]);
  nonFinite[16] = Infinity;
  assert.throws(() => api.updatePose(nonFinite), /finite/);
  assert.equal(fake.writes, 2, 'invalid matrix upload must not reach the queue');

  const encoder1 = encoderProbe(fake);
  const reflected = new Float32Array([...identity(), ...identity()]);
  reflected[16] = -1;
  api.updatePose(reflected);
  api.encodeFrame(encoder1);
  fake.device.queue.submit([encoder1.finish()]);
  assert.equal(fake.writes, 3);
  assert.deepEqual(fake.dispatches, [1, 1, 1, 1, 1, 1]);
  assert.equal(fake.submissions, 3);

  api.dispose();
  api.dispose();
  assert.ok(fake.buffers.every((buffer) => buffer.destroyed === 1));
  assert.throws(() => api.updatePose(identity()), /disposed/);
});
