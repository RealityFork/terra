import assert from 'node:assert/strict';
import test from 'node:test';
import { createGltfGpuSkinningDeformer, type GltfGpuSkinningSource } from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';
import { createGltfIndirectSkinningDeformer, type GltfIndirectSkinningSource } from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

interface FakeBuffer {
  readonly id: number;
  readonly label: string;
  readonly size: number;
  readonly usage: number;
  readonly data: ArrayBuffer;
  mapState: GPUBufferMapState;
  destroyed: number;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface Event {
  readonly kind: 'write' | 'submit' | 'dispatch' | 'clear';
  readonly bufferId?: number;
  readonly label?: string;
  readonly id?: number;
  readonly value?: number;
}
function fakeDevice() {
  const buffers: FakeBuffer[] = [];
  const events: Event[] = [];
  let nextBufferId = 1;
  let nextEncoderId = 1;
  class Buffer implements FakeBuffer {
    readonly id = nextBufferId++;
    readonly label: string;
    readonly size: number;
    readonly usage: number;
    readonly data: ArrayBuffer;
    mapState: GPUBufferMapState = 'unmapped';
    destroyed = 0;
    constructor(descriptor: GPUBufferDescriptor) {
      this.label = descriptor.label ?? '';
      this.size = descriptor.size;
      this.usage = descriptor.usage;
      this.data = new ArrayBuffer(this.size);
      if (descriptor.mappedAtCreation) this.mapState = 'mapped';
    }
    getMappedRange() { return this.data; }
    unmap() { this.mapState = 'unmapped'; }
    destroy() { this.destroyed += 1; }
  }
  const device = {
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: {
      writeBuffer(buffer: FakeBuffer, offset: number, data: ArrayBufferView) {
        new Uint8Array(buffer.data, offset, data.byteLength).set(
          new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength),
        );
        events.push({ kind: 'write', bufferId: buffer.id, label: buffer.label });
      },
      submit(commands: readonly { id?: number }[]) {
        for (const command of commands) events.push({ kind: 'submit', id: command.id });
      },
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = new Buffer(descriptor);
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() { return {}; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createCommandEncoder() {
      const id = nextEncoderId++;
      return {
        clearBuffer() { events.push({ kind: 'clear', id }); },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() { events.push({ kind: 'dispatch', id }); },
            end() {},
          };
        },
        copyBufferToBuffer() {},
        finish() { return { id } as GPUCommandBuffer; },
      };
    },
  };
  return { device: device as unknown as GPUDevice, buffers, events };
}

function identityWithX(x: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, 0, 0, 1,
  ]);
}
function directSource(): GltfGpuSkinningSource {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array(12),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 1,
  };
}
function indirectSource(): GltfIndirectSkinningSource {
  return {
    ...directSource(),
    indices: new Uint16Array([0, 1, 2]),
  };
}
function xTranslation(buffer: FakeBuffer): number {
  return new Float32Array(buffer.data)[12]!;
}

test('direct skin deformers keep per-instance pose/output buffers independent across submitted in-flight frames', async () => {
  const gpu = fakeDevice();
  const a = await createGltfGpuSkinningDeformer(gpu.device, directSource());
  const b = await createGltfGpuSkinningDeformer(gpu.device, directSource());
  const aMatrices = gpu.buffers.find(buffer => buffer.label === 'skinning joint matrices')!;
  const bMatrices = gpu.buffers.filter(buffer => buffer.label === 'skinning joint matrices')[1]!;
  assert.notEqual(aMatrices, bMatrices);
  assert.notEqual(a.positionsBuffer, b.positionsBuffer);
  assert.notEqual(a.normalsBuffer, b.normalsBuffer);

  a.updatePose(identityWithX(1));
  const a0 = gpu.device.createCommandEncoder();
  a.encode(a0);
  gpu.device.queue.submit([a0.finish()]);
  b.updatePose(identityWithX(7));
  const b0 = gpu.device.createCommandEncoder();
  b.encode(b0);
  gpu.device.queue.submit([b0.finish()]);
  a.updatePose(identityWithX(2));
  const a1 = gpu.device.createCommandEncoder();
  a.encode(a1);
  gpu.device.queue.submit([a1.finish()]);

  assert.equal(xTranslation(aMatrices), 2);
  assert.equal(xTranslation(bMatrices), 7);
  const matrixWrites = gpu.events.filter(event => event.kind === 'write' && event.label === 'skinning joint matrices');
  const submits = gpu.events.filter(event => event.kind === 'submit');
  assert.deepEqual(matrixWrites.map(event => event.bufferId), [aMatrices.id, bMatrices.id, aMatrices.id]);
  assert.equal(submits.length, 3);
  const a0Write = gpu.events.indexOf(matrixWrites[0]!);
  const a0Submit = gpu.events.findIndex(event => event.kind === 'submit' && event.id === 1);
  const b0Write = gpu.events.indexOf(matrixWrites[1]!);
  const b0Submit = gpu.events.findIndex(event => event.kind === 'submit' && event.id === 2);
  const a1Write = gpu.events.indexOf(matrixWrites[2]!);
  assert.ok(a0Write < a0Submit && a0Submit < b0Write && b0Write < b0Submit && b0Submit < a1Write);

  a.dispose();
  b.dispose();
});

test('indirect skin deformers isolate indirect/status/output buffers while the queue carries multiple frames in flight', async () => {
  const gpu = fakeDevice();
  const a = await createGltfIndirectSkinningDeformer(gpu.device, indirectSource());
  const b = await createGltfIndirectSkinningDeformer(gpu.device, indirectSource());
  assert.notEqual(a.drawIndirectBuffer, b.drawIndirectBuffer);
  assert.notEqual(a.positionsBuffer, b.positionsBuffer);
  assert.notEqual(a.normalsBuffer, b.normalsBuffer);
  assert.notEqual(a.indexBuffer, b.indexBuffer);

  const aMatrices = gpu.buffers.find(buffer => buffer.label === 'indirect skin joint matrices')!;
  const bMatrices = gpu.buffers.filter(buffer => buffer.label === 'indirect skin joint matrices')[1]!;
  assert.notEqual(aMatrices, bMatrices);

  a.updatePose(identityWithX(1));
  const a0 = gpu.device.createCommandEncoder();
  a.encodeFrame(a0);
  gpu.device.queue.submit([a0.finish()]);
  b.updatePose(identityWithX(7));
  const b0 = gpu.device.createCommandEncoder();
  b.encodeFrame(b0);
  gpu.device.queue.submit([b0.finish()]);
  a.updatePose(identityWithX(2));
  const a1 = gpu.device.createCommandEncoder();
  a.encodeFrame(a1);
  gpu.device.queue.submit([a1.finish()]);

  assert.equal(xTranslation(aMatrices), 2);
  assert.equal(xTranslation(bMatrices), 7);
  const matrixWrites = gpu.events.filter(event => event.kind === 'write' && event.label === 'indirect skin joint matrices');
  assert.deepEqual(matrixWrites.map(event => event.bufferId), [aMatrices.id, bMatrices.id, aMatrices.id]);
  assert.deepEqual(gpu.events.filter(event => event.kind === 'submit').map(event => event.id), [1, 2, 3]);
  assert.deepEqual(gpu.events.filter(event => event.kind === 'clear').map(event => event.id), [1, 2, 3]);
  assert.deepEqual(gpu.events.filter(event => event.kind === 'dispatch').map(event => event.id), [1, 1, 2, 2, 3, 3]);

  a.dispose();
  b.dispose();
});
