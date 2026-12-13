import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerLodCompactor, planViewerLodCompactor } from '../src/terra/viewer/geometry/viewer-hiz-lod-instance-compactor.ts';

test('compactor preflights bounded aligned maps and resets indirect args on every frame', async () => {
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true,
    value: { STORAGE: 1, INDIRECT: 2, COPY_DST: 4 } });
  const buffers: any[] = [], writes: any[] = [], dispatches: number[] = [];
  const device: any = {
    limits: { minStorageBufferOffsetAlignment: 256, maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20 },
    createBuffer(d: any) { const b = { ...d, data: new Uint8Array(d.size), destroyed: false,
      destroy() { this.destroyed = true; } }; buffers.push(b); return b; },
    pushErrorScope() {}, async popErrorScope() { return null; },
    queue: { writeBuffer(b: any, offset: number, data: ArrayBufferView) {
      const copy = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
      b.data.set(copy, offset); writes.push({ b, copy });
    } },
    createShaderModule() { return {}; }, createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  };
  const plan = planViewerLodCompactor(3, 2, 256);
  assert.deepEqual(plan, { stride: 256, bucketCount: 4, mapBytes: 1024, argsBytes: 80, orientationBytes: 12, byteSize: 1132 });
  await assert.rejects(createViewerLodCompactor(device, [{ indexCount: 30 }], [0, 1, 0], 1), /budget/);
  await assert.rejects(createViewerLodCompactor(device, [{ indexCount: 0x1_0000_0002 }], [0], plan.byteSize), /metadata/);
  assert.equal(buffers.length, 0);
  const owner = await createViewerLodCompactor(device, [{ indexCount: 30 }, { indexCount: 12 }], [0, 1, 0], plan.byteSize);
  assert.equal(owner.byteSize, plan.byteSize);
  assert.deepEqual(owner.buckets.map(b => [b.winding, b.levelIndex, b.mapByteOffset, b.mapByteLength, b.commandByteOffset]),
    [['ccw', 0, 0, 12, 0], ['ccw', 1, 256, 12, 20], ['cw', 0, 512, 12, 40], ['cw', 1, 768, 12, 60]]);
  const input = { size: 3 * 2 * 20, usage: 1 } as GPUBuffer;
  const encoder = { beginComputePass: () => ({ setPipeline() {}, setBindGroup() {},
    dispatchWorkgroups(n: number) { dispatches.push(n); }, end() {} }) } as unknown as GPUCommandEncoder;
  owner.encode(encoder, input);
  const args = owner.buckets[0]!.commandsBuffer as any;
  assert.deepEqual(Array.from(new Uint32Array(args.data.buffer)), [30, 0, 0, 0, 0, 12, 0, 0, 0, 0, 30, 0, 0, 0, 0, 12, 0, 0, 0, 0]);
  args.data.fill(255);
  owner.encode(encoder, input);
  assert.equal(new Uint32Array(args.data.buffer)[1], 0);
  assert.deepEqual(dispatches, [1, 1]);
  assert.throws(() => owner.encode(encoder, { size: 1, usage: 1 } as GPUBuffer), /invalid/);
  owner.dispose(); owner.dispose();
  assert.ok(buffers.every(buffer => buffer.destroyed));
});
