import assert from 'node:assert/strict';
import test from 'node:test';
import { createGltfGpuMorphPntInstance } from '../src/terra/gltf/animation/gltf-morph-pnt-instance.ts';
import type { GltfGpuMorphSource } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import type { GltfMorphTangentSource } from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

function sources(targetCount = 1) {
  const positionNormal: GltfGpuMorphSource = {
    positions: new Float32Array([0, 0, 0]),
    normals: new Float32Array([0, 0, 1]),
    targets: Array.from({ length: targetCount }, () => ({})),
  };
  const tangent: GltfMorphTangentSource = {
    tangents: new Float32Array([1, 0, 0, 1]),
    targets: Array.from({ length: targetCount }, () => new Float32Array([0, 0, 0])),
  };
  return { positionNormal, tangent };
}

function mockDevice() {
  const events: string[] = [];
  const buffers: Array<{
    readonly label: string;
    readonly size: number;
    destroyed: boolean;
    getMappedRange(): ArrayBuffer;
    unmap(): void;
    destroy(): void;
  }> = [];
  const writes: Array<{ label: string; values: number[] }> = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 9,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    features: { has: () => false },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer(buffer: { label: string }, _offset: number, data: Uint8Array) {
        events.push('write:' + buffer.label);
        writes.push({ label: buffer.label, values: Array.from(new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4)) });
      },
      submit() { events.push('submit'); },
    },
    pushErrorScope(kind: string) { events.push('push:' + kind); },
    async popErrorScope() { events.push('pop'); return null; },
    createBuffer(descriptor: { label: string; size: number }) {
      const item = {
        label: descriptor.label,
        size: descriptor.size,
        destroyed: false,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { item.destroyed = true; events.push('destroy:' + descriptor.label); },
      };
      buffers.push(item);
      return item;
    },
    createShaderModule(descriptor: { code: string }) {
      return { code: descriptor.code, async getCompilationInfo() { return { messages: [] }; } };
    },
    async createComputePipelineAsync() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      events.push('encoder');
      return {
        copyBufferToBuffer(_src: GPUBuffer, _srcOffset: number, _dst: GPUBuffer, _dstOffset: number, _size: number) {
          events.push('copyStatus');
        },
        beginComputePass(descriptor?: GPUComputePassDescriptor) {
          events.push(descriptor?.label ?? 'compute');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() { events.push('dispatch'); },
            end() { events.push('computeEnd'); },
          };
        },
        beginRenderPass() {
          events.push('beginRender');
          return {
            setPipeline() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setViewport() {},
            setScissorRect() {},
            setStencilReference() {},
            setBlendConstant() {},
            drawIndexedIndirect() { events.push('drawIndirect'); },
            end() { events.push('renderEnd'); },
          };
        },
        finish() { events.push('finish'); return {}; },
      };
    },
  } as unknown as GPUDevice;
  return { device, events, buffers, writes };
}

const renderPass = {
  colorAttachments: [{
    view: {} as GPUTextureView,
    loadOp: 'clear' as const,
    storeOp: 'store' as const,
    clearValue: { r: 0, g: 0, b: 0, a: 1 },
  }],
};

test('preflights aggregate P/N/T budget and matching target layout before GPU allocation', async () => {
  const mock = mockDevice();
  const input = sources();
  await assert.rejects(
    createGltfGpuMorphPntInstance(mock.device, input.positionNormal, input.tangent, {
      drawArgs: { indexCount: 3 },
      maxInstanceGpuBytes: 259,
    }),
    /aggregate P\/N\/T GPU buffers/,
  );
  assert.equal(mock.buffers.length, 0);

  await assert.rejects(
    createGltfGpuMorphPntInstance(mock.device, input.positionNormal, {
      tangents: new Float32Array([1, 0, 0, 1]),
      targets: [],
    }, { drawArgs: { indexCount: 3 } }),
    /target counts must match/,
  );
  assert.equal(mock.buffers.length, 0);
});

test('uses one copied weight vector for both deformers and supports retry after callback failure', async () => {
  const mock = mockDevice();
  const input = sources();
  let instance: Awaited<ReturnType<typeof createGltfGpuMorphPntInstance>>;
  instance = await createGltfGpuMorphPntInstance(mock.device, input.positionNormal, input.tangent, {
    drawArgs: { indexCount: 3 },
  });
  assert.throws(
    () => instance.submitFrame([0.5], renderPass, () => { throw new Error('callback test failure'); }),
    /callback test failure/,
  );
  assert.equal(mock.events.filter((event) => event === 'submit').length, 0);

  instance.submitFrame([0.25], renderPass, () => {
    assert.throws(() => instance.submitFrame([0], renderPass, () => {}), /not reentrant/);
  });
  assert.equal(mock.events.filter((event) => event === 'submit').length, 1);
  const pnWrite = mock.writes.filter((write) => write.label === 'morph target weights').at(-1);
  const tangentWrite = mock.writes.filter((write) => write.label === 'morph tangent weights').at(-1);
  assert.ok(pnWrite && tangentWrite);
  assert.deepEqual(pnWrite.values.slice(0, 1), [0.25]);
  assert.deepEqual(tangentWrite.values.slice(0, 1), [0.25]);
  assert.ok(mock.events.indexOf('write:morph target weights') < mock.events.indexOf('submit'));
  assert.ok(mock.events.indexOf('write:morph tangent weights') < mock.events.indexOf('submit'));

  instance.dispose();
  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  assert.throws(() => instance.submitFrame([0], renderPass, () => {}), /disposed/);
});

test('dispose from setup callback is deferred until the in-flight submit finishes', async () => {
  const mock = mockDevice();
  const input = sources();
  const instance = await createGltfGpuMorphPntInstance(mock.device, input.positionNormal, input.tangent, {
    drawArgs: { indexCount: 3 },
  });
  instance.submitFrame([0], renderPass, () => instance.dispose());
  const submit = mock.events.lastIndexOf('submit');
  const firstDestroy = mock.events.findIndex((event) => event.startsWith('destroy:'));
  assert.ok(submit >= 0 && firstDestroy > submit);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('snapshots tangent array getters once and reuses the opaque copy for GPU upload', async () => {
  const mock = mockDevice();
  const input = sources();
  let tangentReads = 0;
  const tangentValues = new Float32Array([1, 0, 0, 1]);
  const mutableTangent = {
    targets: [new Float32Array([0, 0, 0])],
  } as GltfMorphTangentSource;
  Object.defineProperty(mutableTangent, 'tangents', {
    get() {
      tangentReads += 1;
      return tangentValues;
    },
  });
  const instance = await createGltfGpuMorphPntInstance(mock.device, input.positionNormal, mutableTangent, {
    drawArgs: { indexCount: 3 },
  });
  assert.equal(tangentReads, 1);
  instance.dispose();
});
