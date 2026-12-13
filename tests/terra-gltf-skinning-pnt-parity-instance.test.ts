import assert from 'node:assert/strict';
import test from 'node:test';
import {
  classifyGltfSkinPntParityCpu,
  createGltfSkinPntParityInstance,
  TerraGltfSkinPntParityInstanceError,
  type TerraGltfSkinPntParitySource,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-parity-instance.ts';

function scaleMatrix(x: number, y: number, z: number): Float32Array {
  return new Float32Array([
    x, 0, 0, 0,
    0, y, 0, 0,
    0, 0, z, 0,
    0, 0, 0, 1,
  ]);
}

function source(indices: readonly number[], weights: readonly number[], jointCount = 2): TerraGltfSkinPntParitySource {
  return {
    jointCount,
    jointIndices0: new Uint32Array(indices),
    weights0: new Float32Array(weights),
  };
}

test('CPU parity producer classifies the final weighted matrix, including mirrored blends', () => {
  const perVertexWeights = source(
    [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    [0.75, 0.25, 0, 0, 0.25, 0.75, 0, 0, 0.5, 0.5, 0, 0],
  );
  const mixed = classifyGltfSkinPntParityCpu(perVertexWeights,
    new Float32Array([...scaleMatrix(1, 1, 1), ...scaleMatrix(-1, 1, 1)]));
  assert.deepEqual(Array.from(mixed), [1, 0, -1, 0, 0, 1]);

  const uniformNegative = classifyGltfSkinPntParityCpu(source(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
  ), new Float32Array([...scaleMatrix(-1, 1, 1), ...scaleMatrix(1, 1, 1)]));
  assert.deepEqual(Array.from(uniformNegative), [-1, 0, -1, 0, -1, 0]);
});

function mockDevice() {
  const events: string[] = [];
  const buffers: Array<{ label: string; size: number; usage: number; destroyed: boolean; destroy(): void }> = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
    },
    features: { has: () => false },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer(buffer: { label?: string }, _offset: number, _data: ArrayBuffer | ArrayBufferView) {
        events.push('write:' + buffer.label);
      },
      submit() { events.push('submit'); },
    },
    pushErrorScope(kind: string) { events.push('push:' + kind); },
    async popErrorScope() { events.push('pop'); return null; },
    createBuffer(descriptor: { label: string; size: number; usage: number }) {
      const buffer = {
        label: descriptor.label,
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: false,
        destroy() { buffer.destroyed = true; events.push('destroy:' + descriptor.label); },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup() { return {}; },
    createComputePipeline() { return {}; },
    createCommandEncoder() {
      events.push('encoder');
      return {
        clearBuffer() { events.push('clear aggregate'); },
        beginComputePass(descriptor: { label: string }) {
          events.push('pass:' + descriptor.label);
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(count: number) { events.push('dispatch:' + descriptor.label + ':' + count); },
            end() { events.push('end:' + descriptor.label); },
          };
        },
      };
    },
  } as unknown as GPUDevice;
  return { device, events, buffers };
}

function identityPose(): Float32Array {
  return new Float32Array([
    ...scaleMatrix(1, 1, 1),
    ...scaleMatrix(1, 1, 1),
  ]);
}

test('producer dispatch precedes gate in the same encoder and each frame reuploads current matrices', async () => {
  const mock = mockDevice();
  const meshSource = source(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
  );
  const instance = await createGltfSkinPntParityInstance(mock.device, meshSource, { drawArgs: { indexCount: 3 } });
  const encoder = mock.device.createCommandEncoder();
  const first = instance.beginFrame(identityPose(), encoder);
  const producer = mock.events.lastIndexOf('pass:PNT current-frame parity producer');
  const aggregateReset = mock.events.lastIndexOf('clear aggregate');
  const gateScan = mock.events.lastIndexOf('pass:primitive parity vertex scan');
  const finalize = mock.events.lastIndexOf('pass:primitive parity indirect finalize');
  assert.ok(producer >= 0 && aggregateReset > producer && gateScan > aggregateReset && finalize > gateScan);
  assert.equal(mock.events.filter((event) => event === 'write:PNT parity current joint matrices').length, 1);
  assert.throws(() => instance.beginFrame(identityPose(), encoder), /already pending/);
  mock.device.queue.submit([{} as GPUCommandBuffer]);
  first.markSubmitted();

  const mirroredPose = new Float32Array([
    ...scaleMatrix(-1, 1, 1),
    ...scaleMatrix(1, 1, 1),
  ]);
  const secondEncoder = mock.device.createCommandEncoder();
  const second = instance.beginFrame(mirroredPose, secondEncoder);
  assert.equal(mock.events.filter((event) => event === 'write:PNT parity current joint matrices').length, 2);
  assert.ok(mock.events.lastIndexOf('pass:PNT current-frame parity producer') >
    mock.events.lastIndexOf('submit'), 'the next parity computation is recorded after prior submission');
  second.abort();
  instance.dispose();
  assert.equal(instance.retainedCpuSnapshotBytes, 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('invalid pose is rejected before writes and snapshot getters cannot reenter the frame slot', async () => {
  const mock = mockDevice();
  const instance = await createGltfSkinPntParityInstance(mock.device, source(
    [0, 0, 0, 0],
    [1, 0, 0, 0],
    1,
  ), { drawArgs: { indexCount: 3 } });
  const encoder = mock.device.createCommandEncoder();
  const invalid = scaleMatrix(1, 1, 1);
  invalid[3] = 1;
  assert.throws(() => instance.beginFrame(invalid, encoder), /affine/);
  assert.equal(mock.events.filter((event) => event === 'write:PNT parity current joint matrices').length, 0);

  const hostile = {
    length: 16,
    get 0(): number {
      instance.beginFrame(identityPose(), encoder);
      return 1;
    },
  } as unknown as ArrayLike<number>;
  assert.throws(() => instance.beginFrame(hostile, encoder), /already pending/);
  const validPose = scaleMatrix(1, 1, 1);
  const frame = instance.beginFrame(validPose, encoder);
  frame.abort();
  instance.dispose();
});

test('aggregate budget preflight rejects before GPU allocation', async () => {
  const mock = mockDevice();
  const oneVertex = source([0, 0, 0, 0], [1, 0, 0, 0], 1);
  await assert.rejects(
    createGltfSkinPntParityInstance(mock.device, oneVertex, {
      drawArgs: { indexCount: 3 },
      maxGpuBufferBytes: 75,
    }),
    TerraGltfSkinPntParityInstanceError,
  );
  assert.equal(mock.buffers.length, 0);
});
