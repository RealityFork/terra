import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuMorphInstance,
  estimateGltfGpuMorphInstanceBufferBytes,
  type GltfGpuMorphInstance,
} from '../src/terra/gltf/animation/gltf-morph-instance.ts';
import { GltfGpuMorphError } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import type { PreparedGltfGpuMorphPrimitive } from '../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';

function prepared(): PreparedGltfGpuMorphPrimitive {
  return {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 2,
    vertexCount: 1,
    targetCount: 1,
    source: {
      positions: new Float32Array([0, 0, 0]),
      normals: new Float32Array([0, 0, 1]),
      targets: [{ positionDeltas: new Float32Array([1, 0, 0]) }],
    },
    initialWeights: new Float32Array([0.25]),
  };
}

function mockDevice(options: { readonly deferredCompilation?: boolean } = {}) {
  const events: string[] = [];
  const buffers: Array<{ readonly descriptor: GPUBufferDescriptor; destroyed: boolean; mappedBytes?: Uint8Array }> = [];
  let resolveCompilation: (() => void) | undefined;
  const compilationGate = options.deferredCompilation
    ? new Promise<void>((resolve) => { resolveCompilation = resolve; })
    : Promise.resolve();
  let resolveLost!: (value: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
    },
    lost,
    queue: {
      writeBuffer() { events.push('writeBuffer'); },
      submit() { events.push('submit'); },
    },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const item = { descriptor, destroyed: false };
      buffers.push(item);
      return {
        getMappedRange() {
          const mapped = new ArrayBuffer(descriptor.size);
          item.mappedBytes = new Uint8Array(mapped);
          return mapped;
        },
        unmap() {},
        destroy() { item.destroyed = true; events.push('destroy'); },
      };
    },
    createShaderModule() {
      return {
        async getCompilationInfo() {
          await compilationGate;
          return { messages: [] };
        },
      };
    },
    async createComputePipelineAsync() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      events.push('createEncoder');
      return {
        beginComputePass(descriptor?: GPUComputePassDescriptor) {
          events.push(descriptor?.label ?? 'computePass');
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() { events.push('finish'); return {}; },
      };
    },
  } as unknown as GPUDevice;
  return {
    device,
    events,
    buffers,
    resolveCompilation: () => resolveCompilation?.(),
    lose: () => resolveLost({ reason: 'unknown', message: 'mock loss' }),
  };
}

test('estimates bounded aggregate GPU buffers including zero-target minimum allocations', () => {
  assert.equal(estimateGltfGpuMorphInstanceBufferBytes(1, 1), 132);
  assert.equal(estimateGltfGpuMorphInstanceBufferBytes(2, 0), 196);
  assert.throws(() => estimateGltfGpuMorphInstanceBufferBytes(0, 1), GltfGpuMorphError);
  assert.throws(() => estimateGltfGpuMorphInstanceBufferBytes(1, -1), GltfGpuMorphError);
});

test('rejects per-instance budget and count limits before GPU allocation', async () => {
  const mock = mockDevice();
  await assert.rejects(
    createGltfGpuMorphInstance(mock.device, prepared(), { maxInstanceGpuBytes: 131 }),
    /maxInstanceGpuBytes/,
  );
  assert.equal(mock.buffers.length, 0);

  await assert.rejects(
    createGltfGpuMorphInstance(mock.device, prepared(), { maxVertices: 0 }),
    /maxVertices/,
  );
  assert.equal(mock.buffers.length, 0);

  await assert.rejects(
    createGltfGpuMorphInstance(mock.device, prepared(), { maxTargets: 0 }),
    /maxTargets/,
  );
  assert.equal(mock.buffers.length, 0);
});

test('instance uses one opaque source snapshot for limits and deformer creation', async (t) => {
  if (typeof SharedArrayBuffer === 'undefined') {
    t.skip('SharedArrayBuffer is unavailable in this runtime');
    return;
  }
  const mock = mockDevice();
  const primitive = prepared();
  const safePositions = primitive.source.positions;
  const sharedPositions = new Float32Array(new SharedArrayBuffer(12));
  sharedPositions.set([9, 9, 9]);
  let reads = 0;
  Object.defineProperty(primitive.source, 'positions', {
    configurable: true,
    get() {
      reads += 1;
      return reads === 1 ? safePositions : sharedPositions;
    },
  });

  const instance = await createGltfGpuMorphInstance(mock.device, primitive);

  assert.equal(reads, 1, 'caller source getter is read only while creating the private snapshot');
  assert.equal(new Float32Array(mock.buffers[0]!.mappedBytes!.buffer)[0], 0);
  instance.dispose();
});

test('instance rejects SharedArrayBuffer source before any GPU allocation', async (t) => {
  if (typeof SharedArrayBuffer === 'undefined') {
    t.skip('SharedArrayBuffer is unavailable in this runtime');
    return;
  }
  const mock = mockDevice();
  const primitive = prepared();
  const sharedPositions = new Float32Array(new SharedArrayBuffer(12));
  Object.defineProperty(primitive.source, 'positions', { configurable: true, value: sharedPositions });

  await assert.rejects(createGltfGpuMorphInstance(mock.device, primitive), /SharedArrayBuffer/);
  assert.equal(mock.buffers.length, 0);
});

test('snapshots source arrays and primitive identity before async setup yields', async () => {
  const mock = mockDevice({ deferredCompilation: true });
  const source = prepared();
  const creating = createGltfGpuMorphInstance(mock.device, source);
  source.source.positions[0] = 7;
  source.source.targets[0]!.positionDeltas![0] = 9;
  source.initialWeights[0] = 1;
  Object.assign(source, { meshIndex: 8 });
  mock.resolveCompilation();
  const instance = await creating;
  assert.equal(instance.meshIndex, 0);
  assert.equal(new Float32Array(mock.buffers[0]!.mappedBytes!.buffer)[0], 0);
  assert.equal(new Float32Array(mock.buffers[2]!.mappedBytes!.buffer)[0], 1);
  instance.dispose();
});

test('owns one instance, serializes weight write, compute and optional draw submission', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphInstance(mock.device, prepared());
  assert.equal(instance.vertexCount, 1);
  assert.equal(instance.targetCount, 1);
  assert.equal(mock.events.filter((event) => event === 'submit').length, 1, 'initial pose is submitted on creation');

  let drawBuffers: GltfGpuMorphInstance['drawBuffers'] | undefined;
  instance.submitFrame([0.75], (encoder, buffers) => {
    drawBuffers = buffers;
    mock.events.push('draw');
  });
  assert.equal(drawBuffers?.positions, instance.drawBuffers.positions);
  assert.equal(drawBuffers?.normals, instance.drawBuffers.normals);

  const writes = mock.events.flatMap((event, index) => event === 'writeBuffer' ? [index] : []);
  const submits = mock.events.flatMap((event, index) => event === 'submit' ? [index] : []);
  assert.equal(writes.length, 2);
  assert.equal(submits.length, 2);
  assert.ok(writes[0]! < submits[0]!);
  assert.ok(writes[1]! < submits[1]!);
  assert.ok(mock.events.indexOf('draw') > mock.events.lastIndexOf('morph POSITION and NORMAL targets'));
  assert.ok(mock.events.indexOf('draw') < submits[1]!);

  instance.reset();
  assert.equal(mock.events.filter((event) => event === 'submit').length, 3);
  instance.dispose();
  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  assert.throws(() => instance.submitFrame([0]), /disposed/);
});

test('rejects reentrant frame submission without corrupting the outer pose ordering', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphInstance(mock.device, prepared());
  const writesBefore = mock.events.filter((event) => event === 'writeBuffer').length;
  const submitsBefore = mock.events.filter((event) => event === 'submit').length;
  let nestedError: unknown;
  instance.submitFrame([0.1], () => {
    try {
      instance.submitFrame([0.9]);
    } catch (error) {
      nestedError = error;
    }
  });
  assert.ok(nestedError instanceof GltfGpuMorphError);
  assert.match((nestedError as Error).message, /not reentrant/);
  assert.equal(mock.events.filter((event) => event === 'writeBuffer').length, writesBefore + 1);
  assert.equal(mock.events.filter((event) => event === 'submit').length, submitsBefore + 1);
  instance.dispose();
});

test('blocks reentrant submission through user-defined ArrayLike getters', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphInstance(mock.device, prepared());
  let nestedError: unknown;
  const weights = {
    length: 1,
    get 0() {
      try {
        instance.submitFrame([0.9]);
      } catch (error) {
        nestedError = error;
      }
      return 0.2;
    },
  };
  instance.submitFrame(weights);
  assert.ok(nestedError instanceof GltfGpuMorphError);
  assert.match((nestedError as Error).message, /not reentrant/);
  instance.dispose();
});

test('defers dispose requested inside draw callback until its command buffer is submitted', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphInstance(mock.device, prepared());
  const submitsBefore = mock.events.filter((event) => event === 'submit').length;
  instance.submitFrame([0.5], () => {
    mock.events.push('dispose-call');
    instance.dispose();
    assert.throws(() => instance.submitFrame([0.8]), /disposed/);
  });
  const events = mock.events;
  const submitIndex = events.lastIndexOf('submit');
  const disposeCallIndex = events.lastIndexOf('dispose-call');
  const firstDestroyIndex = events.indexOf('destroy');
  assert.equal(events.filter((event) => event === 'submit').length, submitsBefore + 1);
  assert.ok(disposeCallIndex < submitIndex);
  assert.ok(submitIndex < firstDestroyIndex);
  const destroyCount = events.filter((event) => event === 'destroy').length;
  instance.dispose();
  assert.equal(events.filter((event) => event === 'destroy').length, destroyCount);
});

test('recovers after a draw callback throws before the weight write', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphInstance(mock.device, prepared());
  const submitCount = mock.events.filter((event) => event === 'submit').length;
  const writeCount = mock.events.filter((event) => event === 'writeBuffer').length;
  assert.throws(() => instance.submitFrame([0.4], () => { throw new Error('draw recording failed'); }), /draw recording failed/);
  assert.equal(mock.events.filter((event) => event === 'submit').length, submitCount);
  assert.equal(mock.events.filter((event) => event === 'writeBuffer').length, writeCount);
  instance.submitFrame([0.6]);
  assert.equal(mock.events.filter((event) => event === 'submit').length, submitCount + 1);
  instance.dispose();
});

test('samples only channels targeting the same mesh and selected node', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphInstance(mock.device, prepared());
  const matching = {
    meshIndex: 0,
    nodeIndex: 2,
    targetCount: 1,
    sample(timeSeconds: number) {
      assert.equal(timeSeconds, 0.5);
      return new Float32Array([0.5]);
    },
  };
  assert.deepEqual([...instance.submitAnimationFrame(matching, 0.5)], [0.5]);
  const writeCount = mock.events.filter((event) => event === 'writeBuffer').length;
  assert.throws(() => instance.submitAnimationFrame({ ...matching, nodeIndex: 3 }, 0.5), /does not match/);
  assert.equal(mock.events.filter((event) => event === 'writeBuffer').length, writeCount);
  instance.dispose();
});

test('requires explicit node identity for animation on an unbound mesh instance', async () => {
  const mock = mockDevice();
  const primitive = prepared();
  Object.assign(primitive, { nodeIndex: undefined });
  const instance = await createGltfGpuMorphInstance(mock.device, primitive);
  const channel = { meshIndex: 0, nodeIndex: 2, targetCount: 1, sample: () => new Float32Array([0.5]) };
  assert.throws(() => instance.submitAnimationFrame(channel, 0.5), /does not match/);
  instance.dispose();
});

test('rejects submissions after device loss and disposes idempotently', async () => {
  const mock = mockDevice();
  const instance = await createGltfGpuMorphInstance(mock.device, prepared());
  mock.lose();
  await Promise.resolve();
  assert.throws(() => instance.submitFrame([1]), /device is lost/);
  instance.dispose();
  instance.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('rolls back deformer buffers when the device is lost during async pipeline compilation', async () => {
  const mock = mockDevice({ deferredCompilation: true });
  const creating = createGltfGpuMorphInstance(mock.device, prepared());
  await Promise.resolve();
  mock.lose();
  mock.resolveCompilation();
  await assert.rejects(creating, /lost while creating morph instance/);
  assert.ok(mock.buffers.length > 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});
