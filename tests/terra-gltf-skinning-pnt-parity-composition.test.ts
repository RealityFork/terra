import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuSkinningPntParityComposition,
  estimateGltfSkinPntParityComposition,
  GltfSkinPntParityCompositionError,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-parity-composition.ts';
import type { GltfGpuSkinningPntSource } from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';

function source(): GltfGpuSkinningPntSource {
  return {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    jointCount: 1,
  };
}

function identity(): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

function mockDevice() {
  const events: string[] = [];
  const buffers: Array<{ label: string; size: number; usage: number; destroyed: boolean; destroy(): void }> = [];
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    features: { has: () => false },
    lost,
    queue: {
      writeBuffer(buffer: { label?: string }, offset: number) { events.push('write:' + buffer.label + ':' + offset); },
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
        get mapState() { return 'mapped'; },
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { buffer.destroyed = true; events.push('destroy:' + descriptor.label); },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule(descriptor: { label?: string; code: string }) {
      events.push('shader:' + descriptor.label);
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup(descriptor: { entries?: Array<{ binding: number; resource: { buffer: { label?: string } } }> }) {
      events.push('bind:' + descriptor.entries?.map((entry) => entry.resource.buffer.label ?? entry.binding).join(','));
      return {};
    },
    createComputePipeline(descriptor: { label?: string }) {
      const label = descriptor.label ?? 'pipeline';
      return { getBindGroupLayout() { return {}; }, label };
    },
    createCommandEncoder() {
      events.push('encoder');
      return {
        clearBuffer(buffer: { label?: string }) { events.push('clear:' + buffer.label); },
        copyBufferToBuffer(source: { label?: string }, _sourceOffset: number, destination: { label?: string }) {
          events.push('copy:' + source.label + '->' + destination.label);
        },
        beginComputePass(descriptor: { label?: string } = {}) {
          const label = descriptor.label ?? 'compute';
          events.push('pass:' + label);
          return {
            setPipeline(pipeline: { label?: string }) { events.push('set:' + pipeline.label); },
            setBindGroup() {},
            dispatchWorkgroups() { events.push('dispatch:' + label); },
            end() { events.push('end:' + label); },
          };
        },
      };
    },
  } as unknown as GPUDevice;
  return {
    device,
    events,
    buffers,
    lose() { resolveLost({ reason: 'destroyed', message: 'test device loss' } as GPUDeviceLostInfo); },
  };
}

test('composition budget includes production PNT plus producer and counts the shared prerequisite once', () => {
  const estimate = estimateGltfSkinPntParityComposition(3, 1);
  assert.equal(estimate.pntGpuBytes, 160 * 3 + 128 + 84);
  assert.equal(estimate.parityGpuBytes, 40 * 3 + 64 + 60);
  assert.equal(estimate.gpuBytes, estimate.pntGpuBytes + estimate.parityGpuBytes);
  assert.equal(estimate.retainedCpuBytes, 160 * 3);
  assert.equal(estimate.setupPeakCpuBytes, 232 * 3);
  assert.throws(() => estimateGltfSkinPntParityComposition(262_145, 1), GltfSkinPntParityCompositionError);
});

test('same private JOINTS/WEIGHTS snapshot feeds PNT and parity, ordered before the shared gated draw', async () => {
  const mock = mockDevice();
  const original = source();
  const reads = new Map<string, number>();
  const wrapped = Object.defineProperties({}, {
    positions: { get() { reads.set('positions', (reads.get('positions') ?? 0) + 1); return original.positions; } },
    normals: { get() { reads.set('normals', (reads.get('normals') ?? 0) + 1); return original.normals; } },
    tangents: { get() { reads.set('tangents', (reads.get('tangents') ?? 0) + 1); return original.tangents; } },
    jointIndices0: { get() { reads.set('joints', (reads.get('joints') ?? 0) + 1); return original.jointIndices0; } },
    weights0: { get() { reads.set('weights', (reads.get('weights') ?? 0) + 1); return original.weights0; } },
    jointCount: { get() { reads.set('jointCount', (reads.get('jointCount') ?? 0) + 1); return original.jointCount; } },
  }) as GltfGpuSkinningPntSource;

  const composition = await createGltfGpuSkinningPntParityComposition(mock.device, wrapped, {
    drawArgs: { indexCount: 3 },
    allowUniformNegativeParity: true,
  });
  assert.deepEqual([...reads.entries()].sort(), [
    ['jointCount', 1], ['joints', 1], ['normals', 1], ['positions', 1], ['tangents', 1], ['weights', 1],
  ]);
  assert.ok(composition.gpuBufferBytes > 0);
  assert.equal(composition.retainedCpuSnapshotBytes, 480);

  const encoder = mock.device.createCommandEncoder();
  const frame = composition.beginFrame(identity(), encoder);
  const pntGate = mock.events.lastIndexOf('pass:fail-closed PNT skin draw gate');
  const producer = mock.events.lastIndexOf('pass:PNT current-frame parity producer');
  const scan = mock.events.lastIndexOf('pass:primitive parity vertex scan');
  const finalize = mock.events.lastIndexOf('pass:primitive parity indirect finalize');
  assert.ok(pntGate >= 0 && producer > pntGate && scan > producer && finalize > scan,
    'PNT outputs/status must be current before parity reduction reads PNT indirect instanceCount');

  const drawCalls: Array<{ face: string; bufferSet: boolean }> = [];
  const pass = {
    drawIndexedIndirect(_buffer: GPUBuffer, offset: number) {
      drawCalls.push({ face: offset === 0 ? 'ccw' : 'cw', bufferSet: true });
    },
  } as unknown as GPURenderPassEncoder;
  frame.draw(pass, (_renderPass, buffers, frontFace) => {
    assert.equal(buffers, composition.drawBuffers);
    assert.ok(buffers.positions && buffers.normals && buffers.tangents);
    assert.ok(frontFace === 'ccw' || frontFace === 'cw');
  });
  assert.deepEqual(drawCalls.map((call) => call.face), ['ccw', 'cw']);
  mock.device.queue.submit([{} as GPUCommandBuffer]);
  frame.markSubmitted();

  const reflected = identity();
  reflected[0] = -1;
  const writesBeforeReflected = mock.events.filter((event) => event.startsWith('write:')).length;
  const reflectedEncoder = mock.device.createCommandEncoder();
  const reflectedFrame = composition.beginFrame(reflected, reflectedEncoder);
  assert.ok(mock.events.filter((event) => event.startsWith('write:')).length > writesBeforeReflected,
    'uniform negative parity is accepted and updates the current frame');
  const reflectedDraws: string[] = [];
  reflectedFrame.draw(pass, (_renderPass, _buffers, frontFace) => { reflectedDraws.push(frontFace); });
  assert.deepEqual(reflectedDraws, ['ccw', 'cw']);
  reflectedFrame.abort();

  const recoveryEncoder = mock.device.createCommandEncoder();
  const recovered = composition.beginFrame(identity(), recoveryEncoder);
  assert.ok(mock.events.lastIndexOf('pass:primitive parity indirect finalize') > finalize,
    'recovery rewrites both current-frame draw commands before any render pass');
  recovered.abort();
  composition.dispose();
  assert.equal(composition.retainedCpuSnapshotBytes, 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('one frame pose snapshot is shared by both consumers even for accessor-backed input', async () => {
  const mock = mockDevice();
  const composition = await createGltfGpuSkinningPntParityComposition(mock.device, source(), {
    drawArgs: { indexCount: 3 },
  });
  const values = identity();
  const reads = new Array<number>(16).fill(0);
  const pose = new Proxy({ length: 16 }, {
    get(target, property) {
      if (property === 'length') return target.length;
      if (typeof property === 'string' && /^\d+$/.test(property)) {
        const index = Number(property);
        reads[index] += 1;
        return reads[index] === 1 ? values[index] : Number.NaN;
      }
      return Reflect.get(target, property);
    },
  }) as unknown as ArrayLike<number>;
  const frame = composition.beginFrame(pose, mock.device.createCommandEncoder());
  assert.ok(reads.every((count) => count === 1));
  assert.equal(mock.events.filter((event) => event === 'write:PNT tangent joint matrices:0').length, 1);
  assert.equal(mock.events.filter((event) => event === 'write:PNT parity current joint matrices:0').length, 1);
  frame.abort();
  composition.dispose();
});

test('dispose from an input getter stops setup before producer or gate recording', async () => {
  const mock = mockDevice();
  const composition = await createGltfGpuSkinningPntParityComposition(mock.device, source(), {
    drawArgs: { indexCount: 3 },
  });
  const values = identity();
  let disposedInGetter = false;
  const pose = new Proxy({ length: 16 }, {
    get(target, property) {
      if (property === 'length') return target.length;
      if (typeof property === 'string' && /^\d+$/.test(property)) {
        if (!disposedInGetter) {
          disposedInGetter = true;
          composition.dispose();
        }
        return values[Number(property)];
      }
      return Reflect.get(target, property);
    },
  }) as unknown as ArrayLike<number>;
  const beforePasses = mock.events.filter((event) => event.startsWith('pass:')).length;
  assert.throws(() => composition.beginFrame(pose, mock.device.createCommandEncoder()), /disposed/);
  assert.equal(mock.events.filter((event) => event.startsWith('pass:')).length, beforePasses,
    'a reentrant dispose cannot allow later compute work to be recorded');
  assert.equal(composition.retainedCpuSnapshotBytes, 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('draw callback cannot reenter draw or abort while indirect commands are being recorded', async () => {
  const mock = mockDevice();
  const composition = await createGltfGpuSkinningPntParityComposition(mock.device, source(), {
    drawArgs: { indexCount: 3 },
  });
  let frame!: ReturnType<typeof composition.beginFrame>;
  frame = composition.beginFrame(identity(), mock.device.createCommandEncoder());
  const pass = { drawIndexedIndirect() {} } as unknown as GPURenderPassEncoder;
  frame.draw(pass, () => {
    assert.throws(() => frame.abort(), /cannot abort.*draw callback/);
    assert.throws(() => frame.draw(pass, () => {}), /not reentrant/);
  });
  frame.abort();
  composition.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('external draw exceptions require discard+abort; duplicate commit and loss close the frame safely', async () => {
  const mock = mockDevice();
  const composition = await createGltfGpuSkinningPntParityComposition(mock.device, source(), {
    drawArgs: { indexCount: 3 },
  });
  const makePass = () => ({
    drawIndexedIndirect() { mock.events.push('external draw'); },
  } as unknown as GPURenderPassEncoder);
  const configure = (_pass: GPURenderPassEncoder) => {};

  const failedEncoder = mock.device.createCommandEncoder();
  const failed = composition.beginFrame(identity(), failedEncoder);
  assert.throws(() => failed.draw(makePass(), () => { throw new Error('pipeline setup failed'); }), /pipeline setup failed/);
  assert.throws(() => failed.markSubmitted(), /external parity-gated draw/);
  // The encoder is intentionally discarded before abort; no stale frame can be committed.
  failed.abort();

  const partialEncoder = mock.device.createCommandEncoder();
  const partial = composition.beginFrame(identity(), partialEncoder);
  let recordedIndirectDraws = 0;
  const partialPass = {
    drawIndexedIndirect() { recordedIndirectDraws += 1; },
  } as unknown as GPURenderPassEncoder;
  assert.throws(() => partial.draw(partialPass, (_pass, _buffers, face) => {
    if (face === 'cw') throw new Error('second pipeline setup failed');
  }), /second pipeline setup failed/);
  assert.equal(recordedIndirectDraws, 1, 'the failing second callback can follow one recorded indirect command');
  assert.throws(() => partial.markSubmitted(), /external parity-gated draw/);
  partial.abort();

  const recoveredEncoder = mock.device.createCommandEncoder();
  const recovered = composition.beginFrame(identity(), recoveredEncoder);
  recovered.draw(makePass(), configure);
  mock.device.queue.submit([{} as GPUCommandBuffer]);
  recovered.markSubmitted();
  assert.throws(() => recovered.markSubmitted(), /not pending/);
  assert.throws(() => recovered.abort(), /not pending/);

  const lostEncoder = mock.device.createCommandEncoder();
  const lostFrame = composition.beginFrame(identity(), lostEncoder);
  mock.lose();
  await Promise.resolve();
  assert.throws(() => lostFrame.draw(makePass(), configure), /not live/);
  // Queue work was not submitted after loss; abort releases the pending child slots.
  lostFrame.abort();
  assert.throws(() => composition.beginFrame(identity(), mock.device.createCommandEncoder()), /device is lost/);
  composition.dispose();
  assert.equal(composition.retainedCpuSnapshotBytes, 0);
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('combined GPU and setup peak CPU caps reject before device allocation', async () => {
  const mock = mockDevice();
  const asset = source();
  await assert.rejects(
    createGltfGpuSkinningPntParityComposition(mock.device, asset, {
      drawArgs: { indexCount: 3 },
      maxTotalGpuBufferBytes: 200,
    }),
    /combined PNT\/parity buffers exceed/,
  );
  assert.equal(mock.buffers.length, 0);
  await assert.rejects(
    createGltfGpuSkinningPntParityComposition(mock.device, asset, {
      drawArgs: { indexCount: 3 },
      maxCpuSnapshotBytes: 695,
    }),
    /source snapshot peak exceeds/,
  );
  assert.equal(mock.buffers.length, 0);
});
