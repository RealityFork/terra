import assert from 'node:assert/strict';
import test from 'node:test';
import {
  classifyTerraPntPrimitiveParity,
  createTerraPntPrimitiveParityGate,
  TerraPntPrimitiveParityError,
  type TerraPntVertexParity,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-primitive-parity.ts';

test('CPU primitive policy accepts uniform parity and chooses the matching front face', () => {
  assert.deepEqual(
    classifyTerraPntPrimitiveParity([{ parity: 1, status: 0 }, { parity: 1, status: 0 }]),
    { valid: true, parity: 1, frontFace: 'ccw', reason: 'uniform-positive' },
  );
  assert.deepEqual(
    classifyTerraPntPrimitiveParity([{ parity: -1, status: 0 }, { parity: -1, status: 0 }]),
    { valid: true, parity: -1, frontFace: 'cw', reason: 'uniform-negative' },
  );
});

test('CPU primitive policy closes the whole draw for mixed parity, invalid vertices, and empty input', () => {
  assert.equal(classifyTerraPntPrimitiveParity([
    { parity: 1, status: 0 }, { parity: -1, status: 0 },
  ]).reason, 'mixed-parity');
  assert.equal(classifyTerraPntPrimitiveParity([
    { parity: -1, status: 0 }, { parity: 1, status: 2 },
  ]).reason, 'invalid-vertex');
  assert.equal(classifyTerraPntPrimitiveParity([{ parity: 0, status: 0 }]).valid, false);
  assert.equal(classifyTerraPntPrimitiveParity([]).reason, 'empty');
});

function makeMockDevice() {
  const events: string[] = [];
  const buffers: Array<{ size: number; usage: number; destroyed: boolean; destroy(): void }> = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
    },
    features: { has: (name: string) => name === 'indirect-first-instance' },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer(_buffer: unknown) { events.push('write'); },
      submit() { events.push('submit'); },
    },
    pushErrorScope(kind: string) { events.push('push:' + kind); },
    async popErrorScope() { events.push('pop'); return null; },
    createBuffer(descriptor: { size: number; usage: number }) {
      const buffer = {
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: false,
        destroy() { buffer.destroyed = true; events.push('destroy'); },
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
        clearBuffer() { events.push('clear'); },
        beginComputePass(descriptor: { label: string }) {
          events.push('pass:' + descriptor.label);
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(count: number) { events.push('dispatch:' + count); },
            end() { events.push('endPass'); },
          };
        },
      };
    },
  } as unknown as GPUDevice;
  return { device, events, buffers };
}

const sourceState = { size: 24, usage: 0x80 } as GPUBuffer;

test('GPU gate records reset, reduction, and finalization before a frame is committed', async () => {
  const mock = makeMockDevice();
  const gate = await createTerraPntPrimitiveParityGate(mock.device, { vertexStateBuffer: sourceState }, {
    vertexCount: 3,
    drawArgs: { indexCount: 3, firstIndex: 2, baseVertex: -1 },
  });
  const encoder = mock.device.createCommandEncoder();
  const frame = gate.beginFrame(encoder);
  assert.deepEqual(
    mock.events.filter((event) => ['clear', 'pass:primitive parity vertex scan', 'dispatch:1', 'pass:primitive parity indirect finalize', 'endPass'].includes(event)),
    ['clear', 'pass:primitive parity vertex scan', 'dispatch:1', 'endPass', 'pass:primitive parity indirect finalize', 'dispatch:1', 'endPass'],
  );
  assert.throws(() => gate.beginFrame(encoder), /already pending/);
  mock.device.queue.submit([{} as GPUCommandBuffer]);
  frame.markSubmitted();
  const draws: Array<{ frontFace: string; offset: number }> = [];
  const pass = {
    drawIndexedIndirect(_buffer: GPUBuffer, offset: number) { draws.push({ frontFace: currentFrontFace, offset }); },
  } as unknown as GPURenderPassEncoder;
  let currentFrontFace = '';
  const secondFrame = gate.beginFrame(encoder);
  secondFrame.draw(pass, (_pass, frontFace) => {
    currentFrontFace = frontFace;
  });
  assert.deepEqual(draws, [{ frontFace: 'ccw', offset: 0 }, { frontFace: 'cw', offset: 20 }]);
  mock.device.queue.submit([]);
  secondFrame.markSubmitted();
  gate.dispose();
  assert.equal(mock.buffers.length, 4, 'gate owns aggregate, indirect args, draw params, and a default valid prerequisite');
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
});

test('GPU gate validates bounded source, dispatch, memory, and indirect-first-instance requirements before allocation', async () => {
  const mock = makeMockDevice();
  await assert.rejects(
    createTerraPntPrimitiveParityGate(mock.device, { vertexStateBuffer: { size: 16, usage: 0x80 } as GPUBuffer }, {
      vertexCount: 3,
      drawArgs: { indexCount: 3 },
    }),
    /8 bytes per vertex/,
  );
  const noFeature = makeMockDevice();
  (noFeature.device.features as unknown as { has: () => boolean }).has = () => false;
  await assert.rejects(
    createTerraPntPrimitiveParityGate(noFeature.device, { vertexStateBuffer: sourceState }, {
      vertexCount: 3,
      drawArgs: { indexCount: 3, firstInstance: 1 },
    }),
    /requires indirect-first-instance/,
  );
  assert.equal(noFeature.buffers.length, 0);
});

test('dispose waits until pending work is submitted or discarded', async () => {
  const mock = makeMockDevice();
  const gate = await createTerraPntPrimitiveParityGate(mock.device, { vertexStateBuffer: sourceState }, {
    vertexCount: 3,
    drawArgs: { indexCount: 3 },
  });
  const frame = gate.beginFrame(mock.device.createCommandEncoder());
  gate.dispose();
  assert.ok(mock.buffers.some((buffer) => !buffer.destroyed));
  frame.abort();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  assert.throws(() => gate.beginFrame(mock.device.createCommandEncoder()), /disposed/);
});

const _typecheck = (values: readonly TerraPntVertexParity[]): void => {
  classifyTerraPntPrimitiveParity(values);
};
void _typecheck;
