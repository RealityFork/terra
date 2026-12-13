import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraGltfParticleEmitterScene,
  TERRA_PARTICLE_EMITTER_GLTF_EXTENSION,
} from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

function buildGlb(): Uint8Array {
  const config = {
    seed: 7, shape: 'point', origin: [0, 0, 0], radius: 0, direction: [0, 1, 0],
    speed: { min: 1, max: 1 }, lifetime: { min: 1, max: 1 },
  };
  const descriptor = { capacity: 1, batchCapacity: 1, config };
  const document = {
    asset: { version: '2.0' },
    extensionsUsed: [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION],
    nodes: [0, 1].map(() => ({
      extensions: { [TERRA_PARTICLE_EMITTER_GLTF_EXTENSION]: descriptor },
    })),
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const total = 20 + jsonLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, total);
  bytes.set(json, 20);
  return bytes;
}

function makeDevice(failSubmitAt: number) {
  const buffers: Array<{ destroyCount: number; label: string }> = [];
  const submits: Array<{ label: string; accepted: boolean }> = [];
  const parameterWrites: Array<{ label: string; bytes: Uint8Array }> = [];
  const scopes: string[] = [];
  const lost = new Promise<GPUDeviceLostInfo>(() => {});
  const device: Record<string, unknown> = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 65_535,
    },
    lost,
    pushErrorScope(filter: string) { scopes.push(filter); },
    popErrorScope() {
      if (!scopes.pop()) throw new Error('scope stack underflow');
      return Promise.resolve(null);
    },
    createBuffer(descriptor: { label?: string; size: number }) {
      const state = { label: descriptor.label ?? '', destroyCount: 0 };
      buffers.push(state);
      const backing = new ArrayBuffer(descriptor.size);
      return {
        label: state.label,
        size: descriptor.size,
        mapState: 'unmapped',
        destroy() { state.destroyCount += 1; },
        getMappedRange() { return backing; },
        unmap() {},
      };
    },
    createShaderModule() {
      return { getCompilationInfo: async () => ({ messages: [] }) };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    queue: {
      writeBuffer(buffer: { label?: string }, _offset: number, data: ArrayBuffer | ArrayBufferView) {
        const source = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        parameterWrites.push({ label: buffer.label ?? '', bytes: Uint8Array.from(source) });
      },
      submit(commandBuffers: Array<{ label: string; commands: Array<{ label: string }> }>) {
        const label = commandBuffers[0]?.label ?? 'unknown';
        const accepted = submits.length + 1 !== failSubmitAt;
        submits.push({ label, accepted });
        if (!accepted) throw new Error('injected queue.submit failure');
      },
    },
    createCommandEncoder(descriptor: { label?: string }) {
      const commands: Array<{ label: string }> = [];
      return {
        beginComputePass(passDescriptor: { label?: string }) {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() { commands.push({ label: passDescriptor.label ?? '' }); },
          };
        },
        finish() { return { label: descriptor.label ?? '', commands }; },
      };
    },
  };
  return {
    device: device as unknown as GPUDevice,
    buffers,
    submits,
    parameterWrites,
    scopes,
  };
}

test('multi-emitter step uses one submit and a failed submit cancels all reservations for recovery', async () => {
  const mock = makeDevice(1);
  const scene = await createTerraGltfParticleEmitterScene(mock.device, buildGlb());

  assert.equal(scene.status, 'ready');
  try {
    assert.throws(
      () => scene.step(0, new Map([[0, 1], [1, 1]])),
      /injected queue\.submit failure/,
    );
    assert.equal(mock.submits.length, 1, 'all emitter work is submitted in one queue.submit call');
    assert.equal(mock.submits[0]!.accepted, false, 'the rejected shared command buffer advances no emitters');

    assert.equal(scene.step(0, new Map([[0, 1], [1, 1]])), 2);
    assert.equal(scene.step(0, new Map([[0, 1], [1, 1]])), 2);
    assert.equal(mock.submits.length, 3, 'each frame attempts exactly one shared submission');
    assert.equal(mock.submits[1]!.accepted, true);
    assert.equal(mock.submits[2]!.accepted, true);

    const emissionIds = mock.parameterWrites
      .filter(write => write.label === 'CPU/GPU emitter fixture params')
      .map(write => new DataView(write.bytes.buffer, write.bytes.byteOffset, write.bytes.byteLength).getUint32(12, true));
    assert.deepEqual(emissionIds, [0, 0, 0, 0, 0, 0, 1, 1],
      'failed submit cancels both emitter reservations; next accepted frame reuses IDs then advances');
  } finally {
    scene.dispose();
  }
  assert.ok(mock.buffers.every(buffer => buffer.destroyCount === 1));
  assert.equal(mock.scopes.length, 0);
});
