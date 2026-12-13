import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraParticleBillboardRenderer,
  TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
} from '../src/terra/particles/particle-billboard-renderer.ts';
import type { TerraGltfParticleEmitterBinding } from '../src/terra/gltf/gltf-particle-emitter-scene.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;

interface OwnedMockBuffer {
  readonly label: string;
  readonly size: number;
  readonly usage: number;
  destroyed: number;
  destroy(): void;
}

function stateBuffer(nodeIndex: number, capacity: number): GPUBuffer {
  return {
    label: 'caller-state-' + nodeIndex,
    size: capacity * TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
    usage: STORAGE | COPY_SRC,
    destroy() {},
  } as unknown as GPUBuffer;
}

function binding(nodeIndex: number, capacity: number): TerraGltfParticleEmitterBinding {
  return {
    nodeIndex,
    capacity,
    batchCapacity: Math.min(capacity, 2),
    config: {} as TerraGltfParticleEmitterBinding['config'],
    stateBuffer: stateBuffer(nodeIndex, capacity),
  };
}

function makeDeviceMock() {
  const ownedBuffers: OwnedMockBuffer[] = [];
  const scopes: string[] = [];
  let failAllocationNumber: number | undefined;
  const device: any = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxUniformBufferBindingSize: 65_536,
      minUniformBufferOffsetAlignment: 256,
      maxStorageBuffersPerShaderStage: 8,
      maxComputeWorkgroupsPerDimension: 65_535,
    },
    features: { has: () => false },
    lost: new Promise(() => {}),
    pushErrorScope(filter: string) { scopes.push(filter); },
    popErrorScope() {
      if (scopes.length === 0) throw new Error('mock error-scope underflow');
      scopes.pop();
      return Promise.resolve(null);
    },
    createShaderModule() {
      return { getCompilationInfo: async () => ({ messages: [] }) };
    },
    createBindGroupLayout(descriptor: unknown) { return { descriptor }; },
    createPipelineLayout(descriptor: unknown) { return { descriptor }; },
    createRenderPipeline(descriptor: { label?: string }) {
      return { label: descriptor.label, getBindGroupLayout() { return {}; } };
    },
    createComputePipeline(descriptor: { label?: string }) { return { label: descriptor.label }; },
    createBindGroup(descriptor: unknown) { return { descriptor }; },
    createBuffer(descriptor: { label?: string; size: number; usage: number }) {
      if (ownedBuffers.length + 1 === failAllocationNumber) {
        failAllocationNumber = undefined;
        throw new Error('injected candidate sort-buffer allocation failure');
      }
      const resource: OwnedMockBuffer = {
        label: descriptor.label ?? '',
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: 0,
        destroy() { this.destroyed += 1; },
      };
      ownedBuffers.push(resource);
      return resource as unknown as GPUBuffer;
    },
    queue: {
      writeBuffer() {},
      submit() {},
      onSubmittedWorkDone: async () => {},
    },
  };
  return {
    device: device as GPUDevice,
    ownedBuffers,
    scopes,
    failNextSecondAllocationOfCandidate() {
      failAllocationNumber = ownedBuffers.length + 2;
    },
  };
}

test('failed batched-sort rebind rolls back candidate scratch and preserves active scene resources', async () => {
  const mock = makeDeviceMock();
  const renderer = await createTerraParticleBillboardRenderer(mock.device, {
    colorFormat: 'rgba8unorm',
    depthSortAlpha: true,
  });
  const originalBindings = [binding(3, 5), binding(7, 2)];
  const replacementBindings = [binding(11, 9), binding(13, 3)];

  try {
    assert.equal(await renderer.bindScene(originalBindings), true);
    const originalBytes = renderer.sortingBytes;
    const originalDiagnostics = renderer.getSortedItemsBufferForDiagnostics(3);
    assert.ok(originalDiagnostics);

    const originalPrivate = mock.ownedBuffers.filter(buffer =>
      buffer.label.includes('shared particle snapshot') ||
      buffer.label.includes('shared sort item ranges') ||
      buffer.label.includes('shared emitter sort metadata') ||
      buffer.label.includes('shared dispatch parameters'));
    assert.equal(originalPrivate.length, 4);
    assert.ok(originalPrivate.every(buffer => buffer.destroyed === 0));

    mock.failNextSecondAllocationOfCandidate();
    assert.equal(await renderer.bindScene(replacementBindings), false);
    assert.match(renderer.reason ?? '', /injected candidate sort-buffer allocation failure/);

    assert.equal(renderer.sortingBytes, originalBytes);
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(3), originalDiagnostics);
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(11), undefined);
    assert.ok(originalPrivate.every(buffer => buffer.destroyed === 0),
      'failed replacement must retain every buffer used by the active scene');
    const failedCandidate = mock.ownedBuffers.filter(buffer =>
      buffer.label.includes('shared particle snapshot') && buffer !== originalPrivate[0]);
    assert.equal(failedCandidate.length, 1);
    assert.equal(failedCandidate[0]!.destroyed, 1,
      'partially allocated candidate scratch must be destroyed during rollback');
    assert.deepEqual(mock.scopes, [], 'rollback must pop both allocation scopes');

    assert.equal(await renderer.bindScene(replacementBindings), true, 'a later valid bind should recover');
    assert.equal(renderer.getSortedItemsBufferForDiagnostics(3), undefined);
    assert.ok(originalPrivate.every(buffer => buffer.destroyed === 1),
      'old scratch is retired only after successful replacement');
    assert.ok(renderer.getSortedItemsBufferForDiagnostics(11));
  } finally {
    await renderer.dispose();
  }
});
