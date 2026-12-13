import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuSkinningPntInstance,
  type GltfGpuSkinningPntSource,
} from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

function lossDuringFinalScopesDevice() {
  const lost = deferred<GPUDeviceLostInfo>();
  const finalPopsStarted = deferred<void>();
  const finalPopResults = [deferred<GPUError | null>(), deferred<GPUError | null>()];
  const buffers: Array<{ mapState: string; destroyed: boolean; destroy(): void; getMappedRange(): ArrayBuffer; unmap(): void }> = [];
  let pushCount = 0;
  let finalPopIndex = 0;

  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    features: { has: () => false },
    lost: lost.promise,
    queue: { writeBuffer() {}, submit() {} },
    pushErrorScope() { pushCount += 1; },
    popErrorScope() {
      if (pushCount < 5) return Promise.resolve(null);
      const index = finalPopIndex++;
      if (finalPopIndex === 2) finalPopsStarted.resolve();
      return finalPopResults[index]!.promise;
    },
    createBuffer(descriptor: { size: number }) {
      const buffer = {
        mapState: 'mapped',
        destroyed: false,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() { buffer.mapState = 'unmapped'; },
        destroy() { buffer.destroyed = true; },
      };
      buffers.push(buffer);
      return buffer;
    },
    createShaderModule() { return {}; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  } as unknown as GPUDevice;

  return { device, buffers, lose: lost.resolve, finalPopsStarted: finalPopsStarted.promise,
    resolveFinalPops: () => finalPopResults.forEach((entry) => entry.resolve(null)) };
}

function validSource(): GltfGpuSkinningPntSource {
  return {
    positions: new Float32Array([0, 0, 0]),
    normals: new Float32Array([0, 0, 1]),
    tangents: new Float32Array([1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0]),
    jointCount: 1,
  };
}

test('device loss during final async setup scopes rejects and rolls back the PNT instance', async () => {
  const mock = lossDuringFinalScopesDevice();
  const setup = createGltfGpuSkinningPntInstance(mock.device, validSource(), {
    drawArgs: { indexCount: 3 },
  });

  await mock.finalPopsStarted;
  mock.lose({ reason: 'destroyed', message: 'mock device lost during PNT setup' });
  await Promise.resolve(); // Let the registered device.lost observer set its guard before scope completion.
  mock.resolveFinalPops();

  await assert.rejects(setup, /device lost/i);
  assert.ok(mock.buffers.length > 0, 'the setup should have allocated partial GPU resources');
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed), 'every partial buffer must be destroyed after loss');
});
