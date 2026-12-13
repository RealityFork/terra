import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuMorphPntFailClosedGate,
} from '../src/terra/gltf/animation/gltf-morph-pnt-fail-closed.ts';
import type { GltfGpuMorphDeformer } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
import type { GltfGpuMorphTangentDeformer } from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

test('synchronous popErrorScope failure still attempts to pop every pushed scope and destroys setup buffers', async () => {
  let popCount = 0;
  let pushCount = 0;
  const destroyed: boolean[] = [];
  const device = {
    limits: {
      maxStorageBuffersPerShaderStage: 8,
      maxBufferSize: 1024,
      maxUniformBufferBindingSize: 64 * 1024,
      maxStorageBufferBindingSize: 1024,
    },
    features: { has: () => true },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope() { pushCount += 1; },
    popErrorScope() {
      popCount += 1;
      if (popCount === 1) throw new Error('injected synchronous pop failure');
      return Promise.resolve(null);
    },
    createBuffer(descriptor: { size: number }) {
      const buffer = {
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() { destroyed.push(true); },
      };
      return buffer;
    },
    createShaderModule() { return {}; },
  } as unknown as GPUDevice;

  const pn = {
    vertexCount: 1,
    targetCount: 0,
    positionsBuffer: {} as GPUBuffer,
    normalsBuffer: {} as GPUBuffer,
    encode() {},
    copyValidationStatus() {},
    updateWeights() {},
    dispose() {},
  } as GltfGpuMorphDeformer;
  const tangent = {
    vertexCount: 1,
    targetCount: 0,
    tangentsBuffer: {} as GPUBuffer,
    statusBuffer: {} as GPUBuffer,
    encode() {},
    copyStatus() {},
    updateWeights() {},
    dispose() {},
  } as GltfGpuMorphTangentDeformer;

  await assert.rejects(
    createGltfGpuMorphPntFailClosedGate(device, pn, tangent, { drawArgs: { indexCount: 3 } }),
    /injected synchronous pop failure/,
  );
  assert.equal(pushCount, 2);
  assert.equal(popCount, 2, 'the OOM scope must still be popped after validation pop throws synchronously');
  assert.equal(destroyed.length, 4, 'all buffers allocated during setup must be destroyed');
});
