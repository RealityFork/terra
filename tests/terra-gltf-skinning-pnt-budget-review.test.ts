import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfGpuSkinningPntInstance,
  type GltfGpuSkinningPntSource,
} from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';

function mockDevice() {
  const buffers: Array<{ size: number; mapState: string; destroyed: boolean; destroy(): void; getMappedRange(): ArrayBuffer; unmap(): void }> = [];
  const stack: string[] = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 64 * 1024,
    },
    features: { has: () => false },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: { writeBuffer() {}, submit() {} },
    pushErrorScope(kind: string) { stack.push(kind); },
    popErrorScope() { assert.ok(stack.length > 0); stack.pop(); return Promise.resolve(null); },
    createBuffer(descriptor: { size: number; mappedAtCreation?: boolean }) {
      const buffer = {
        size: descriptor.size,
        mapState: descriptor.mappedAtCreation ? 'mapped' : 'unmapped',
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
  return { device, buffers };
}

const source: GltfGpuSkinningPntSource = {
  positions: new Float32Array([0, 0, 0]),
  normals: new Float32Array([0, 0, 1]),
  tangents: new Float32Array([1, 0, 0, 1]),
  jointIndices0: new Uint32Array([0, 0, 0, 0]),
  weights0: new Float32Array([1, 0, 0, 0]),
  jointCount: 1,
};

test('PNT maxGpuBufferBytes includes tangent output and exact gate allocations before allocating', async () => {
  const mock = mockDevice();
  // This cap is below the exact allocation: 160*vertex + 128*joint + 84 = 372 bytes.
  // The former formula omitted the tangent output and incorrectly admitted a 360-byte cap.
  await assert.rejects(
    createGltfGpuSkinningPntInstance(mock.device, source, {
      drawArgs: { indexCount: 3 },
      maxGpuBufferBytes: 360,
    }),
    /aggregate skin P\/N\/T buffers exceed maxGpuBufferBytes/,
  );
  assert.equal(mock.buffers.length, 0, 'budget rejection must occur before GPU allocation');
});
