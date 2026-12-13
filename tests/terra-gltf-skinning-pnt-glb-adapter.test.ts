import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGltfSkinningPntInstanceFromGlb,
  GltfSkinningPntGlbError,
} from '../src/terra/gltf/animation/gltf-skinning-pnt-gltf-adapter.ts';
import { buildPntSkinningGlb } from './support/terra/fixtures/viewer-skinning-pnt-normal-map-fixture.ts';

function mockDevice(): GPUDevice {
  return {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536,
    },
    features: { has: () => false },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: { writeBuffer() {}, submit() {} },
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(descriptor: { size: number }) {
      return {
        size: descriptor.size,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() {},
      };
    },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  } as unknown as GPUDevice;
}

const options = { nodeIndex: 0, primitiveIndex: 0, drawArgs: { indexCount: 3 } };

test('real GLB parsing preserves TANGENT VEC4, indexed primitive, joints and weights for P/N/T adapter', async () => {
  const imported = await createGltfSkinningPntInstanceFromGlb(mockDevice(), buildPntSkinningGlb(), options);
  try {
    assert.equal(imported.meshIndex, 0);
    assert.equal(imported.nodeIndex, 0);
    assert.equal(imported.primitiveIndex, 0);
    assert.equal(imported.primitive.vertexCount, 3);
    assert.deepEqual(Array.from(imported.primitive.indices), [0, 1, 2]);
    assert.deepEqual(Array.from(imported.source.tangents), [1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0, -1]);
    assert.deepEqual(Array.from(imported.source.jointIndices0.slice(0, 4)), [0, 0, 0, 0]);
    assert.deepEqual(Array.from(imported.source.weights0.slice(0, 4)), [1, 0, 0, 0]);
    const cpu = imported.skinCpu();
    assert.deepEqual(Array.from(cpu.positions), Array.from(imported.primitive.positions));
    assert.deepEqual(Array.from(cpu.tangents), Array.from(imported.primitive.tangents!));
    assert.ok(imported.gpu.cpuSnapshotBytes > 0);
  } finally {
    imported.dispose();
  }
});

test('GLB adapter rejects missing tangent and bounded-input/structure excess before GPU creation', async () => {
  const glb = buildPntSkinningGlb();
  await assert.rejects(
    createGltfSkinningPntInstanceFromGlb(mockDevice(), glb, { ...options, maxGlbBytes: 1 }),
    /exceeds maxGlbBytes/,
  );
  await assert.rejects(
    createGltfSkinningPntInstanceFromGlb(mockDevice(), glb, { ...options, maxNodeCount: 1 }),
    /maxNodeCount/,
  );
  await assert.rejects(
    createGltfSkinningPntInstanceFromGlb(mockDevice(), glb, { ...options, maxTrackedCpuBytes: 2 }),
    /maxTrackedCpuBytes/,
  );
  await assert.rejects(
    createGltfSkinningPntInstanceFromGlb(mockDevice(), buildPntSkinningGlb({ tangent: false }), options),
    (error: unknown) => error instanceof GltfSkinningPntGlbError && /TANGENT FLOAT VEC4/.test(error.message),
  );
  await assert.rejects(
    createGltfSkinningPntInstanceFromGlb(
      mockDevice(),
      buildPntSkinningGlb({ jointCount: 2 }),
      { ...options, maxJointCount: 1 },
    ),
    /maxJointCount/,
  );
});

test('GLB CPU-bound pose stays fail-closed by default for negative parity and mixed influences', async () => {
  const negative = await createGltfSkinningPntInstanceFromGlb(mockDevice(), buildPntSkinningGlb(), options);
  try {
    negative.imported.scene.getNode(1)!.setLocalMatrix(new Float32Array([
      -1, 0, 0, 0,
       0, 1, 0, 0,
       0, 0, 1, 0,
       0, 0, 0, 1,
    ]));
    assert.throws(() => negative.skinCpu(), /negative joint transform parity/);
  } finally {
    negative.dispose();
  }

  const mixed = await createGltfSkinningPntInstanceFromGlb(
    mockDevice(),
    buildPntSkinningGlb({ jointCount: 2, mixedWeights: true }),
    options,
  );
  try {
    mixed.imported.scene.getNode(2)!.setLocalMatrix(new Float32Array([
      -1, 0, 0, 0,
       0, 1, 0, 0,
       0, 0, 1, 0,
       0, 0, 0, 1,
    ]));
    assert.throws(() => mixed.skinCpu(), /mixed joint transform parity/);
  } finally {
    mixed.dispose();
  }
});
