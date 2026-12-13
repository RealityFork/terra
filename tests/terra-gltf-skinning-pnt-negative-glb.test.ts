import assert from 'node:assert/strict';
import test from 'node:test';
import {
  combineGltfSkinningPntFrontFace,
  combineGltfSkinningPntParity,
  createGltfGpuSkinningPntInstance,
  skinPntAttributesCpu,
} from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';
import { createGltfSkinningPntInstanceFromGlb } from '../src/terra/gltf/animation/gltf-skinning-pnt-gltf-adapter.ts';
import { buildPntSkinningGlb } from './support/terra/fixtures/viewer-skinning-pnt-normal-map-fixture.ts';

function mockDevice() {
  const writes: number[] = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536,
    },
    features: { has: () => false },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer() { writes.push(1); },
      submit() {},
    },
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
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
  } as unknown as GPUDevice;
  return { device, writes };
}

function reflectionX(): Float32Array {
  return new Float32Array([
    -1, 0, 0, 0,
     0, 1, 0, 0,
     0, 0, 1, 0,
     0, 0, 0, 1,
  ]);
}

function translationX(x: number): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, 0, 0, 1,
  ]);
}

function signedArea2(positions: Float32Array): number {
  const ax = positions[3]! - positions[0]!;
  const ay = positions[4]! - positions[1]!;
  const bx = positions[6]! - positions[0]!;
  const by = positions[7]! - positions[1]!;
  return ax * by - ay * bx;
}

function determinant3(m: ArrayLike<number>, offset: number): number {
  const a00 = m[offset]!, a01 = m[offset + 4]!, a02 = m[offset + 8]!;
  const a10 = m[offset + 1]!, a11 = m[offset + 5]!, a12 = m[offset + 9]!;
  const a20 = m[offset + 2]!, a21 = m[offset + 6]!, a22 = m[offset + 10]!;
  return a00 * (a11 * a22 - a12 * a21) -
    a01 * (a10 * a22 - a12 * a20) +
    a02 * (a10 * a21 - a11 * a20);
}

const importOptions = { nodeIndex: 0, primitiveIndex: 0, drawArgs: { indexCount: 3 } };

test('final model frontFace combines model and mesh-local skin determinant signs', () => {
  assert.equal(combineGltfSkinningPntParity(1, 1), 1);
  assert.equal(combineGltfSkinningPntParity(-1, 1), -1);
  assert.equal(combineGltfSkinningPntParity(1, -1), -1);
  assert.equal(combineGltfSkinningPntParity(-1, -1), 1, 'two reflections restore CCW orientation');
  assert.equal(combineGltfSkinningPntFrontFace(-1, -1), 'ccw');
  assert.equal(combineGltfSkinningPntFrontFace(-1, 1), 'cw');
  assert.throws(() => combineGltfSkinningPntFrontFace(0 as -1, 1), /parity must each/);
});

test('generated GLB with one shared influence accepts uniform negative parity and selects CW', async () => {
  const mock = mockDevice();
  const imported = await createGltfSkinningPntInstanceFromGlb(
    mock.device,
    buildPntSkinningGlb(),
    importOptions,
  );
  let gpu: Awaited<ReturnType<typeof createGltfGpuSkinningPntInstance>> | undefined;
  try {
    const node = imported.imported.scene.getNode(1)!;
    node.setLocalMatrix(reflectionX());
    const matrices = imported.imported.computeJointMatrices(imported.meshInstance);
    assert.equal(matrices.length, 16);
    assert.ok(determinant3(matrices, 0) < 0, 'generated skin pose must be uniformly mirrored');
    assert.deepEqual(Array.from(imported.source.jointIndices0), [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(imported.source.weights0), [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);

    const cpu = skinPntAttributesCpu(imported.source, matrices, { allowUniformNegativeParity: true });
    assert.ok(signedArea2(cpu.positions) < 0, 'one shared reflection flips the source triangle winding');
    assert.deepEqual(Array.from(cpu.tangents.filter((_value, index) => index % 4 === 3)), [1, 1, 1]);

    gpu = await createGltfGpuSkinningPntInstance(mock.device, imported.source, {
      drawArgs: { indexCount: imported.primitive.indices.length },
      allowUniformNegativeParity: true,
    });
    const frame = gpu.beginFrame(matrices);
    assert.equal(frame.parity, -1);
    assert.equal(frame.frontFace, 'cw');
    frame.abort();
  } finally {
    gpu?.dispose();
    imported.dispose();
  }
});

test('generated GLB with different vertex influences can preserve CCW despite every joint det<0, so opt-in still rejects', async () => {
  const mock = mockDevice();
  const imported = await createGltfSkinningPntInstanceFromGlb(
    mock.device,
    buildPntSkinningGlb({ jointCount: 2, varyingVertexInfluences: true }),
    importOptions,
  );
  let gpu: Awaited<ReturnType<typeof createGltfGpuSkinningPntInstance>> | undefined;
  try {
    imported.imported.scene.getNode(1)!.setLocalMatrix(reflectionX());
    // Joint 1 is a child of joint 0. Parent reflection turns this local -1 translation into world +1.
    imported.imported.scene.getNode(2)!.setLocalMatrix(translationX(-1));
    const matrices = imported.imported.computeJointMatrices(imported.meshInstance);
    assert.equal(matrices.length, 32);
    assert.ok(determinant3(matrices, 0) < 0 && determinant3(matrices, 16) < 0);
    assert.deepEqual(Array.from(imported.source.jointIndices0), [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(imported.source.weights0), [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);

    // Apply the actual returned GLB joint matrices by each vertex's single active joint.
    // The middle vertex uses joint 1 (+1 translation), while the others use joint 0.
    const manuallySkinned = new Float32Array(imported.source.positions.length);
    for (let vertex = 0; vertex < imported.primitive.vertexCount; vertex += 1) {
      const joint = imported.source.jointIndices0[vertex * 4]!;
      const matrixOffset = joint * 16;
      const p = vertex * 3;
      const x = imported.source.positions[p]!;
      const y = imported.source.positions[p + 1]!;
      const z = imported.source.positions[p + 2]!;
      manuallySkinned[p] = matrices[matrixOffset]! * x + matrices[matrixOffset + 4]! * y +
        matrices[matrixOffset + 8]! * z + matrices[matrixOffset + 12]!;
      manuallySkinned[p + 1] = matrices[matrixOffset + 1]! * x + matrices[matrixOffset + 5]! * y +
        matrices[matrixOffset + 9]! * z + matrices[matrixOffset + 13]!;
      manuallySkinned[p + 2] = matrices[matrixOffset + 2]! * x + matrices[matrixOffset + 6]! * y +
        matrices[matrixOffset + 10]! * z + matrices[matrixOffset + 14]!;
    }
    assert.ok(signedArea2(manuallySkinned) > 0, 'actual GLB joint translations reverse the assumed primitive winding');

    assert.throws(
      () => skinPntAttributesCpu(imported.source, matrices, { allowUniformNegativeParity: true }),
      /negative parity requires identical per-vertex/,
    );

    gpu = await createGltfGpuSkinningPntInstance(mock.device, imported.source, {
      drawArgs: { indexCount: imported.primitive.indices.length },
      allowUniformNegativeParity: true,
    });
    const writesBefore = mock.writes.length;
    assert.throws(() => gpu!.beginFrame(matrices), /negative parity requires identical per-vertex/);
    assert.equal(mock.writes.length, writesBefore, 'incompatible pose must fail before writing frame state');
  } finally {
    gpu?.dispose();
    imported.dispose();
  }
});
