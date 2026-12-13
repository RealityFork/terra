import { skinVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-cpu-skinning.ts';
import { createGltfComputeSkinningContext } from '../src/terra/gltf/animation/gltf-compute-skinning.ts';
import { createGltfGpuSkinningDeformer, type GltfGpuSkinningSource } from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';

interface CpuFixture {
  document: unknown;
  binary: Uint8Array;
  accessors: { position: number; normal: number; joints0: number; weights0: number };
}

function makeCpuFixture(
  positions: Float32Array,
  normals: Float32Array,
  joints: Uint8Array,
  weights: Float32Array,
): CpuFixture {
  const arrays: ArrayBufferView[] = [positions, normals, joints, weights];
  const types = ['VEC3', 'VEC3', 'VEC4', 'VEC4'];
  const components = [5126, 5126, 5121, 5126];
  const bufferViews: Record<string, number>[] = [];
  const accessors: Record<string, unknown>[] = [];
  const chunks = arrays.map((array, index) => {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength).slice();
    const bufferView = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: bufferViews.reduce((sum, view) => sum + view.byteLength, 0), byteLength: bytes.length });
    accessors.push({ bufferView, componentType: components[index], count: positions.length / 3, type: types[index] });
    return bytes;
  });
  const byteLength = chunks.reduce((sum, bytes) => sum + bytes.length, 0);
  const binary = new Uint8Array(byteLength);
  let offset = 0;
  chunks.forEach((bytes) => { binary.set(bytes, offset); offset += bytes.length; });
  return {
    document: { buffers: [{ byteLength }], bufferViews, accessors },
    binary,
    accessors: { position: 0, normal: 1, joints0: 2, weights0: 3 },
  };
}

function trsZ(angle: number, sx: number, sy: number, sz: number, tx = 0, ty = 0, tz = 0): Float32Array {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return new Float32Array([
    c * sx, s * sx, 0, 0,
    -s * sy, c * sy, 0, 0,
    0, 0, sz, 0,
    tx, ty, tz, 1,
  ]);
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 2e-4): void {
  if (actual.length !== expected.length) throw new Error(`${label}: length mismatch ${actual.length} !== ${expected.length}`);
  for (let i = 0; i < actual.length; i += 1) {
    if (!Number.isFinite(actual[i]) || Math.abs(actual[i]! - expected[i]!) > epsilon) {
      throw new Error(`${label} component ${i}: GPU ${actual[i]}, CPU ${expected[i]}`);
    }
  }
}

function unpackVec4(packed: Float32Array, vertexCount: number): Float32Array {
  const result = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i += 1) {
    result[i * 3] = packed[i * 4]!;
    result[i * 3 + 1] = packed[i * 4 + 1]!;
    result[i * 3 + 2] = packed[i * 4 + 2]!;
  }
  return result;
}

export async function runComputeSkinningReadbackTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let deformer: Awaited<ReturnType<typeof createGltfGpuSkinningDeformer>> | undefined;
  const vertexCount = 3;
  const stagingPositions = device.createBuffer({ size: vertexCount * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const stagingNormals = device.createBuffer({ size: vertexCount * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const stagingStatus = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  const positions = new Float32Array([1, 0, 0, 0, 1, 0, 1, 1, 0]);
  const normals = new Float32Array([1, 0, 0, 0, 1, 0, 1, 1, 0]);
  const joints = new Uint32Array([0, 0, 0, 0, 0, 1, 0, 0, 2, 2, 2, 2]);
  const weights = new Float32Array([1, 0, 0, 0, 0.25, 0.75, 0, 0, 1, 0, 0, 0]);
  const source: GltfGpuSkinningSource = { positions, normals, jointIndices0: joints, weights0: weights, jointCount: 3 };
  const fixture = makeCpuFixture(positions, normals, new Uint8Array(joints), weights);
  const poses = [
    new Float32Array([
      ...trsZ(Math.PI / 2, 1, 1, 1, 1, 0, 0),
      ...trsZ(0, 1.5, 0.75, 2, -0.5, 0, 0),
      ...trsZ(0, -1, 2, 0.5, 0, 1, 0),
    ]),
    new Float32Array([
      ...trsZ(-Math.PI / 4, 1, 1, 1, -0.25, 0.75, 0),
      ...trsZ(Math.PI / 6, 0.8, 1.3, 1.1, 0.5, -0.25, 0),
      ...trsZ(Math.PI / 8, -1.25, 0.9, 0.7, 0, -0.5, 0),
    ]),
    new Float32Array([
      ...trsZ(Math.PI / 2, 1, 1, 1, 1, 0, 0),
      ...trsZ(0, 1.5, 0.75, 2, -0.5, 0, 0),
      ...trsZ(0, -1, 2, 0.5, 0, 1, 0),
    ]),
  ];

  try {
    deformer = await createGltfGpuSkinningDeformer(device, source);
    const outputPositions = deformer.positionsBuffer;
    const outputNormals = deformer.normalsBuffer;
    for (let poseIndex = 0; poseIndex < poses.length; poseIndex += 1) {
      const matrices = poses[poseIndex]!;
      const cpu = skinVertexAttributesCpu(fixture.document, [fixture.binary], fixture.accessors, matrices);
      deformer.updatePose(matrices);
      const encoder = device.createCommandEncoder({ label: `reusable skinning pose ${poseIndex} reference readback` });
      deformer.encode(encoder);
      encoder.copyBufferToBuffer(outputPositions, 0, stagingPositions, 0, vertexCount * 16);
      encoder.copyBufferToBuffer(outputNormals, 0, stagingNormals, 0, vertexCount * 16);
      deformer.copyValidationStatus(encoder, stagingStatus);
      device.queue.submit([encoder.finish()]);
      await Promise.all([
        stagingPositions.mapAsync(GPUMapMode.READ),
        stagingNormals.mapAsync(GPUMapMode.READ),
        stagingStatus.mapAsync(GPUMapMode.READ),
      ]);
      const gpuPositions = unpackVec4(new Float32Array(stagingPositions.getMappedRange().slice(0)), vertexCount);
      const gpuNormals = unpackVec4(new Float32Array(stagingNormals.getMappedRange().slice(0)), vertexCount);
      const status = new Uint32Array(stagingStatus.getMappedRange().slice(0))[0]!;
      stagingPositions.unmap();
      stagingNormals.unmap();
      stagingStatus.unmap();
      if (status !== 0) throw new Error(`GPU transform guard flagged pose ${poseIndex}: status=${status}`);
      compare(gpuPositions, cpu.positions, `pose ${poseIndex} positions`);
      compare(gpuNormals, cpu.normals!, `pose ${poseIndex} normals`);
      if (deformer.positionsBuffer !== outputPositions || deformer.normalsBuffer !== outputNormals) {
        throw new Error('Reusable deformer replaced an output buffer during pose update');
      }
    }
    const compute = await createGltfComputeSkinningContext(device);
    const boundaryPositions = new Float32Array([
      8388608, 0, 0,
      8388608, 0, 0,
      8388608, 0, 0,
    ]);
    const boundaryNormals = new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]);
    const boundaryJoints = new Uint8Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]);
    const boundaryWeights = new Float32Array([
      0.5, 0.5000001192092896, 0, 0,
      0.5, 0.5000001192092896, 0, 0,
      0.5, 0.5000001192092896, 0, 0,
    ]);
    const boundaryFixture = makeCpuFixture(boundaryPositions, boundaryNormals, boundaryJoints, boundaryWeights);
    const boundaryMatrices = new Float32Array([
      ...trsZ(0, 1, 1, 1), ...trsZ(0, 1, 1, 1),
    ]);
    const cpuBoundary = skinVertexAttributesCpu(
      boundaryFixture.document,
      [boundaryFixture.binary],
      boundaryFixture.accessors,
      boundaryMatrices,
    );
    const gpuBoundary = await compute.skin({
      positions: boundaryPositions,
      normals: boundaryNormals,
      joints0: new Uint32Array(boundaryJoints),
      weights0: boundaryWeights,
    }, boundaryMatrices);
    compare(gpuBoundary.positions, cpuBoundary.positions, 'near-unit weight sum at large coordinates');
    if (gpuBoundary.positions[0] !== 8388608) {
      throw new Error(`near-unit weight sum changed large coordinate: expected 8388608, got ${gpuBoundary.positions[0]}`);
    }
    return `PASS: reusable GPU deformer matched CPU for ${poses.length} poses and compute skinning matched the CPU reference for near-unit Float32 weights at x=8388608.`;
  } finally {
    for (const buffer of [stagingPositions, stagingNormals, stagingStatus]) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    deformer?.dispose();
    device.destroy();
  }
}
