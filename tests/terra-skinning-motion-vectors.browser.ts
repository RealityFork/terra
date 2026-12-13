import {
  createGltfGpuSkinningDeformer,
  type GltfGpuSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';
import { skinPntAttributesCpu, type GltfGpuSkinningPntSource } from '../src/terra/gltf/animation/gltf-skinning-pnt.ts';
import {
  computeTerraMotionVectorsCpu,
  createTerraMotionVectorGpuPass,
} from '../src/terra/postprocess/motion-vectors.ts';

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);
const VERTEX_COUNT = 3;
const VERTEX_BYTES = VERTEX_COUNT * 16;
const FRAME_COUNT = 4;

const source: GltfGpuSkinningPntSource = {
  positions: new Float32Array([
    -0.15, -0.15, 0.5,
     0.15, -0.15, 0.5,
     0, 0.15, 0.5,
  ]),
  normals: new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]),
  tangents: new Float32Array([
    1, 0, 0, 1,
    1, 0, 0, 1,
    1, 0, 0, 1,
  ]),
  jointIndices0: new Uint32Array([
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0, 0,
  ]),
  weights0: new Float32Array([
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]),
  jointCount: 1,
};

interface Pose {
  readonly ax: number;
  readonly ay: number;
  readonly bx: number;
  readonly by: number;
  readonly resetA: boolean;
}
const poses: readonly Pose[] = [
  { ax: 0, ay: 0, bx: 0, by: 0, resetA: true },
  { ax: 0.2, ay: 0, bx: 0, by: 0.4, resetA: false },
  { ax: 0.5, ay: 0, bx: 0, by: 0.4, resetA: true },
  { ax: -0.1, ay: 0, bx: 0, by: -0.2, resetA: false },
];

function jointMatrix(tx: number, ty: number): Float32Array {
  const matrix = new Float32Array(IDENTITY);
  matrix[12] = tx;
  matrix[13] = ty;
  return matrix;
}
function toSkinSource(value: GltfGpuSkinningPntSource): GltfGpuSkinningSource {
  return {
    positions: value.positions,
    normals: value.normals,
    jointIndices0: value.jointIndices0,
    weights0: value.weights0,
    jointCount: value.jointCount,
  };
}
function packPositionVec4(values: Float32Array): Float32Array {
  const packed = new Float32Array(VERTEX_COUNT * 4);
  for (let vertex = 0; vertex < VERTEX_COUNT; vertex += 1) {
    packed[vertex * 4] = values[vertex * 3]!;
    packed[vertex * 4 + 1] = values[vertex * 3 + 1]!;
    packed[vertex * 4 + 2] = values[vertex * 3 + 2]!;
    packed[vertex * 4 + 3] = 1;
  }
  return packed;
}
function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 3e-5): void {
  if (actual.length !== expected.length) throw new Error(label + ' length mismatch');
  for (let i = 0; i < actual.length; i += 1) {
    if (!Number.isFinite(actual[i]) || Math.abs(actual[i]! - expected[i]!) > epsilon) {
      throw new Error(label + ' component ' + i + ': GPU ' + actual[i] + ', CPU ' + expected[i]);
    }
  }
}
function asVector(current: Float32Array, previous: Float32Array | undefined): Float32Array {
  return computeTerraMotionVectorsCpu(
    packPositionVec4(current),
    IDENTITY,
    previous ? packPositionVec4(previous) : undefined,
    previous ? IDENTITY : undefined,
  ).values;
}

export async function runSkinningMotionIndependentHistoryGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let skinA: Awaited<ReturnType<typeof createGltfGpuSkinningDeformer>> | undefined;
  let skinB: Awaited<ReturnType<typeof createGltfGpuSkinningDeformer>> | undefined;
  let motionA: Awaited<ReturnType<typeof createTerraMotionVectorGpuPass>> | undefined;
  let motionB: Awaited<ReturnType<typeof createTerraMotionVectorGpuPass>> | undefined;
  const owned: GPUBuffer[] = [];
  try {
    skinA = await createGltfGpuSkinningDeformer(device, toSkinSource(source));
    skinB = await createGltfGpuSkinningDeformer(device, toSkinSource(source));
    const historyA = device.createBuffer({
      label: 'skin instance A previous positions',
      size: VERTEX_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const historyB = device.createBuffer({
      label: 'skin instance B previous positions',
      size: VERTEX_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const motionCaptureA = device.createBuffer({
      label: 'skin instance A motion capture',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const motionCaptureB = device.createBuffer({
      label: 'skin instance B motion capture',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const positionCaptureA = device.createBuffer({
      label: 'skin instance A position capture',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const positionCaptureB = device.createBuffer({
      label: 'skin instance B position capture',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const readbackA = device.createBuffer({
      label: 'skin instance A batch readback',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const readbackB = device.createBuffer({
      label: 'skin instance B batch readback',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const readbackPositionA = device.createBuffer({
      label: 'skin instance A position batch readback',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const readbackPositionB = device.createBuffer({
      label: 'skin instance B position batch readback',
      size: VERTEX_BYTES * FRAME_COUNT,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(
      historyA, historyB,
      motionCaptureA, motionCaptureB,
      positionCaptureA, positionCaptureB,
      readbackA, readbackB, readbackPositionA, readbackPositionB,
    );
    motionA = await createTerraMotionVectorGpuPass(device, skinA.positionsBuffer, historyA, VERTEX_COUNT, VERTEX_BYTES);
    motionB = await createTerraMotionVectorGpuPass(device, skinB.positionsBuffer, historyB, VERTEX_COUNT, VERTEX_BYTES);

    let previousCpuA: Float32Array | undefined;
    let previousCpuB: Float32Array | undefined;
    const expectedMotionA: Float32Array[] = [];
    const expectedMotionB: Float32Array[] = [];
    const expectedPositionA: Float32Array[] = [];
    const expectedPositionB: Float32Array[] = [];

    for (let frame = 0; frame < FRAME_COUNT; frame += 1) {
      const pose = poses[frame]!;
      const matrixA = jointMatrix(pose.ax, pose.ay);
      const matrixB = jointMatrix(pose.bx, pose.by);
      const cpuA = skinPntAttributesCpu(source, matrixA);
      const cpuB = skinPntAttributesCpu(source, matrixB);

      // Submit both skin producers before the two dependent motion passes.
      skinA.updatePose(matrixA);
      const skinEncoderA = device.createCommandEncoder({ label: 'skin A pose ' + frame });
      skinA.encode(skinEncoderA);
      device.queue.submit([skinEncoderA.finish()]);

      skinB.updatePose(matrixB);
      const skinEncoderB = device.createCommandEncoder({ label: 'skin B pose ' + frame });
      skinB.encode(skinEncoderB);
      device.queue.submit([skinEncoderB.finish()]);

      motionA.submitFrame(IDENTITY, pose.resetA ? undefined : IDENTITY);
      motionB.submitFrame(IDENTITY, frame === 0 ? undefined : IDENTITY);

      const copy = device.createCommandEncoder({ label: 'skin-motion independent histories ' + frame });
      const offset = frame * VERTEX_BYTES;
      copy.copyBufferToBuffer(motionA.outputBuffer, 0, motionCaptureA, offset, VERTEX_BYTES);
      copy.copyBufferToBuffer(motionB.outputBuffer, 0, motionCaptureB, offset, VERTEX_BYTES);
      copy.copyBufferToBuffer(skinA.positionsBuffer, 0, positionCaptureA, offset, VERTEX_BYTES);
      copy.copyBufferToBuffer(skinB.positionsBuffer, 0, positionCaptureB, offset, VERTEX_BYTES);
      // Each history buffer is updated only after its own motion dispatch has read it.
      copy.copyBufferToBuffer(skinA.positionsBuffer, 0, historyA, 0, VERTEX_BYTES);
      copy.copyBufferToBuffer(skinB.positionsBuffer, 0, historyB, 0, VERTEX_BYTES);
      device.queue.submit([copy.finish()]);

      expectedMotionA.push(asVector(cpuA.positions, pose.resetA ? undefined : previousCpuA));
      expectedMotionB.push(asVector(cpuB.positions, frame === 0 ? undefined : previousCpuB));
      expectedPositionA.push(packPositionVec4(cpuA.positions));
      expectedPositionB.push(packPositionVec4(cpuB.positions));
      previousCpuA = cpuA.positions;
      previousCpuB = cpuB.positions;
    }

    await device.queue.onSubmittedWorkDone();
    const finalReadback = device.createCommandEncoder({ label: 'single skin-motion batch readback' });
    finalReadback.copyBufferToBuffer(motionCaptureA, 0, readbackA, 0, motionCaptureA.size);
    finalReadback.copyBufferToBuffer(motionCaptureB, 0, readbackB, 0, motionCaptureB.size);
    finalReadback.copyBufferToBuffer(positionCaptureA, 0, readbackPositionA, 0, positionCaptureA.size);
    finalReadback.copyBufferToBuffer(positionCaptureB, 0, readbackPositionB, 0, positionCaptureB.size);
    device.queue.submit([finalReadback.finish()]);
    await Promise.all([
      readbackA.mapAsync(GPUMapMode.READ),
      readbackB.mapAsync(GPUMapMode.READ),
      readbackPositionA.mapAsync(GPUMapMode.READ),
      readbackPositionB.mapAsync(GPUMapMode.READ),
    ]);
    try {
      const motionValuesA = new Float32Array(readbackA.getMappedRange().slice(0));
      const motionValuesB = new Float32Array(readbackB.getMappedRange().slice(0));
      const positionsValuesA = new Float32Array(readbackPositionA.getMappedRange().slice(0));
      const positionsValuesB = new Float32Array(readbackPositionB.getMappedRange().slice(0));
      for (let frame = 0; frame < FRAME_COUNT; frame += 1) {
        const start = frame * VERTEX_COUNT * 4;
        const end = start + VERTEX_COUNT * 4;
        compare(motionValuesA.subarray(start, end), expectedMotionA[frame]!, 'A frame ' + frame + ' motion');
        compare(motionValuesB.subarray(start, end), expectedMotionB[frame]!, 'B frame ' + frame + ' motion');
        compare(positionsValuesA.subarray(start, end), expectedPositionA[frame]!, 'A frame ' + frame + ' positions');
        compare(positionsValuesB.subarray(start, end), expectedPositionB[frame]!, 'B frame ' + frame + ' positions');
      }

      if (expectedMotionA[2]![2] !== 0 || expectedMotionB[2]![2] !== 1) {
        throw new Error('reset must invalidate A history without resetting B');
      }
      if (Math.abs(expectedMotionA[1]![0]! + 0.1) > 1e-6 ||
          Math.abs(expectedMotionB[1]![1]! - 0.2) > 1e-6) {
        throw new Error('two instances did not preserve their distinct motion histories');
      }
      if (Math.abs(expectedMotionA[3]![0]! - 0.3) > 1e-6 ||
          Math.abs(expectedMotionB[3]![1]! + 0.3) > 1e-6) {
        throw new Error('post-reset histories did not recover independently');
      }
    } finally {
      readbackA.unmap();
      readbackB.unmap();
      readbackPositionA.unmap();
      readbackPositionB.unmap();
    }

    await device.queue.onSubmittedWorkDone();
    return 'PASS: two GPU skin instances feed independent motion passes and history buffers. Four frames match CPU position/motion references; resetting A leaves B valid, both recover independently, with one final batched readback.';
  } finally {
    motionA?.dispose();
    motionB?.dispose();
    skinA?.dispose();
    skinB?.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* best effort */ } }
    device.destroy();
  }
}
