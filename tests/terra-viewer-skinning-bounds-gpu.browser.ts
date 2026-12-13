import { createGltfIndirectSkinningDeformer } from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';
import { createViewerSkinningBoundsUpdater } from '../src/terra/viewer/animation/viewer-skinning-bounds.ts';

interface Case {
  readonly label: string;
  readonly positions: Float32Array;
  readonly jointIndices0: Uint32Array;
  readonly weights0: Float32Array;
  readonly jointMatrices: Float32Array;
  readonly meshWorldMatrix: Float32Array;
  readonly jointCount: number;
  readonly checkCancellationMagnitude?: boolean;
}

function matrix(values: readonly number[]): Float32Array {
  if (values.length !== 16) throw new Error('test matrix must contain 16 values');
  return new Float32Array(values);
}

function pack(...matrices: readonly Float32Array[]): Float32Array {
  return new Float32Array(matrices.flatMap((value) => Array.from(value)));
}

function transformWorld(matrixValues: ArrayLike<number>, x: number, y: number, z: number): [number, number, number] {
  return [
    matrixValues[0]! * x + matrixValues[4]! * y + matrixValues[8]! * z + matrixValues[12]!,
    matrixValues[1]! * x + matrixValues[5]! * y + matrixValues[9]! * z + matrixValues[13]!,
    matrixValues[2]! * x + matrixValues[6]! * y + matrixValues[10]! * z + matrixValues[14]!,
  ];
}

function inside(value: number, min: number, max: number): boolean {
  return value >= min && value <= max;
}

function makeCases(): Case[] {
  const quadIndices = new Uint32Array([0, 1, 2, 2, 1, 3]);
  const normals = new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]);
  return [
    {
      label: 'small weighted quad with negative/nonuniform scales',
      positions: new Float32Array([
        -0.2, 0, 0,
        0.2, 0, 0,
        -0.2, 0.5, 0.1,
        0.2, 0.5, 0.1,
      ]),
      jointIndices0: new Uint32Array([
        0, 1, 0, 0,
        0, 1, 0, 0,
        0, 1, 0, 0,
        1, 0, 0, 0,
      ]),
      weights0: new Float32Array([
        0.999999, 0.000001, 0, 0,
        0.000001, 0.999999, 0, 0,
        0.25, 0.75, 0, 0,
        1, 0, 0, 0,
      ]),
      jointMatrices: pack(
        matrix([-1, 0, 0, 0, 0.1, 1.2, 0, 0, 0, 0, 0.75, 0, 3, -2, 1, 1]),
        matrix([-0.8, 0.1, 0, 0, 0.2, 1.1, 0, 0, 0, 0, 0.9, 0, -1, 0.5, -2, 1]),
      ),
      meshWorldMatrix: matrix([-2, 0.1, 0, 0, 0.2, 1.5, 0.05, 0, 0, 0, -0.75, 0, 10, -4, 2, 1]),
      jointCount: 2,
    },
    {
      label: 'large coordinate quad under shrinking reflected palettes',
      positions: new Float32Array([
        -1200, -400, 20,
        900, -300, -40,
        -1000, 700, 30,
        1100, 800, -20,
      ]),
      jointIndices0: new Uint32Array([
        0, 1, 0, 0,
        1, 0, 0, 0,
        0, 1, 0, 0,
        1, 0, 0, 0,
      ]),
      weights0: new Float32Array([
        0.00001, 0.99999, 0, 0,
        0.99999, 0.00001, 0, 0,
        0.35, 0.65, 0, 0,
        0.7, 0.3, 0, 0,
      ]),
      jointMatrices: pack(
        matrix([-0.01, 0, 0, 0, 0.002, 0.015, 0, 0, 0, 0, 0.02, 0, 15, -20, 2, 1]),
        matrix([-0.018, 0.001, 0, 0, -0.001, 0.012, 0, 0, 0, 0, 0.016, 0, -5, 8, -3, 1]),
      ),
      meshWorldMatrix: matrix([1.5, 0, 0, 0, 0.2, -0.8, 0, 0, 0, 0, 1.2, 0, -100, 50, 20, 1]),
      jointCount: 2,
    },
    {
      label: 'extreme opposite translations with near-cancelling small weight difference',
      positions: new Float32Array([
        -1, 0, 0,
        1, 0, 0,
        -1, 1, 0,
        1, 1, 0,
      ]),
      jointIndices0: new Uint32Array([
        0, 1, 0, 0,
        0, 1, 0, 0,
        0, 1, 0, 0,
        0, 1, 0, 0,
      ]),
      weights0: new Float32Array([
        0.5000001, 0.4999999, 0, 0,
        0.5000001, 0.4999999, 0, 0,
        0.5000001, 0.4999999, 0, 0,
        0.5000001, 0.4999999, 0, 0,
      ]),
      jointMatrices: pack(
        matrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 100000000, 0, 0, 1]),
        matrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -100000000, 0, 0, 1]),
      ),
      meshWorldMatrix: matrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, -2, 1, 1]),
      jointCount: 2,
      checkCancellationMagnitude: true,
    },
  ].map((entry) => ({ ...entry, indices: quadIndices, normals })) as (Case & { readonly indices: Uint32Array; readonly normals: Float32Array })[];
}

async function runCase(device: GPUDevice, input: Case & { readonly indices: Uint32Array; readonly normals: Float32Array }): Promise<string> {
  const updater = createViewerSkinningBoundsUpdater({
    positions: input.positions,
    jointIndices0: input.jointIndices0,
    weights0: input.weights0,
    jointCount: input.jointCount,
  });
  const bounds = updater.update(input.jointMatrices, input.meshWorldMatrix);
  const deformer = await createGltfIndirectSkinningDeformer(device, {
    positions: input.positions,
    normals: input.normals,
    jointIndices0: input.jointIndices0,
    weights0: input.weights0,
    indices: input.indices,
    jointCount: input.jointCount,
  }, { maxCpuSnapshotBytes: 1024 * 1024 });
  const readbacks: GPUBuffer[] = [];
  try {
    const positionsRead = device.createBuffer({
      label: `${input.label} positions readback`,
      size: deformer.vertexCount * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.push(positionsRead);
    const statusRead = device.createBuffer({
      label: `${input.label} validation readback`,
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.push(statusRead);
    const argsRead = device.createBuffer({
      label: `${input.label} args readback`,
      size: 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.push(argsRead);

    deformer.updatePose(input.jointMatrices);
    const encoder = device.createCommandEncoder({ label: `${input.label} skin and bounds check` });
    deformer.encodeFrame(encoder);
    deformer.copyValidationStatus(encoder, statusRead);
    encoder.copyBufferToBuffer(deformer.positionsBuffer, 0, positionsRead, 0, deformer.vertexCount * 16);
    encoder.copyBufferToBuffer(deformer.drawIndirectBuffer, 0, argsRead, 0, 20);
    device.queue.submit([encoder.finish()]);
    await Promise.all(readbacks.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));

    const packed = new Float32Array(positionsRead.getMappedRange().slice(0));
    const status = new Uint32Array(statusRead.getMappedRange().slice(0))[0]!;
    const args = new Uint32Array(argsRead.getMappedRange().slice(0));
    if (status !== 0) throw new Error(`${input.label}: GPU deformer rejected the pose with status ${status}`);
    if (args[0] !== input.indices.length || args[1] !== 1 || args[2] !== 0 || args[3] !== 0 || args[4] !== 0) {
      throw new Error(`${input.label}: unexpected indexed indirect args [${Array.from(args).join(', ')}]`);
    }
    let maxAbsLocalX = 0;
    for (let vertex = 0; vertex < deformer.vertexCount; vertex += 1) {
      const x = packed[vertex * 4]!;
      const y = packed[vertex * 4 + 1]!;
      const z = packed[vertex * 4 + 2]!;
      maxAbsLocalX = Math.max(maxAbsLocalX, Math.abs(x));
      const world = transformWorld(input.meshWorldMatrix, x, y, z);
      for (let axis = 0; axis < 3; axis += 1) {
        if (!Number.isFinite(world[axis]) || !inside(world[axis], bounds.min[axis]!, bounds.max[axis]!)) {
          throw new Error(
            `${input.label}: GPU vertex ${vertex} world component ${axis}=${world[axis]} outside [${bounds.min[axis]}, ${bounds.max[axis]}]`,
          );
        }
      }
    }
    if (input.checkCancellationMagnitude && !(maxAbsLocalX > 0 && maxAbsLocalX < 1000)) {
      throw new Error(`${input.label}: opposite large translations did not exercise finite cancellation (max |x|=${maxAbsLocalX})`);
    }
    return `${input.label}: ${deformer.vertexCount} GPU positions within world AABB; indirect indexCount=${args[0]}`;
  } finally {
    for (const buffer of readbacks) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    deformer.dispose();
  }
}

export async function runViewerSkinningBoundsGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  try {
    const results: string[] = [];
    for (const input of makeCases()) results.push(await runCase(device, input));
    return 'PASS: helper bounds contain actual GPU-deformed world positions for small/large geometry, negative/nonuniform scales, tiny positive weights, and an extreme opposite-translation cancellation case. No readback was used by the bounds helper.\n' + results.join('\n');
  } finally {
    device.destroy();
  }
}
