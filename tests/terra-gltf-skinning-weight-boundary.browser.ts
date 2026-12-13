import { skinVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-cpu-skinning.ts';
import { createGltfGpuSkinningDeformer, GltfGpuSkinningError } from '../src/terra/gltf/animation/gltf-skinning-gpu.ts';
import {
  createGltfIndirectSkinningDeformer,
  GltfIndirectSkinningError,
  type GltfIndirectSkinningSource,
} from '../src/terra/gltf/animation/gltf-skinning-indirect.ts';

const NEAR_WEIGHTS = [0.5, 0.5000001192092896, 0, 0] as const;
const BIG_X = 8388608;

function source(): GltfIndirectSkinningSource {
  return {
    positions: new Float32Array([
      BIG_X, 0, 0,
      BIG_X, 1, 0,
      BIG_X, 0, 1,
    ]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    jointIndices0: new Uint32Array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
    weights0: new Float32Array([...NEAR_WEIGHTS, ...NEAR_WEIGHTS, ...NEAR_WEIGHTS]),
    indices: new Uint16Array([0, 1, 2]),
    jointCount: 2,
  };
}

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function fixture(input: GltfIndirectSkinningSource) {
  const joints = new Uint8Array(input.jointIndices0);
  const arrays: ArrayBufferView[] = [input.positions, input.normals, joints, input.weights0];
  const componentTypes = [5126, 5126, 5121, 5126];
  const types = ['VEC3', 'VEC3', 'VEC4', 'VEC4'];
  const bufferViews: Array<Record<string, number>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let byteLength = 0;
  for (let i = 0; i < arrays.length; i += 1) {
    const array = arrays[i]!;
    bufferViews.push({ buffer: 0, byteOffset: byteLength, byteLength: array.byteLength });
    accessors.push({
      bufferView: i,
      componentType: componentTypes[i],
      count: input.positions.length / 3,
      type: types[i],
    });
    byteLength += array.byteLength;
  }
  const binary = new Uint8Array(byteLength);
  let offset = 0;
  for (const array of arrays) {
    binary.set(new Uint8Array(array.buffer as ArrayBuffer, array.byteOffset, array.byteLength), offset);
    offset += array.byteLength;
  }
  return {
    document: { buffers: [{ byteLength }], bufferViews, accessors },
    binary,
    accessors: { position: 0, normal: 1, joints0: 2, weights0: 3 },
  };
}

function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, epsilon = 2e-4): void {
  if (actual.length !== expected.length) throw new Error(label + ': length mismatch');
  for (let i = 0; i < actual.length; i += 1) {
    if (!Number.isFinite(actual[i]) || Math.abs(actual[i]! - expected[i]!) > epsilon) {
      throw new Error(label + ' mismatch at ' + i + ': GPU=' + actual[i] + ' CPU=' + expected[i]);
    }
  }
}

function unpackVec4(values: Float32Array): Float32Array {
  const xyz = new Float32Array(values.length / 4 * 3);
  for (let vertex = 0; vertex < values.length / 4; vertex += 1) {
    xyz[vertex * 3] = values[vertex * 4]!;
    xyz[vertex * 3 + 1] = values[vertex * 4 + 1]!;
    xyz[vertex * 3 + 2] = values[vertex * 4 + 2]!;
  }
  return xyz;
}

function assertRejected<T extends Error>(
  operation: () => Promise<unknown>,
  ErrorType: new (...args: never[]) => T,
  label: string,
): Promise<void> {
  return operation().then(
    () => { throw new Error(label + ' unexpectedly accepted an invalid weight sum'); },
    (error: unknown) => {
      if (!(error instanceof ErrorType)) throw error;
    },
  );
}

export async function runSkinningWeightBoundaryBrowserTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const input = source();
  const cpuFixture = fixture(input);
  const matrices = new Float32Array([...identity(), ...identity()]);
  const expected = skinVertexAttributesCpu(
    cpuFixture.document,
    [cpuFixture.binary],
    cpuFixture.accessors,
    matrices,
  );
  const invalidWeights = new Float32Array(input.weights0);
  invalidWeights[0] = 0.5000029802322388;
  invalidWeights[1] = 0.5;
  const invalidSource = { ...input, weights0: invalidWeights };

  let strict: Awaited<ReturnType<typeof createGltfGpuSkinningDeformer>> | undefined;
  let indirect: Awaited<ReturnType<typeof createGltfIndirectSkinningDeformer>> | undefined;
  const readbacks: GPUBuffer[] = [];
  try {
    await assertRejected(
      () => createGltfGpuSkinningDeformer(device, invalidSource),
      GltfGpuSkinningError,
      'GPU-only source validation',
    );
    await assertRejected(
      () => createGltfIndirectSkinningDeformer(device, invalidSource),
      GltfIndirectSkinningError,
      'indirect source validation',
    );

    strict = await createGltfGpuSkinningDeformer(device, input);
    const strictPositionReadback = device.createBuffer({
      label: 'weight-boundary strict position readback',
      size: input.positions.length / 3 * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const strictStatusReadback = device.createBuffer({
      label: 'weight-boundary strict status readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.push(strictPositionReadback, strictStatusReadback);
    strict.updatePose(matrices);
    const strictEncoder = device.createCommandEncoder({ label: 'near-unit strict GPU skinning readback' });
    strict.encode(strictEncoder);
    strictEncoder.copyBufferToBuffer(strict.positionsBuffer, 0, strictPositionReadback, 0, input.positions.length / 3 * 16);
    strict.copyValidationStatus(strictEncoder, strictStatusReadback);
    device.queue.submit([strictEncoder.finish()]);
    await Promise.all([
      strictPositionReadback.mapAsync(GPUMapMode.READ),
      strictStatusReadback.mapAsync(GPUMapMode.READ),
    ]);
    const strictStatus = new Uint32Array(strictStatusReadback.getMappedRange().slice(0))[0]!;
    const strictPositions = unpackVec4(new Float32Array(strictPositionReadback.getMappedRange().slice(0)));
    strictPositionReadback.unmap();
    strictStatusReadback.unmap();
    if (strictStatus !== 0) throw new Error('GPU-only near-unit weights set status=' + strictStatus);
    compare(strictPositions, expected.positions, 'GPU-only near-unit weights');
    if (strictPositions[0] !== BIG_X) {
      throw new Error('GPU-only output did not preserve exact large x coordinate: ' + strictPositions[0]);
    }

    indirect = await createGltfIndirectSkinningDeformer(device, input);
    const indirectPositionReadback = device.createBuffer({
      label: 'weight-boundary indirect position readback',
      size: input.positions.length / 3 * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const indirectStatusReadback = device.createBuffer({
      label: 'weight-boundary indirect status readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const indirectArgsReadback = device.createBuffer({
      label: 'weight-boundary indirect args readback',
      size: 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.push(indirectPositionReadback, indirectStatusReadback, indirectArgsReadback);

    const validEncoder = device.createCommandEncoder({ label: 'near-unit indirect GPU skinning readback' });
    indirect.updatePose(matrices);
    indirect.encodeFrame(validEncoder);
    validEncoder.copyBufferToBuffer(indirect.positionsBuffer, 0, indirectPositionReadback, 0, input.positions.length / 3 * 16);
    indirect.copyValidationStatus(validEncoder, indirectStatusReadback);
    validEncoder.copyBufferToBuffer(indirect.drawIndirectBuffer, 0, indirectArgsReadback, 0, 20);
    device.queue.submit([validEncoder.finish()]);
    await Promise.all([
      indirectPositionReadback.mapAsync(GPUMapMode.READ),
      indirectStatusReadback.mapAsync(GPUMapMode.READ),
      indirectArgsReadback.mapAsync(GPUMapMode.READ),
    ]);
    const validStatus = new Uint32Array(indirectStatusReadback.getMappedRange().slice(0))[0]!;
    const validPositions = unpackVec4(new Float32Array(indirectPositionReadback.getMappedRange().slice(0)));
    const validArgs = new Uint32Array(indirectArgsReadback.getMappedRange().slice(0));
    indirectPositionReadback.unmap();
    indirectStatusReadback.unmap();
    indirectArgsReadback.unmap();
    if (validStatus !== 0 || validArgs[0] !== 3 || validArgs[1] !== 1) {
      throw new Error('indirect near-unit frame failed: status=' + validStatus + ', args=' + Array.from(validArgs));
    }
    compare(validPositions, expected.positions, 'indirect near-unit weights');
    if (validPositions[0] !== BIG_X) {
      throw new Error('indirect output did not preserve exact large x coordinate: ' + validPositions[0]);
    }

    const reflected = new Float32Array([...identity(), ...identity()]);
    reflected[16] = -1;
    const badEncoder = device.createCommandEncoder({ label: 'invalid blended transform must suppress indirect draw' });
    indirect.updatePose(reflected);
    indirect.encodeFrame(badEncoder);
    badEncoder.copyBufferToBuffer(indirect.drawIndirectBuffer, 0, indirectArgsReadback, 0, 20);
    indirect.copyValidationStatus(badEncoder, indirectStatusReadback);
    device.queue.submit([badEncoder.finish()]);
    await Promise.all([
      indirectArgsReadback.mapAsync(GPUMapMode.READ),
      indirectStatusReadback.mapAsync(GPUMapMode.READ),
    ]);
    const badArgs = new Uint32Array(indirectArgsReadback.getMappedRange().slice(0));
    const badStatus = new Uint32Array(indirectStatusReadback.getMappedRange().slice(0))[0]!;
    indirectArgsReadback.unmap();
    indirectStatusReadback.unmap();
    if (badStatus === 0 || badArgs[0] !== 0 || badArgs[1] !== 0) {
      throw new Error('indirect transform failure was not suppressed: status=' + badStatus + ', args=' + Array.from(badArgs));
    }

    return 'PASS: real GPU-only and indirect positions matched CPU for near-unit Float32 weights at x=8388608; invalid weight sums were rejected before dispatch; invalid indirect transform set status and zeroed draw args.';
  } finally {
    for (const buffer of readbacks) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    strict?.dispose();
    indirect?.dispose();
    device.destroy();
  }
}
