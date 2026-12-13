import {
  createGltfGpuMorphTangentDeformer,
  morphGltfTangentsCpu,
  type GltfMorphTangentSource,
} from '../src/terra/gltf/animation/gltf-morph-tangent.ts';

const source: GltfMorphTangentSource = {
  tangents: new Float32Array([
    1, 0, 0, 1,
    0, 1, 0, -1,
    0, 0, 1, 1,
  ]),
  targets: [
    new Float32Array([
      -1, 1, 0,
      1, 0, 1,
      -1, 0, 0,
    ]),
    new Float32Array([
      0, -1, 0,
      0, 0, -1,
      0, 0, 0,
    ]),
  ],
};

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function computeAndRead(
  device: GPUDevice,
  weights: readonly number[],
  deformer: Awaited<ReturnType<typeof createGltfGpuMorphTangentDeformer>>,
  outputReadback: GPUBuffer,
  statusReadback: GPUBuffer,
): Promise<{ readonly tangents: Float32Array; readonly status: number }> {
  deformer.updateWeights(weights);
  const encoder = device.createCommandEncoder({ label: 'TANGENT morph test frame' });
  deformer.encode(encoder);
  deformer.copyStatus(encoder, statusReadback);
  encoder.copyBufferToBuffer(deformer.tangentsBuffer, 0, outputReadback, 0, deformer.vertexCount * 16);
  device.queue.submit([encoder.finish()]);
  await Promise.all([
    outputReadback.mapAsync(GPUMapMode.READ),
    statusReadback.mapAsync(GPUMapMode.READ),
  ]);
  try {
    const tangents = new Float32Array(outputReadback.getMappedRange().slice(0));
    const status = new Uint32Array(statusReadback.getMappedRange().slice(0))[0]!;
    return { tangents, status };
  } finally {
    outputReadback.unmap();
    statusReadback.unmap();
  }
}

function compare(actual: Float32Array, expected: Float32Array, label: string): void {
  assert(actual.length === expected.length, label + ' length mismatch');
  for (let index = 0; index < actual.length; index += 1) {
    if (Math.abs(actual[index]! - expected[index]!) > 2e-5) {
      throw new Error(label + ' component ' + index + ': expected ' + expected[index] + ', got ' + actual[index]);
    }
  }
  for (let vertex = 0; vertex < actual.length / 4; vertex += 1) {
    const offset = vertex * 4;
    const length = Math.hypot(actual[offset]!, actual[offset + 1]!, actual[offset + 2]!);
    assert(Math.abs(length - 1) <= 2e-5, label + ' tangent xyz is not normalized at vertex ' + vertex);
    assert(actual[offset + 3] === source.tangents[offset + 3], label + ' changed handedness at vertex ' + vertex);
  }
}

export async function runGltfMorphTangentGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let deformer: Awaited<ReturnType<typeof createGltfGpuMorphTangentDeformer>> | undefined;
  const readbacks: GPUBuffer[] = [];
  try {
    deformer = await createGltfGpuMorphTangentDeformer(device, source);
    const outputReadback = device.createBuffer({
      label: 'TANGENT output setup readback',
      size: source.tangents.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const statusReadback = device.createBuffer({
      label: 'TANGENT status setup readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.push(outputReadback, statusReadback);

    const poses = [[0.5, 0.5], [1, 0]] as const;
    for (const [poseIndex, weights] of poses.entries()) {
      const frame = await computeAndRead(device, weights, deformer, outputReadback, statusReadback);
      assert(frame.status === 0, 'valid pose ' + poseIndex + ' unexpectedly set status ' + frame.status);
      compare(frame.tangents, morphGltfTangentsCpu(source, weights).tangents, 'pose ' + poseIndex);
    }

    const collapsed = await computeAndRead(device, [1, 1], deformer, outputReadback, statusReadback);
    assert(collapsed.status !== 0, 'zero resulting tangent did not set GPU status');
    assert(collapsed.tangents[0] === 0 && collapsed.tangents[1] === 0 && collapsed.tangents[2] === 0,
      'invalid tangent did not write safe zero xyz');
    assert(collapsed.tangents[3] === 1, 'invalid tangent did not preserve base handedness');

    const recovered = await computeAndRead(device, [0, 0], deformer, outputReadback, statusReadback);
    assert(recovered.status === 0, 'later valid pose did not clear status');
    compare(recovered.tangents, morphGltfTangentsCpu(source, [0, 0]).tangents, 'recovered pose');

    return 'PASS: two weighted tangent poses match CPU, xyz is normalized, tangent.w handedness is preserved, zero tangent sets GPU status with safe output, and a later pose recovers. Readbacks occur only in this setup fixture.';
  } finally {
    deformer?.dispose();
    for (const buffer of readbacks) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    device.destroy();
  }
}
