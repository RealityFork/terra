import { createGltfGpuMorphDeformer, type GltfGpuMorphSource } from '../src/terra/gltf/animation/gltf-morph-gpu.ts';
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
const INVALID_W = new Float32Array(IDENTITY);
INVALID_W[15] = -1;
const FRAME_WEIGHTS = [0, 0.5, 1, 0.25, 0.75] as const;
const RESET_FRAME = 3;
const INVALID_CLIP_FRAME = 2;

const source: GltfGpuMorphSource = {
  positions: new Float32Array([
    -0.25, -0.25, 0,
     0.25, -0.25, 0,
     0, 0.25, 0,
  ]),
  normals: new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]),
  targets: [{
    positionDeltas: new Float32Array([
      0.2, 0, 0,
      0.2, 0, 0,
      0.2, 0, 0,
    ]),
  }],
};

function cpuMorphedPositions(weight: number): Float32Array {
  const result = new Float32Array(source.positions.length);
  for (let i = 0; i < result.length; i += 1) {
    result[i] = Math.fround(source.positions[i]! + source.targets[0]!.positionDeltas![i]! * weight);
  }
  return result;
}
function packVec3AsVec4(values: Float32Array): Float32Array {
  const packed = new Float32Array((values.length / 3) * 4);
  for (let vertex = 0; vertex < values.length / 3; vertex += 1) {
    packed[vertex * 4] = values[vertex * 3]!;
    packed[vertex * 4 + 1] = values[vertex * 3 + 1]!;
    packed[vertex * 4 + 2] = values[vertex * 3 + 2]!;
    packed[vertex * 4 + 3] = 1;
  }
  return packed;
}
function compare(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, tolerance = 3e-5): void {
  if (actual.length !== expected.length) throw new Error(label + ' length mismatch');
  for (let i = 0; i < actual.length; i += 1) {
    if (!Number.isFinite(actual[i]) || Math.abs(actual[i]! - expected[i]!) > tolerance) {
      throw new Error(label + ' component ' + i + ': GPU ' + actual[i] + ', CPU ' + expected[i]);
    }
  }
}

export async function runMorphMotionVectorSequenceGpuTest(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let morph: Awaited<ReturnType<typeof createGltfGpuMorphDeformer>> | undefined;
  let motion: Awaited<ReturnType<typeof createTerraMotionVectorGpuPass>> | undefined;
  const owned: GPUBuffer[] = [];
  try {
    morph = await createGltfGpuMorphDeformer(device, source);
    const vertexCount = morph.vertexCount;
    const frameBytes = vertexCount * 16;
    const history = device.createBuffer({
      label: 'morph motion previous deformed positions',
      size: frameBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const motionCapture = device.createBuffer({
      label: 'motion outputs for final batch readback',
      size: frameBytes * FRAME_WEIGHTS.length,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const positionCapture = device.createBuffer({
      label: 'morph outputs for final batch readback',
      size: frameBytes * FRAME_WEIGHTS.length,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const motionStage = device.createBuffer({
      label: 'motion final readback',
      size: frameBytes * FRAME_WEIGHTS.length,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const positionStage = device.createBuffer({
      label: 'morph final readback',
      size: frameBytes * FRAME_WEIGHTS.length,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    owned.push(history, motionCapture, positionCapture, motionStage, positionStage);
    motion = await createTerraMotionVectorGpuPass(device, morph.positionsBuffer, history, vertexCount, frameBytes);

    let previousCpu: Float32Array | undefined;
    const expectedFrames: Array<{ motion: Float32Array; positions: Float32Array }> = [];
    for (let frame = 0; frame < FRAME_WEIGHTS.length; frame += 1) {
      const weight = FRAME_WEIGHTS[frame]!;
      const currentCpu = cpuMorphedPositions(weight);

      // The morph pass owns the current GPU output; submitting it first makes
      // that output visible to the motion compute via same-queue ordering.
      morph.updateWeights([weight]);
      const morphEncoder = device.createCommandEncoder({ label: 'morph sequence frame ' + frame });
      morph.encode(morphEncoder);
      device.queue.submit([morphEncoder.finish()]);

      const currentProjection = frame === INVALID_CLIP_FRAME ? INVALID_W : IDENTITY;
      const hasHistory = frame !== 0 && frame !== RESET_FRAME;
      const previousProjection = frame === INVALID_CLIP_FRAME ? IDENTITY : IDENTITY;
      motion.submitFrame(currentProjection, hasHistory ? previousProjection : undefined);

      // Capture frame outputs and then update the previous-position buffer only
      // after motion has consumed it. This is the temporal history queue contract.
      const copy = device.createCommandEncoder({ label: 'morph-motion history update ' + frame });
      copy.copyBufferToBuffer(motion.outputBuffer, 0, motionCapture, frame * frameBytes, frameBytes);
      copy.copyBufferToBuffer(morph.positionsBuffer, 0, positionCapture, frame * frameBytes, frameBytes);
      copy.copyBufferToBuffer(morph.positionsBuffer, 0, history, 0, frameBytes);
      device.queue.submit([copy.finish()]);

      const previousForOracle = hasHistory ? previousCpu : undefined;
      const expectedMotion = computeTerraMotionVectorsCpu(
        packVec3AsVec4(currentCpu),
        currentProjection,
        previousForOracle ? packVec3AsVec4(previousForOracle) : undefined,
        hasHistory ? previousProjection : undefined,
      );
      // Keep CPU state in lockstep with the GPU buffer, including after invalid
      // clip and explicit no-history reset frames.
      expectedFrames.push({ motion: expectedMotion.values, positions: packVec3AsVec4(currentCpu) });
      previousCpu = currentCpu;
    }

    await device.queue.onSubmittedWorkDone();
    const finalReadback = device.createCommandEncoder({ label: 'single final morph-motion readback' });
    finalReadback.copyBufferToBuffer(motionCapture, 0, motionStage, 0, motionCapture.size);
    finalReadback.copyBufferToBuffer(positionCapture, 0, positionStage, 0, positionCapture.size);
    device.queue.submit([finalReadback.finish()]);
    await Promise.all([
      motionStage.mapAsync(GPUMapMode.READ),
      positionStage.mapAsync(GPUMapMode.READ),
    ]);
    try {
      const motionValues = new Float32Array(motionStage.getMappedRange().slice(0));
      const positionValues = new Float32Array(positionStage.getMappedRange().slice(0));
      for (let frame = 0; frame < FRAME_WEIGHTS.length; frame += 1) {
        const offset = frame * frameBytes;
        const actualMotion = motionValues.subarray(offset / 4, (offset + frameBytes) / 4);
        const actualPositions = positionValues.subarray(offset / 4, (offset + frameBytes) / 4);
        compare(actualMotion, expectedFrames[frame]!.motion, 'frame ' + frame + ' motion');
        compare(actualPositions, expectedFrames[frame]!.positions, 'frame ' + frame + ' morphed positions');
      }
      if (expectedFrames[0]!.motion[2] !== 0 || expectedFrames[RESET_FRAME]!.motion[2] !== 0) {
        throw new Error('first/reset frame must have invalid history flags');
      }
      if (expectedFrames[INVALID_CLIP_FRAME]!.motion.some((value) => value !== 0)) {
        throw new Error('invalid clip frame must fail open to zero motion');
      }
      if (expectedFrames[1]!.motion[2] !== 1 || expectedFrames[4]!.motion[2] !== 1) {
        throw new Error('valid frames before/after reset must carry history');
      }
    } finally {
      motionStage.unmap();
      positionStage.unmap();
    }
    return 'PASS: sequential morph GPU outputs feed motion-vector compute; five-frame capture matches CPU positions and velocities, including first-frame/reset invalidation, clip failure, and recovery. Only one final batched readback was used.';
  } finally {
    motion?.dispose();
    morph?.dispose();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* best effort */ } }
    device.destroy();
  }
}

