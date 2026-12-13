import {
  createGltfGpuMorphDeformer,
  GltfGpuMorphError,
  prepareGltfGpuMorphSource,
  validateGltfGpuMorphWeights,
  type GltfGpuMorphDeformer,
} from './gltf-morph-gpu.ts';
import type { PreparedGltfGpuMorphPrimitive } from './gltf-morph-gltf-adapter.ts';
import type { PreparedGltfMorphWeightsChannel } from './gltf-morph-weights-animation.ts';

const DEFAULT_MAX_INSTANCE_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;

/** Optional policy limits for one live mesh-instance morph deformer. */
export interface GltfGpuMorphInstanceOptions {
  /** Aggregate GPU buffer allocation cap. Defaults to 64 MiB. */
  readonly maxInstanceGpuBytes?: number;
  /** Per-instance vertex cap. Defaults to 1,000,000. */
  readonly maxVertices?: number;
  /** Per-instance morph target cap. Defaults to 64. */
  readonly maxTargets?: number;
}

export interface GltfGpuMorphDrawBuffers {
  /** Borrowed instance-owned output. Do not destroy it; instance.dispose() owns cleanup. */
  readonly positions: GPUBuffer;
  /** Borrowed instance-owned output. Do not destroy it; instance.dispose() owns cleanup. */
  readonly normals: GPUBuffer;
}

/**
 * A single instance owns one deformer and serializes morph compute with an
 * optional draw in one command-buffer submission.
 */
export interface GltfGpuMorphInstance {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number | undefined;
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly drawBuffers: GltfGpuMorphDrawBuffers;
  /** Submit a compute pose and optional draw that consumes its output buffers. */
  submitFrame(weights: ArrayLike<number>, encodeDraw?: (encoder: GPUCommandEncoder, buffers: GltfGpuMorphDrawBuffers) => void): void;
  /** Sample a compatible weights channel and submit the resulting pose/draw. */
  submitAnimationFrame(
    channel: PreparedGltfMorphWeightsChannel,
    timeSeconds: number,
    encodeDraw?: (encoder: GPUCommandEncoder, buffers: GltfGpuMorphDrawBuffers) => void,
  ): Float32Array;
  /** Submit the primitive's original node/mesh weights again. */
  reset(encodeDraw?: (encoder: GPUCommandEncoder, buffers: GltfGpuMorphDrawBuffers) => void): void;
  /** Idempotently release this instance's GPU buffers. */
  dispose(): void;
}

/**
 * Exact aggregate size of the fixed deformer buffers:
 * base/output vec4 pairs, two packed target-delta buffers, weights, status and params.
 * This is a buffer allocation estimate, not a total device-memory estimate.
 */
export function estimateGltfGpuMorphInstanceBufferBytes(vertexCount: number, targetCount: number): number {
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > 0xffffffff) {
    throw new GltfGpuMorphError('vertexCount must be a positive u32 integer');
  }
  if (!Number.isSafeInteger(targetCount) || targetCount < 0 || targetCount > 0xffffffff) {
    throw new GltfGpuMorphError('targetCount must be a non-negative u32 integer');
  }
  const outputBytes = vertexCount * 16;
  const targetBytes = Math.max(16, targetCount * vertexCount * 16);
  const weightBytes = Math.max(16, targetCount * 4);
  const total = outputBytes * 4 + targetBytes * 2 + weightBytes + 20;
  if (![outputBytes, targetBytes, weightBytes, total].every(Number.isSafeInteger) || total > Number.MAX_SAFE_INTEGER) {
    throw new GltfGpuMorphError('aggregate morph instance buffer size exceeds safe integer range');
  }
  return total;
}

function observeDeviceLoss(
  lost: Promise<GPUDeviceLostInfo>,
  state: { lost: boolean },
): void {
  void lost.then(() => { state.lost = true; }, () => { state.lost = true; });
}

/**
 * Create a bounded per-node/mesh instance around the existing GPU deformer.
 * The factory validates the complete aggregate buffer budget before allocation,
 * uploads the prepared source once, and submits initial weights before returning.
 *
 * submitFrame owns queue submission: it writes one weight snapshot, encodes the
 * morph compute, invokes the optional draw encoder after compute in that same
 * command encoder, then submits once. Reentrant submissions fail fast. Disposal
 * requested from the draw callback is deferred until the submission finishes.
 * The draw callback must record synchronously and must not submit/finish the encoder.
 *
 * Caller still owns geometry/index/material resources and must dispose this
 * instance before destroying its device. Output buffers are owned and reused by
 * this instance; consume them in the provided draw callback or later queue work
 * before a subsequent frame overwrites them. No per-frame readback is performed.
 */
export async function createGltfGpuMorphInstance(
  device: GPUDevice,
  primitive: PreparedGltfGpuMorphPrimitive,
  options: GltfGpuMorphInstanceOptions = {},
): Promise<GltfGpuMorphInstance> {
  if (device === null || typeof device !== 'object') throw new GltfGpuMorphError('device must be a GPUDevice');
  if (primitive === null || typeof primitive !== 'object') throw new GltfGpuMorphError('prepared primitive must be an object');
  if (options === null || typeof options !== 'object') throw new GltfGpuMorphError('options must be an object');
  const maxInstanceGpuBytes = options.maxInstanceGpuBytes ?? DEFAULT_MAX_INSTANCE_GPU_BYTES;
  const maxVertices = options.maxVertices ?? DEFAULT_MAX_VERTICES;
  const maxTargets = options.maxTargets ?? DEFAULT_MAX_TARGETS;
  for (const [name, value] of [
    ['maxInstanceGpuBytes', maxInstanceGpuBytes],
    ['maxVertices', maxVertices],
    ['maxTargets', maxTargets],
  ] as const) {
    if (!Number.isSafeInteger(value) || value < (name === 'maxTargets' ? 0 : 1)) {
      throw new GltfGpuMorphError(name + ' must be a ' + (name === 'maxTargets' ? 'non-negative' : 'positive') + ' safe integer');
    }
  }

  const meshIndex = primitive.meshIndex;
  const primitiveIndex = primitive.primitiveIndex;
  const nodeIndex = primitive.nodeIndex;
  if (!Number.isSafeInteger(meshIndex) || meshIndex < 0 || !Number.isSafeInteger(primitiveIndex) || primitiveIndex < 0 ||
      (nodeIndex !== undefined && (!Number.isSafeInteger(nodeIndex) || nodeIndex < 0))) {
    throw new GltfGpuMorphError('prepared primitive indices must be non-negative safe integers');
  }
  const deviceLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  };
  const sourceSnapshot = prepareGltfGpuMorphSource(primitive.source, deviceLimits);
  const validated = sourceSnapshot;
  if (primitive.vertexCount !== validated.vertexCount || primitive.targetCount !== validated.targetCount) {
    throw new GltfGpuMorphError('prepared primitive counts do not match its source data');
  }
  if (validated.vertexCount > maxVertices) {
    throw new GltfGpuMorphError('vertex count exceeds maxVertices (' + maxVertices + ')');
  }
  if (validated.targetCount > maxTargets) {
    throw new GltfGpuMorphError('target count exceeds maxTargets (' + maxTargets + ')');
  }
  const aggregateBytes = estimateGltfGpuMorphInstanceBufferBytes(validated.vertexCount, validated.targetCount);
  if (aggregateBytes > maxInstanceGpuBytes) {
    throw new GltfGpuMorphError('morph instance buffers exceed maxInstanceGpuBytes (' + maxInstanceGpuBytes + ')');
  }
  const initialWeights = validateGltfGpuMorphWeights(primitive.initialWeights, validated.targetCount)
    .slice(0, validated.targetCount);
  const lifecycle = { disposed: false, lost: false };
  observeDeviceLoss(device.lost, lifecycle);
  await Promise.resolve();
  if (lifecycle.lost) throw new GltfGpuMorphError('GPU device is lost');

  const deformer: GltfGpuMorphDeformer = await createGltfGpuMorphDeformer(device, sourceSnapshot);
  try {
    if (lifecycle.lost) throw new GltfGpuMorphError('GPU device was lost while creating morph instance');
    const drawBuffers: GltfGpuMorphDrawBuffers = Object.freeze({
      positions: deformer.positionsBuffer,
      normals: deformer.normalsBuffer,
    });
    let submitting = false;
    let disposeRequested = false;
    const releaseDeformer = (): void => {
      if (lifecycle.disposed) return;
      lifecycle.disposed = true;
      disposeRequested = false;
      deformer.dispose();
    };
    const assertActive = (): void => {
      if (lifecycle.disposed || disposeRequested) throw new GltfGpuMorphError('morph instance has been disposed');
      if (lifecycle.lost) throw new GltfGpuMorphError('GPU device is lost');
      if (submitting) throw new GltfGpuMorphError('morph frame submission is not reentrant');
    };
    const submitFrame = (
      weights: ArrayLike<number>,
      encodeDraw?: (encoder: GPUCommandEncoder, buffers: GltfGpuMorphDrawBuffers) => void,
    ): void => {
      assertActive();
      submitting = true;
      try {
        const packed = validateGltfGpuMorphWeights(weights, validated.targetCount)
          .slice(0, validated.targetCount);
        const encoder = device.createCommandEncoder({ label: 'morph instance frame' });
        deformer.encode(encoder);
        encodeDraw?.(encoder, drawBuffers);
        deformer.updateWeights(packed);
        device.queue.submit([encoder.finish()]);
      } finally {
        submitting = false;
        if (disposeRequested) releaseDeformer();
      }
    };
    const instance: GltfGpuMorphInstance = {
      meshIndex,
      primitiveIndex,
      nodeIndex,
      vertexCount: validated.vertexCount,
      targetCount: validated.targetCount,
      drawBuffers,
      submitFrame,
      submitAnimationFrame(channel, timeSeconds, encodeDraw): Float32Array {
        assertActive();
        if (nodeIndex === undefined || channel.meshIndex !== meshIndex ||
            channel.nodeIndex !== nodeIndex || channel.targetCount !== validated.targetCount) {
          throw new GltfGpuMorphError('weights animation channel does not match this morph instance');
        }
        const weights = channel.sample(timeSeconds);
        submitFrame(weights, encodeDraw);
        return weights;
      },
      reset(encodeDraw): void {
        submitFrame(initialWeights, encodeDraw);
      },
      dispose(): void {
        if (lifecycle.disposed || disposeRequested) return;
        if (submitting) {
          disposeRequested = true;
          return;
        }
        releaseDeformer();
      },
    };
    submitFrame(initialWeights);
    return Object.freeze(instance);
  } catch (error) {
    deformer.dispose();
    if (error instanceof GltfGpuMorphError) throw error;
    throw new GltfGpuMorphError(error instanceof Error ? error.message : String(error));
  }
}
