import {
  createGltfGpuMorphDeformer,
  prepareGltfGpuMorphSource,
  type GltfGpuMorphDeformer,
  type GltfGpuMorphSource,
  type GltfGpuMorphLimits,
} from './gltf-morph-gpu.ts';
import { estimateGltfGpuMorphInstanceBufferBytes } from './gltf-morph-instance.ts';
import {
  createGltfGpuMorphTangentDeformer,
  estimateGltfMorphTangentGpuBufferBytes,
  prepareGltfMorphTangentSource,
  type GltfGpuMorphTangentDeformer,
  type GltfMorphTangentSource,
  type GltfMorphTangentSourceSnapshot,
} from './gltf-morph-tangent.ts';
import {
  createGltfGpuTangentFrameOrthogonalizer,
  type GltfGpuTangentFrameOrthogonalizer,
} from '../gltf-tangent-frame.ts';
import {
  createGltfGpuMorphPntFailClosedGate,
  type GltfGpuMorphPntFailClosedGate,
  type GltfGpuMorphPntPassSetup,
} from './gltf-morph-pnt-fail-closed.ts';

const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;
const GATE_BYTES_WITH_FRAME = 48;

export class GltfGpuMorphPntOrthogonalizedInstanceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuMorphPntOrthogonalizedInstanceError';
  }
}

export interface GltfGpuMorphPntOrthogonalizedInstanceOptions {
  readonly drawArgs: {
    readonly indexCount: number;
    readonly firstIndex?: number;
    readonly baseVertex?: number;
    readonly firstInstance?: number;
  };
  /** Aggregate fixed GPU buffer cap for all morph, frame and gate allocations. */
  readonly maxInstanceGpuBytes?: number;
  readonly maxVertices?: number;
  readonly maxTargets?: number;
}

export interface GltfGpuMorphPntOrthogonalizedDrawBuffers {
  readonly positions: GPUBuffer;
  readonly normals: GPUBuffer;
  /** Gram–Schmidt output, packed float32x4 with preserved handedness. */
  readonly tangents: GPUBuffer;
}

export interface GltfGpuMorphPntOrthogonalizedInstance {
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly drawBuffers: GltfGpuMorphPntOrthogonalizedDrawBuffers;
  /** Read-only by contract; available for setup-only diagnostic copy, not for caller writes. */
  readonly indirectArgsBuffer: GPUBuffer;
  /** One private weight snapshot drives P/N and T morphs, orthogonalization, gate and indexed indirect draw. */
  submitFrame(
    weights: ArrayLike<number>,
    renderPass: GPURenderPassDescriptor,
    setupDrawState: (
      pass: GltfGpuMorphPntPassSetup,
      buffers: GltfGpuMorphPntOrthogonalizedDrawBuffers,
    ) => void,
  ): void;
  /** Idempotently dispose all helper-owned resources. Caller still owns source geometry and material buffers. */
  dispose(): void;
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isSafeInteger(resolved) || resolved < 1) {
    throw new GltfGpuMorphPntOrthogonalizedInstanceError(label + ' must be a positive safe integer');
  }
  return resolved;
}

function copyWeights(weights: ArrayLike<number>, targetCount: number): Float32Array {
  if (weights === null || typeof weights !== 'object') {
    throw new GltfGpuMorphPntOrthogonalizedInstanceError('weights must be an array-like object');
  }
  const length = weights.length;
  if (!Number.isSafeInteger(length) || length !== targetCount) {
    throw new GltfGpuMorphPntOrthogonalizedInstanceError('weights length must equal target count ' + targetCount);
  }
  const result = new Float32Array(targetCount);
  for (let i = 0; i < targetCount; i += 1) {
    const value = weights[i]!;
    const f32 = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(f32)) {
      throw new GltfGpuMorphPntOrthogonalizedInstanceError('weight ' + i + ' must be a finite Float32 value');
    }
    result[i] = f32;
  }
  return result;
}

function deviceLimits(device: GPUDevice): GltfGpuMorphLimits {
  return {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  };
}

/**
 * Standalone per-primitive P/N/T morph + tangent-frame stack. This is not
 * viewer integration and does not combine with skinning. It bounds aggregate
 * fixed GPU buffers before allocation; CPU snapshots, caller-owned buffers,
 * transient copies and driver overhead are outside this estimate.
 *
 * Each submit queues both weight writes before one encoder submission. The
 * encoder then runs P/N morph, T morph, Gram–Schmidt, status gate and indirect
 * draw in order. Any producer/frame status suppresses the entire draw. The
 * callback must record synchronously and must not finish/submit the encoder.
 * Output buffers are reused on the next submit.
 */
export async function createGltfGpuMorphPntOrthogonalizedInstance(
  device: GPUDevice,
  positionNormalSource: GltfGpuMorphSource,
  tangentSource: GltfMorphTangentSource,
  options: GltfGpuMorphPntOrthogonalizedInstanceOptions,
): Promise<GltfGpuMorphPntOrthogonalizedInstance> {
  if (!device || typeof device !== 'object') throw new GltfGpuMorphPntOrthogonalizedInstanceError('device must be a GPUDevice');
  if (!options || typeof options !== 'object') throw new GltfGpuMorphPntOrthogonalizedInstanceError('options must be an object');
  const maxInstanceGpuBytes = positiveLimit(options.maxInstanceGpuBytes, DEFAULT_MAX_GPU_BYTES, 'maxInstanceGpuBytes');
  const maxVertices = positiveLimit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxTargets = positiveLimit(options.maxTargets, DEFAULT_MAX_TARGETS, 'maxTargets');
  if (device.limits.maxStorageBuffersPerShaderStage < 4) {
    throw new GltfGpuMorphPntOrthogonalizedInstanceError('device requires four storage buffers per compute stage');
  }

  const limits = deviceLimits(device);
  const pnSnapshot = prepareGltfGpuMorphSource(positionNormalSource, limits);
  const tangentSnapshot: GltfMorphTangentSourceSnapshot = prepareGltfMorphTangentSource(
    tangentSource,
    { maxVertices, maxTargets, maxGpuBufferBytes: maxInstanceGpuBytes },
  );
  if (pnSnapshot.vertexCount > maxVertices || pnSnapshot.vertexCount !== tangentSnapshot.vertexCount) {
    throw new GltfGpuMorphPntOrthogonalizedInstanceError('P/N and T vertex counts must match and stay within maxVertices');
  }
  if (pnSnapshot.targetCount > maxTargets || pnSnapshot.targetCount !== tangentSnapshot.targetCount) {
    throw new GltfGpuMorphPntOrthogonalizedInstanceError('P/N and T target counts must match and stay within maxTargets');
  }

  const pnBytes = estimateGltfGpuMorphInstanceBufferBytes(pnSnapshot.vertexCount, pnSnapshot.targetCount);
  const tangentBytes = estimateGltfMorphTangentGpuBufferBytes(tangentSnapshot.vertexCount, tangentSnapshot.targetCount);
  const frameBytes = pnSnapshot.vertexCount * 16 + 20;
  const aggregateBytes = pnBytes + tangentBytes + frameBytes + GATE_BYTES_WITH_FRAME;
  if (![pnBytes, tangentBytes, frameBytes, aggregateBytes].every(Number.isSafeInteger) ||
      aggregateBytes > maxInstanceGpuBytes) {
    throw new GltfGpuMorphPntOrthogonalizedInstanceError(
      'aggregate P/N/T/frame/gate GPU buffers (' + aggregateBytes +
        ' bytes) exceed maxInstanceGpuBytes (' + maxInstanceGpuBytes + ')',
    );
  }

  let positionNormal: GltfGpuMorphDeformer | undefined;
  let tangent: GltfGpuMorphTangentDeformer | undefined;
  let tangentFrame: GltfGpuTangentFrameOrthogonalizer | undefined;
  let gate: GltfGpuMorphPntFailClosedGate | undefined;
  try {
    positionNormal = await createGltfGpuMorphDeformer(device, pnSnapshot);
    tangent = await createGltfGpuMorphTangentDeformer(device, tangentSnapshot, {
      maxVertices,
      maxTargets,
      maxGpuBufferBytes: Math.min(maxInstanceGpuBytes, tangentBytes),
    });
    tangentFrame = await createGltfGpuTangentFrameOrthogonalizer(
      device,
      positionNormal.normalsBuffer,
      tangent.tangentsBuffer,
      pnSnapshot.vertexCount,
      {
        maxVertices,
        maxGpuBufferBytes: frameBytes,
      },
    );
    gate = await createGltfGpuMorphPntFailClosedGate(device, positionNormal, tangent, {
      drawArgs: options.drawArgs,
      maxGateBufferBytes: GATE_BYTES_WITH_FRAME,
    }, tangentFrame);

    const drawBuffers = gate.drawBuffers;
    let submitting = false;
    let disposeRequested = false;
    let disposed = false;
    const disposeNow = (): void => {
      if (disposed) return;
      disposed = true;
      disposeRequested = false;
      gate?.dispose();
      tangentFrame?.dispose();
      tangent?.dispose();
      positionNormal?.dispose();
    };
    const assertActive = (): void => {
      if (disposed || disposeRequested) throw new GltfGpuMorphPntOrthogonalizedInstanceError('P/N/T frame instance is disposed');
      if (submitting) throw new GltfGpuMorphPntOrthogonalizedInstanceError('P/N/T frame submission is not reentrant');
    };
    return Object.freeze({
      vertexCount: pnSnapshot.vertexCount,
      targetCount: pnSnapshot.targetCount,
      drawBuffers,
      indirectArgsBuffer: gate.indirectArgsBuffer,
      submitFrame(
        weights: ArrayLike<number>,
        renderPass: GPURenderPassDescriptor,
        setupDrawState: (
          pass: GltfGpuMorphPntPassSetup,
          buffers: GltfGpuMorphPntOrthogonalizedDrawBuffers,
        ) => void,
      ): void {
        assertActive();
        submitting = true;
        try {
          const sharedWeights = copyWeights(weights, pnSnapshot.targetCount);
          gate!.submitFrame(sharedWeights, sharedWeights, renderPass, setupDrawState);
        } finally {
          submitting = false;
          if (disposeRequested) disposeNow();
        }
      },
      dispose(): void {
        if (disposed || disposeRequested) return;
        if (submitting) disposeRequested = true;
        else disposeNow();
      },
    });
  } catch (error) {
    gate?.dispose();
    tangentFrame?.dispose();
    tangent?.dispose();
    positionNormal?.dispose();
    if (error instanceof GltfGpuMorphPntOrthogonalizedInstanceError) throw error;
    throw new GltfGpuMorphPntOrthogonalizedInstanceError(error instanceof Error ? error.message : String(error));
  }
}
