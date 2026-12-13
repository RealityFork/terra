import {
  createGltfGpuMorphDeformer,
  GltfGpuMorphError,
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
  createGltfGpuMorphPntFailClosedGate,
  type GltfGpuMorphPntFailClosedGate,
  type GltfGpuMorphPntPassSetup,
} from './gltf-morph-pnt-fail-closed.ts';

const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;
const GATE_BUFFER_BYTES = 44;

export interface GltfGpuMorphPntInstanceOptions {
  readonly drawArgs: {
    readonly indexCount: number;
    readonly firstIndex?: number;
    readonly baseVertex?: number;
    readonly firstInstance?: number;
  };
  /** Aggregate fixed GPU buffer cap for P/N + T deformers and the 44-byte gate. */
  readonly maxInstanceGpuBytes?: number;
  readonly maxVertices?: number;
  readonly maxTargets?: number;
}

export interface GltfGpuMorphPntInstanceDrawBuffers {
  /** Borrowed, instance-owned output; packed float32x4. */
  readonly positions: GPUBuffer;
  /** Borrowed, instance-owned output; packed float32x4. */
  readonly normals: GPUBuffer;
  /** Borrowed, instance-owned output; packed float32x4 including handedness W. */
  readonly tangents: GPUBuffer;
}

export interface GltfGpuMorphPntInstance {
  readonly vertexCount: number;
  readonly targetCount: number;
  /** Outputs are owned by this instance and overwritten by each subsequent submission. */
  readonly drawBuffers: GltfGpuMorphPntInstanceDrawBuffers;
  /** Submit one shared per-instance weight vector and one same-frame fail-closed draw. */
  submitFrame(
    weights: ArrayLike<number>,
    renderPass: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphPntInstanceDrawBuffers) => void,
  ): void;
  /** Idempotently destroy gate and both deformers. Call before destroying device, including after loss. */
  dispose(): void;
}

export class GltfGpuMorphPntInstanceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuMorphPntInstanceError';
  }
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) {
    throw new GltfGpuMorphPntInstanceError(label + ' must be a positive safe integer');
  }
  return result;
}

function copyWeights(weights: ArrayLike<number>, targetCount: number): Float32Array {
  if (weights === null || typeof weights !== 'object') {
    throw new GltfGpuMorphPntInstanceError('weights must be an array-like object');
  }
  const length = weights.length;
  if (!Number.isSafeInteger(length) || length !== targetCount) {
    throw new GltfGpuMorphPntInstanceError('weights length must equal target count ' + targetCount);
  }
  const copy = new Float32Array(targetCount);
  for (let index = 0; index < targetCount; index += 1) {
    const value = weights[index]!;
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new GltfGpuMorphPntInstanceError('weight ' + index + ' must be a finite Float32 value');
    }
    copy[index] = rounded;
  }
  return copy;
}

function deviceLimits(device: GPUDevice): GltfGpuMorphLimits {
  return {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  };
}

/**
 * Create one owned per-primitive P/N/T stack. Both deformers receive the same
 * private weight snapshot. The aggregate cap covers exact fixed buffer
 * allocations only; it excludes source snapshots, caller geometry/material,
 * CPU temporaries and driver overhead. Morph+skin and tangent-frame
 * re-orthogonalization remain unsupported.
 */
export async function createGltfGpuMorphPntInstance(
  device: GPUDevice,
  positionNormalSource: GltfGpuMorphSource,
  tangentSource: GltfMorphTangentSource,
  options: GltfGpuMorphPntInstanceOptions,
): Promise<GltfGpuMorphPntInstance> {
  if (!device || typeof device !== 'object') throw new GltfGpuMorphPntInstanceError('device must be a GPUDevice');
  if (!options || typeof options !== 'object') throw new GltfGpuMorphPntInstanceError('options must be an object');
  const maxInstanceGpuBytes = positiveLimit(options.maxInstanceGpuBytes, DEFAULT_MAX_GPU_BYTES, 'maxInstanceGpuBytes');
  const maxVertices = positiveLimit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxTargets = positiveLimit(options.maxTargets, DEFAULT_MAX_TARGETS, 'maxTargets');
  const pnSnapshot = prepareGltfGpuMorphSource(positionNormalSource, deviceLimits(device));
  const tangentSnapshot: GltfMorphTangentSourceSnapshot = prepareGltfMorphTangentSource(
    tangentSource,
    { maxVertices, maxTargets, maxGpuBufferBytes: maxInstanceGpuBytes },
  );
  if (pnSnapshot.vertexCount > maxVertices || tangentSnapshot.vertexCount > maxVertices) {
    throw new GltfGpuMorphPntInstanceError('vertex count exceeds maxVertices (' + maxVertices + ')');
  }
  if (pnSnapshot.targetCount > maxTargets || tangentSnapshot.targetCount > maxTargets) {
    throw new GltfGpuMorphPntInstanceError('target count exceeds maxTargets (' + maxTargets + ')');
  }
  if (pnSnapshot.vertexCount !== tangentSnapshot.vertexCount) {
    throw new GltfGpuMorphPntInstanceError('POSITION/NORMAL and TANGENT vertex counts must match');
  }
  if (pnSnapshot.targetCount !== tangentSnapshot.targetCount) {
    throw new GltfGpuMorphPntInstanceError('POSITION/NORMAL and TANGENT target counts must match for shared weights');
  }
  const pnBytes = estimateGltfGpuMorphInstanceBufferBytes(pnSnapshot.vertexCount, pnSnapshot.targetCount);
  const tangentBytes = estimateGltfMorphTangentGpuBufferBytes(tangentSnapshot.vertexCount, tangentSnapshot.targetCount);
  const aggregateBytes = pnBytes + tangentBytes + GATE_BUFFER_BYTES;
  if (!Number.isSafeInteger(aggregateBytes) || aggregateBytes > maxInstanceGpuBytes) {
    throw new GltfGpuMorphPntInstanceError(
      'aggregate P/N/T GPU buffers (' + aggregateBytes + ' bytes) exceed maxInstanceGpuBytes (' + maxInstanceGpuBytes + ')',
    );
  }

  let positionNormal: GltfGpuMorphDeformer | undefined;
  let tangent: GltfGpuMorphTangentDeformer | undefined;
  let gate: GltfGpuMorphPntFailClosedGate | undefined;
  try {
    positionNormal = await createGltfGpuMorphDeformer(device, pnSnapshot);
    tangent = await createGltfGpuMorphTangentDeformer(device, tangentSnapshot, {
      maxVertices,
      maxTargets,
      maxGpuBufferBytes: maxInstanceGpuBytes,
    });
    gate = await createGltfGpuMorphPntFailClosedGate(device, positionNormal, tangent, {
      drawArgs: options.drawArgs,
      maxGateBufferBytes: GATE_BUFFER_BYTES,
    });
    const drawBuffers = Object.freeze({
      positions: positionNormal.positionsBuffer,
      normals: positionNormal.normalsBuffer,
      tangents: tangent.tangentsBuffer,
    });
    let submitting = false;
    let disposeRequested = false;
    let disposed = false;
    const disposeNow = (): void => {
      if (disposed) return;
      disposed = true;
      disposeRequested = false;
      gate?.dispose();
      tangent?.dispose();
      positionNormal?.dispose();
    };
    const assertActive = (): void => {
      if (disposed || disposeRequested) throw new GltfGpuMorphPntInstanceError('P/N/T instance is disposed');
      if (submitting) throw new GltfGpuMorphPntInstanceError('P/N/T frame submission is not reentrant');
    };
    return Object.freeze({
      vertexCount: pnSnapshot.vertexCount,
      targetCount: pnSnapshot.targetCount,
      drawBuffers,
      submitFrame(
        weights: ArrayLike<number>,
        renderPass: GPURenderPassDescriptor,
        setupDrawState: (
          pass: GltfGpuMorphPntPassSetup,
          buffers: GltfGpuMorphPntInstanceDrawBuffers,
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
    tangent?.dispose();
    positionNormal?.dispose();
    if (error instanceof GltfGpuMorphPntInstanceError) throw error;
    throw new GltfGpuMorphPntInstanceError(error instanceof Error ? error.message : String(error));
  }
}
