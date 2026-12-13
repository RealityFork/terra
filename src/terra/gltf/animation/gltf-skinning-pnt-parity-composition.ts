import {
  createGltfGpuSkinningPntInstance,
  type GltfGpuSkinningPntDrawBuffers,
  type GltfGpuSkinningPntEncoderFrame,
  type GltfGpuSkinningPntOptions,
  type GltfGpuSkinningPntSource,
  type GltfGpuSkinningPntInstance,
} from './gltf-skinning-pnt.ts';
import {
  createGltfSkinPntParityInstance,
  type TerraGltfSkinPntParityFrame,
  type TerraGltfSkinPntParityInstance,
} from './gltf-skinning-pnt-parity-instance.ts';

const DEFAULT_MAX_TOTAL_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_TOTAL_CPU_BYTES = 64 * 1024 * 1024;
const MAX_VERTICES = 262_144;
const MAX_JOINTS = 65_536;

export class GltfSkinPntParityCompositionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSkinPntParityCompositionError';
  }
}

export interface GltfSkinPntParityCompositionOptions {
  readonly drawArgs: GltfGpuSkinningPntOptions['drawArgs'];
  /** Opt in only when all vertices share the same active influences under negative parity; use the returned CW draw. */
  readonly allowUniformNegativeParity?: boolean;
  /** Combined fixed GPU-buffer cap for the PNT deformer, parity producer and both gates. */
  readonly maxTotalGpuBufferBytes?: number;
  /** Setup peak cap: canonical source copy plus both child snapshots. Caller input is excluded. */
  readonly maxCpuSnapshotBytes?: number;
}

export interface GltfSkinPntParityCompositionFrame {
  draw(pass: GPURenderPassEncoder, configure: (
    pass: GPURenderPassEncoder,
    buffers: GltfGpuSkinningPntDrawBuffers,
    frontFace: 'ccw' | 'cw',
  ) => void): void;
  /** Call after queue.submit() has submitted this frame's encoder. */
  markSubmitted(): void;
  /** Call only after discarding this frame's encoder. */
  abort(): void;
}

export interface GltfSkinPntParityComposition {
  readonly vertexCount: number;
  readonly jointCount: number;
  readonly drawBuffers: GltfGpuSkinningPntDrawBuffers;
  readonly gpuBufferBytes: number;
  readonly retainedCpuSnapshotBytes: number;
  /**
   * The exact same private JOINTS_0/WEIGHTS_0 copies feed production PNT skinning
   * and parity classification. PNT encode runs before parity producer and its
   * finalizer in this encoder; the finalizer also reads PNT's current indirect
   * instanceCount, so a failed skin/tangent status suppresses both draws.
   */
  beginFrame(jointMatrices: ArrayLike<number>, encoder: GPUCommandEncoder): GltfSkinPntParityCompositionFrame;
  dispose(): void;
}

export interface GltfSkinPntParityCompositionEstimate {
  readonly vertexCount: number;
  readonly jointCount: number;
  readonly pntGpuBytes: number;
  readonly parityGpuBytes: number;
  readonly gpuBytes: number;
  readonly retainedCpuBytes: number;
  readonly setupPeakCpuBytes: number;
}

/** Exact owned-buffer estimates for the current standalone PNT + parity helpers. */
export function estimateGltfSkinPntParityComposition(
  vertexCount: number,
  jointCount: number,
): GltfSkinPntParityCompositionEstimate {
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > MAX_VERTICES ||
      !Number.isSafeInteger(jointCount) || jointCount < 1 || jointCount > MAX_JOINTS) {
    throw new GltfSkinPntParityCompositionError('vertexCount or jointCount is outside supported limits');
  }
  const pntGpuBytes = 160 * vertexCount + 128 * jointCount + 84;
  // With composition, the PNT indirect args serve as the parity gate prerequisite and are counted once.
  const parityGpuBytes = 40 * vertexCount + 64 * jointCount + 60;
  const gpuBytes = pntGpuBytes + parityGpuBytes;
  const retainedCpuBytes = 160 * vertexCount;
  const setupPeakCpuBytes = retainedCpuBytes + 72 * vertexCount;
  return { vertexCount, jointCount, pntGpuBytes, parityGpuBytes, gpuBytes, retainedCpuBytes, setupPeakCpuBytes };
}

const sharedByteLengthGetter = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;
const typedArrayPrototype = Object.getPrototypeOf(Float32Array.prototype) as object;
const typedArrayLengthGetter = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'length')?.get;
const typedArrayBufferGetter = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')?.get;

function isSharedBuffer(buffer: ArrayBufferLike): boolean {
  if (!sharedByteLengthGetter) return false;
  try { sharedByteLengthGetter.call(buffer); return true; } catch { return false; }
}

function copyTyped<T extends Float32Array | Uint32Array>(
  value: unknown,
  ctor: { new(buffer: ArrayBuffer): T },
  label: string,
): T {
  if (!(value instanceof ctor)) throw new GltfSkinPntParityCompositionError(label + ' must use the expected typed-array class');
  if (!typedArrayLengthGetter || !typedArrayBufferGetter) {
    throw new GltfSkinPntParityCompositionError('typed-array intrinsics are unavailable');
  }
  let length: number;
  let sourceBuffer: ArrayBufferLike;
  try {
    length = typedArrayLengthGetter.call(value) as number;
    sourceBuffer = typedArrayBufferGetter.call(value) as ArrayBufferLike;
  } catch {
    throw new GltfSkinPntParityCompositionError(label + ' is not a valid typed array');
  }
  if (isSharedBuffer(sourceBuffer)) throw new GltfSkinPntParityCompositionError(label + ' cannot use SharedArrayBuffer');
  const copy = new ctor(new ArrayBuffer(length * 4));
  for (let i = 0; i < length; i += 1) copy[i] = (value as T)[i]!;
  return copy;
}

interface CapturedSource {
  readonly jointCount: number;
  readonly positions: unknown;
  readonly normals: unknown;
  readonly tangents: unknown;
  readonly jointIndices0: unknown;
  readonly weights0: unknown;
}

function captureSource(source: GltfGpuSkinningPntSource): CapturedSource {
  if (!source) throw new GltfSkinPntParityCompositionError('PNT source is required');
  return {
    jointCount: source.jointCount,
    positions: source.positions,
    normals: source.normals,
    tangents: source.tangents,
    jointIndices0: source.jointIndices0,
    weights0: source.weights0,
  };
}

function snapshotPose(jointCount: number, values: ArrayLike<number>): Float32Array {
  const expected = jointCount * 16;
  if (!values || values.length !== expected) {
    throw new GltfSkinPntParityCompositionError('jointMatrices must contain jointCount MAT4 values');
  }
  const pose = new Float32Array(expected);
  for (let i = 0; i < expected; i += 1) {
    const value = values[i]!;
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new GltfSkinPntParityCompositionError('jointMatrices must contain finite Float32 values');
    }
    pose[i] = rounded;
  }
  return pose;
}

function snapshotSource(source: CapturedSource, maxCpuBytes: number): GltfGpuSkinningPntSource {
  // All properties were captured exactly once before either child factory can await.
  const jointCount = source.jointCount;
  const positionsInput = source.positions;
  const normalsInput = source.normals;
  const tangentsInput = source.tangents;
  const jointsInput = source.jointIndices0;
  const weightsInput = source.weights0;
  const positions = copyTyped(positionsInput, Float32Array, 'positions');
  const normals = copyTyped(normalsInput, Float32Array, 'normals');
  const tangents = copyTyped(tangentsInput, Float32Array, 'tangents');
  const jointIndices0 = copyTyped(jointsInput, Uint32Array, 'JOINTS_0');
  const weights0 = copyTyped(weightsInput, Float32Array, 'WEIGHTS_0');
  const vertexCount = positions.length / 3;
  if (!Number.isSafeInteger(jointCount) || jointCount < 1 || jointCount > MAX_JOINTS ||
      !Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > MAX_VERTICES ||
      normals.length !== positions.length || tangents.length !== vertexCount * 4 ||
      jointIndices0.length !== vertexCount * 4 || weights0.length !== jointIndices0.length) {
    throw new GltfSkinPntParityCompositionError('PNT source attribute lengths or counts do not match');
  }
  const retainedCpuBytes = 160 * vertexCount;
  const setupPeakCpuBytes = retainedCpuBytes + positions.byteLength + normals.byteLength +
    tangents.byteLength + jointIndices0.byteLength + weights0.byteLength;
  if (!Number.isSafeInteger(setupPeakCpuBytes) || setupPeakCpuBytes > maxCpuBytes) {
    throw new GltfSkinPntParityCompositionError('PNT/parity source snapshots exceed maxCpuSnapshotBytes');
  }
  return { jointCount, positions, normals, tangents, jointIndices0, weights0 };
}

/**
 * Compose existing positive-parity production PNT skinning with a per-vertex
 * parity producer in one encoder. Both child factories receive private copies
 * from this single source snapshot. Negative/mixed parity remains unsupported
 * by the PNT deformer and is rejected before this frame API; this composition
 * does not claim viewer integration or expand that supported subset.
 */
export async function createGltfGpuSkinningPntParityComposition(
  device: GPUDevice,
  source: GltfGpuSkinningPntSource,
  options: GltfSkinPntParityCompositionOptions,
): Promise<GltfSkinPntParityComposition> {
  if (!device || !options?.drawArgs) throw new GltfSkinPntParityCompositionError('device and drawArgs are required');
  const maxGpu = options.maxTotalGpuBufferBytes ?? DEFAULT_MAX_TOTAL_GPU_BYTES;
  const maxCpu = options.maxCpuSnapshotBytes ?? DEFAULT_MAX_TOTAL_CPU_BYTES;
  if (!Number.isSafeInteger(maxGpu) || maxGpu < 1 || !Number.isSafeInteger(maxCpu) || maxCpu < 0) {
    throw new GltfSkinPntParityCompositionError('combined GPU/CPU caps must be nonnegative safe integers');
  }
  const captured = captureSource(source);
  // Counts are obtained from intrinsic typed-array lengths after validating basic brands.
  const positionInput = captured.positions;
  if (!(positionInput instanceof Float32Array) || !typedArrayLengthGetter) {
    throw new GltfSkinPntParityCompositionError('positions must be a Float32Array');
  }
  const vertexCount = (typedArrayLengthGetter.call(positionInput) as number) / 3;
  const jointCount = captured.jointCount;
  const estimate = estimateGltfSkinPntParityComposition(vertexCount, jointCount);
  if (estimate.gpuBytes > maxGpu) throw new GltfSkinPntParityCompositionError('combined PNT/parity buffers exceed maxTotalGpuBufferBytes');
  if (estimate.setupPeakCpuBytes > maxCpu) throw new GltfSkinPntParityCompositionError('source snapshot peak exceeds maxCpuSnapshotBytes');
  const stableSource = snapshotSource(captured, maxCpu);
  let pnt: GltfGpuSkinningPntInstance | undefined;
  let parity: TerraGltfSkinPntParityInstance | undefined;
  try {
    pnt = await createGltfGpuSkinningPntInstance(device, stableSource, {
      drawArgs: options.drawArgs,
      allowUniformNegativeParity: options.allowUniformNegativeParity,
      maxGpuBufferBytes: estimate.pntGpuBytes,
      maxCpuSnapshotBytes: maxCpu,
    });
    parity = await createGltfSkinPntParityInstance(device, {
      jointCount: stableSource.jointCount,
      jointIndices0: stableSource.jointIndices0,
      weights0: stableSource.weights0,
    }, {
      drawArgs: options.drawArgs,
      maxGpuBufferBytes: estimate.parityGpuBytes,
      maxCpuSnapshotBytes: maxCpu,
      prerequisiteDrawArgsBuffer: pnt.indirectArgsBuffer,
    });
    const pntInstance = pnt;
    const parityInstance = parity;
    let disposed = false;
    let disposeRequested = false;
    let pending = false;
    let poisoned = false;
    const ensureAlive = (): void => {
      if (disposed || disposeRequested) throw new GltfSkinPntParityCompositionError('composition is disposed');
      if (poisoned) throw new GltfSkinPntParityCompositionError('composition cannot recover after partial encoder recording; discard encoder and dispose');
    };
    const disposeNow = (): void => {
      if (disposed) return;
      disposed = true;
      pntInstance.dispose();
      parityInstance.dispose();
    };
    return {
      vertexCount: estimate.vertexCount,
      jointCount: estimate.jointCount,
      drawBuffers: pntInstance.drawBuffers,
      gpuBufferBytes: estimate.gpuBytes,
      get retainedCpuSnapshotBytes() {
        return pntInstance.retainedCpuSnapshotBytes + parityInstance.retainedCpuSnapshotBytes;
      },
      beginFrame(jointMatrices, encoder) {
        ensureAlive();
        if (pending) throw new GltfSkinPntParityCompositionError('composition frame is already pending');
        if (!encoder || typeof encoder.beginComputePass !== 'function') {
          throw new GltfSkinPntParityCompositionError('beginFrame requires a live command encoder');
        }
        pending = true;
        let pntFrame: GltfGpuSkinningPntEncoderFrame | undefined;
        let parityFrame: TerraGltfSkinPntParityFrame | undefined;
        let recordingAttempted = false;
        let pose: Float32Array;
        try {
          pose = snapshotPose(estimate.jointCount, jointMatrices);
          ensureAlive();
          pntFrame = pntInstance.beginFrame(pose);
          recordingAttempted = true;
          pntFrame.encode(encoder);
          parityFrame = parityInstance.beginFrame(pose, encoder);
        } catch (error) {
          if (recordingAttempted) poisoned = true;
          if (pntFrame) {
            try { pntFrame.abort(); } catch { /* Original recording error is preserved. */ }
          }
          pending = false;
          if (disposeRequested) disposeNow();
          throw error;
        }
        let complete = false;
        let drawn = false;
        let drawing = false;
        return {
          draw(pass, configure) {
            if (complete || !pending) throw new GltfSkinPntParityCompositionError('composition frame is not live');
            if (drawing) throw new GltfSkinPntParityCompositionError('composition frame draw is not reentrant');
            if (drawn) throw new GltfSkinPntParityCompositionError('composition frame can draw only once');
            drawing = true;
            try {
              parityFrame!.draw(pass, (renderPass, face) => configure(renderPass, pntInstance.drawBuffers, face));
              drawn = true;
            } finally {
              drawing = false;
            }
          },
          markSubmitted() {
            if (complete || !pending) throw new GltfSkinPntParityCompositionError('composition frame is not pending');
            if (!drawn) throw new GltfSkinPntParityCompositionError('record an external parity-gated draw before submission');
            // Both children were encoded and drawn in the same submitted command buffer.
            pntFrame!.markSubmittedAfterExternalDraw();
            parityFrame!.markSubmitted();
            complete = true;
            pending = false;
            if (disposeRequested) disposeNow();
          },
          abort() {
            if (complete || !pending) throw new GltfSkinPntParityCompositionError('composition frame is not pending');
            if (drawing) throw new GltfSkinPntParityCompositionError('cannot abort a composition frame from its draw callback');
            parityFrame!.abort();
            pntFrame!.abort();
            complete = true;
            pending = false;
            if (disposeRequested) disposeNow();
          },
        };
      },
      dispose() {
        if (disposed || disposeRequested) return;
        disposeRequested = true;
        if (!pending) disposeNow();
      },
    };
  } catch (error) {
    parity?.dispose();
    pnt?.dispose();
    throw error;
  }
}
