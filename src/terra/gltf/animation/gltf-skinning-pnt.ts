import {
  createGltfGpuSkinningDeformer,
  type GltfGpuSkinningDeformer,
  type GltfGpuSkinningSource,
} from './gltf-skinning-gpu.ts';
import type { GltfGpuMorphPntPassSetup } from './gltf-morph-pnt-fail-closed.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const VERTEX = 0x20;
const UNIFORM = 0x40;
const INDIRECT = 0x100;
const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_CPU_BYTES = 128 * 1024 * 1024;
const MAX_RELATIVE_DETERMINANT = 1e-3;
const MIN_SCALE = 1e-8;
const MAX_SCALE = 1e12;
const MIN_VECTOR_LENGTH = 1e-15;
const MAX_VECTOR_COMPONENT = 1e15;

export const GltfGpuSkinningPntStatus = {
  InvalidOrUnstable: 1,
  UnsupportedParity: 2,
  DegenerateTangent: 4,
} as const;

/** Combine mesh-local skin deformation parity with the caller-validated model/world parity. */
export function combineGltfSkinningPntParity(skinParity: 1 | -1, modelParity: 1 | -1): 1 | -1 {
  if ((skinParity !== 1 && skinParity !== -1) || (modelParity !== 1 && modelParity !== -1)) {
    throw new GltfGpuSkinningPntError('skin and model parity must each be exactly +1 or -1');
  }
  return skinParity === modelParity ? 1 : -1;
}

/** Choose raster winding after both mesh-local skinning and model/world transforms. */
export function combineGltfSkinningPntFrontFace(
  skinParity: 1 | -1,
  modelParity: 1 | -1,
): 'ccw' | 'cw' {
  return combineGltfSkinningPntParity(skinParity, modelParity) < 0 ? 'cw' : 'ccw';
}

export class GltfGpuSkinningPntError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuSkinningPntError';
  }
}

export interface GltfGpuSkinningPntSource extends GltfGpuSkinningSource {
  /** Packed FLOAT VEC4 tangent direction and handedness; W must be exactly -1 or +1. */
  readonly tangents: Float32Array;
}

export interface GltfGpuSkinningPntOptions {
  /** Aggregate fixed GPU buffer budget: P/N, tangent, matrix/status/params and indirect gate. */
  readonly maxGpuBufferBytes?: number;
  /** Aggregate caller source snapshot cap, including tangent data. */
  readonly maxCpuSnapshotBytes?: number;
  /**
   * Opt in to negative parity only when every vertex has the same active JOINTS_0/WEIGHTS_0 signature,
   * so the primitive receives one shared affine transform. `frame.frontFace` is skin-local; combine it
   * with the sign of the model/world linear determinant via `combineGltfSkinningPntFrontFace`.
   * The final tangent handedness must also include model/world parity in the render shader. Defaults to false.
   */
  readonly allowUniformNegativeParity?: boolean;
  readonly drawArgs: {
    readonly indexCount: number;
    readonly firstIndex?: number;
    readonly baseVertex?: number;
    readonly firstInstance?: number;
  };
}

export interface GltfGpuSkinningPntDrawBuffers {
  readonly positions: GPUBuffer;
  readonly normals: GPUBuffer;
  /** Joint-transformed then re-orthogonalized vec4 tangent; W is multiplied by the uniform primitive parity. */
  readonly tangents: GPUBuffer;
}

export interface GltfGpuSkinningPntEncoderFrame {
  /** Uniform mesh-local skin deformation parity; it does not include the node/model world transform. */
  readonly parity: 1 | -1;
  /** Skin-local winding only; combine with model parity for the final raster pipeline. */
  readonly frontFace: 'ccw' | 'cw';
  /** Record P/N skinning, tangent processing, status merge, and indirect gate before opening the render pass. */
  encode(encoder: GPUCommandEncoder): void;
  /**
   * Configure and issue this instance's indexed indirect draw inside a render pass from the same encoder
   * passed to encode(). The callback's frontFace is skin-local; combine it with model/world parity for the
   * final pipeline and tangent handedness. The caller owns pass ordering, queue.submit(), and commit/abort.
   */
  draw(
    pass: GPURenderPassEncoder,
    setupDrawState: (
      pass: GltfGpuMorphPntPassSetup,
      buffers: GltfGpuSkinningPntDrawBuffers,
      frontFace?: 'ccw' | 'cw',
    ) => void,
  ): void;
  /**
   * Call only after queue.submit() has submitted an encoder containing this frame's encode() and draw().
   * Releases the per-instance frame slot so the next pose can be uploaded.
   */
  markSubmitted(): void;
  /**
   * Commit after an external fail-closed gate issued this frame's draw in the same encoder.
   * The caller must have recorded the external draw before queue.submit(); this advances
   * the PNT frame lifecycle without issuing this instance's own indirect draw.
   */
  markSubmittedAfterExternalDraw(): void;
  /**
   * Call only when the encoder was discarded without queue submission. Releases the frame slot.
   * If encode/draw failed, the partially recorded encoder must be discarded before abort().
   */
  abort(): void;
}

export interface GltfGpuSkinningPntInstance {
  readonly vertexCount: number;
  readonly jointCount: number;
  readonly cpuSnapshotBytes: number;
  /** Bytes currently retained by this instance; becomes zero after final disposal. */
  readonly retainedCpuSnapshotBytes: number;
  readonly drawBuffers: GltfGpuSkinningPntDrawBuffers;
  /** Read-only by contract; useful only for setup-time diagnostics. */
  readonly indirectArgsBuffer: GPUBuffer;
  /**
   * Prepare a pose transaction for a caller-owned encoder/render pass. One unsubmitted frame may be
   * outstanding per instance; distinct instances may share one encoder and one render pass.
   */
  beginFrame(jointMatrices: ArrayLike<number>): GltfGpuSkinningPntEncoderFrame;
  /**
   * Convenience path that records this instance in a private encoder/render pass and submits it.
   * The callback frontFace is skin-local; combine it with model/world parity for final winding and tangent W.
   */
  submitFrame(
    jointMatrices: ArrayLike<number>,
    renderPass: GPURenderPassDescriptor,
    setupDrawState: (
      pass: GltfGpuMorphPntPassSetup,
      buffers: GltfGpuSkinningPntDrawBuffers,
      frontFace?: 'ccw' | 'cw',
    ) => void,
  ): void;
  /** Idempotently release this instance's owned GPU and CPU resources. Pending frame resources release on commit or abort. */
  dispose(): void;
}

interface Snapshot {
  readonly skin: GltfGpuSkinningSource;
  readonly tangents: Float32Array;
  readonly vertexCount: number;
  readonly jointCount: number;
  readonly cpuBytes: number;
}

interface Matrix3 {
  readonly columns: readonly [readonly [number, number, number], readonly [number, number, number], readonly [number, number, number]];
  readonly translation: readonly [number, number, number];
  readonly scale: number;
  readonly determinant: number;
}

const sharedBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;
const typedArrayPrototype = Object.getPrototypeOf(Float32Array.prototype) as object;
const typedArrayLength = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'length')?.get;
const typedArrayBuffer = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')?.get;

function isShared(buffer: ArrayBufferLike): boolean {
  if (!sharedBufferByteLength) return false;
  try { sharedBufferByteLength.call(buffer); return true; } catch { return false; }
}
function cloneF32(values: unknown, label: string): Float32Array {
  if (!(values instanceof Float32Array) || !typedArrayLength || !typedArrayBuffer) {
    throw new GltfGpuSkinningPntError(label + ' must be a Float32Array');
  }
  let length: number;
  let buffer: ArrayBufferLike;
  try {
    length = typedArrayLength.call(values) as number;
    buffer = typedArrayBuffer.call(values) as ArrayBufferLike;
  } catch {
    throw new GltfGpuSkinningPntError(label + ' must be attached');
  }
  if (isShared(buffer)) throw new GltfGpuSkinningPntError(label + ' cannot use SharedArrayBuffer data');
  const copy = new Float32Array(length);
  for (let i = 0; i < length; i += 1) copy[i] = values[i]!;
  return copy;
}
function cloneU32(values: unknown, label: string): Uint32Array {
  if (!(values instanceof Uint32Array)) throw new GltfGpuSkinningPntError(label + ' must be a Uint32Array');
  const copy = new Uint32Array(values.length);
  for (let i = 0; i < values.length; i += 1) copy[i] = values[i]!;
  if (isShared(values.buffer)) throw new GltfGpuSkinningPntError(label + ' cannot use SharedArrayBuffer data');
  return copy;
}

function snapshotSource(source: GltfGpuSkinningPntSource, maxBytes: number): Snapshot {
  if (!source || typeof source !== 'object') throw new GltfGpuSkinningPntError('source must be an object');
  const jointCount = source.jointCount;
  if (!Number.isSafeInteger(jointCount) || jointCount < 1) {
    throw new GltfGpuSkinningPntError('jointCount must be a positive safe integer');
  }
  const positions = cloneF32(source.positions, 'positions');
  const normals = cloneF32(source.normals, 'normals');
  const tangents = cloneF32(source.tangents, 'tangents');
  const jointIndices0 = cloneU32(source.jointIndices0, 'jointIndices0');
  const weights0 = cloneF32(source.weights0, 'weights0');
  if (positions.length === 0 || positions.length % 3 !== 0) {
    throw new GltfGpuSkinningPntError('positions must contain packed VEC3 data');
  }
  const vertexCount = positions.length / 3;
  if (normals.length !== positions.length || tangents.length !== vertexCount * 4 ||
      jointIndices0.length !== vertexCount * 4 || weights0.length !== vertexCount * 4) {
    throw new GltfGpuSkinningPntError('P/N/T/JOINTS_0/WEIGHTS_0 counts must match');
  }
  const cpuBytes = positions.byteLength + normals.byteLength + tangents.byteLength +
    jointIndices0.byteLength + weights0.byteLength;
  if (!Number.isSafeInteger(cpuBytes) || cpuBytes > maxBytes) {
    throw new GltfGpuSkinningPntError('source snapshots exceed maxCpuSnapshotBytes');
  }
  for (let i = 0; i < positions.length; i += 1) {
    if (!Number.isFinite(positions[i]) || !Number.isFinite(normals[i])) {
      throw new GltfGpuSkinningPntError('positions and normals must contain finite values');
    }
  }
  for (let v = 0; v < vertexCount; v += 1) {
    const n = v * 3;
    if (!(Math.hypot(normals[n]!, normals[n + 1]!, normals[n + 2]!) > 0)) {
      throw new GltfGpuSkinningPntError('normal at vertex ' + v + ' must be nonzero');
    }
    const t = v * 4;
    if (![tangents[t], tangents[t + 1], tangents[t + 2]].every(Number.isFinite) ||
        (tangents[t + 3] !== -1 && tangents[t + 3] !== 1)) {
      throw new GltfGpuSkinningPntError('tangent at vertex ' + v + ' must be finite with W exactly -1 or +1');
    }
    let sum = 0;
    const seen = new Set<number>();
    for (let k = 0; k < 4; k += 1) {
      const i = v * 4 + k;
      const joint = jointIndices0[i]!;
      const weight = weights0[i]!;
      if (joint >= jointCount) throw new GltfGpuSkinningPntError('joint index at vertex ' + v + ' is out of range');
      if (!Number.isFinite(weight) || weight < 0 || !Number.isFinite(Math.fround(weight))) {
        throw new GltfGpuSkinningPntError('weight at vertex ' + v + ' must be finite and non-negative');
      }
      if (weight > 0) {
        if (seen.has(joint)) throw new GltfGpuSkinningPntError('joint at vertex ' + v + ' repeats with nonzero weight');
        seen.add(joint);
        sum += weight;
      }
    }
    if (!(sum > 0) || Math.abs(sum - 1) > 2e-7 * seen.size) {
      throw new GltfGpuSkinningPntError('weights at vertex ' + v + ' must sum to one');
    }
  }
  return {
    skin: { positions, normals, jointIndices0, weights0, jointCount },
    tangents,
    vertexCount,
    jointCount,
    cpuBytes,
  };
}

function determinant3(a: readonly number[], b: readonly number[], c: readonly number[]): number {
  return a[0]! * (b[1]! * c[2]! - b[2]! * c[1]!) +
    b[0]! * (c[1]! * a[2]! - c[2]! * a[1]!) +
    c[0]! * (a[1]! * b[2]! - a[2]! * b[1]!);
}
function vectorScale3(a: readonly number[], b: readonly number[], c: readonly number[]): number {
  return Math.max(...a.map(Math.abs), ...b.map(Math.abs), ...c.map(Math.abs));
}
function hasUniformInfluenceSignature(snapshot: Snapshot): boolean {
  for (let vertex = 1; vertex < snapshot.vertexCount; vertex += 1) {
    const first = (vertex - 1) * 4;
    const current = vertex * 4;
    for (let slot = 0; slot < 4; slot += 1) {
      const firstWeight = snapshot.skin.weights0[first + slot]!;
      const currentWeight = snapshot.skin.weights0[current + slot]!;
      if (firstWeight !== currentWeight) return false;
      if (firstWeight > 0 && snapshot.skin.jointIndices0[first + slot] !== snapshot.skin.jointIndices0[current + slot]) return false;
    }
  }
  return true;
}
function readMatrix(values: Float32Array, joint: number): Matrix3 {
  const o = joint * 16;
  const matrix = Array.from(values.subarray(o, o + 16));
  if (matrix.some((value) => !Number.isFinite(value))) {
    throw new GltfGpuSkinningPntError('joint matrix ' + joint + ' contains non-finite float32 data');
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new GltfGpuSkinningPntError('joint matrix ' + joint + ' must be affine column-major');
  }
  const a = [matrix[0]!, matrix[1]!, matrix[2]!];
  const b = [matrix[4]!, matrix[5]!, matrix[6]!];
  const c = [matrix[8]!, matrix[9]!, matrix[10]!];
  const scale = vectorScale3(a, b, c);
  const determinant = determinant3(a, b, c);
  if (!Number.isFinite(scale) || scale < MIN_SCALE || scale > MAX_SCALE ||
      !Number.isFinite(determinant) || Math.abs(determinant) <= MAX_RELATIVE_DETERMINANT * scale ** 3) {
    throw new GltfGpuSkinningPntError('joint matrix ' + joint + ' is degenerate or outside numeric envelope');
  }
  return {
    columns: [a as [number, number, number], b as [number, number, number], c as [number, number, number]],
    translation: [matrix[12]!, matrix[13]!, matrix[14]!],
    scale,
    determinant,
  };
}
function apply3(m: Matrix3, x: number, y: number, z: number): [number, number, number] {
  const [a, b, c] = m.columns;
  return [
    a[0] * x + b[0] * y + c[0] * z,
    a[1] * x + b[1] * y + c[1] * z,
    a[2] * x + b[2] * y + c[2] * z,
  ];
}
function normalize3(x: number, y: number, z: number, label: string): [number, number, number] {
  const length = Math.hypot(x, y, z);
  if (!Number.isFinite(length) || length < MIN_VECTOR_LENGTH ||
      Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) > MAX_VECTOR_COMPONENT) {
    throw new GltfGpuSkinningPntError(label + ' is degenerate or outside numeric envelope');
  }
  const result: [number, number, number] = [Math.fround(x / length), Math.fround(y / length), Math.fround(z / length)];
  if (result.some((value) => !Number.isFinite(value))) throw new GltfGpuSkinningPntError(label + ' is non-finite');
  return result;
}

function poseMatrices(snapshot: Snapshot, values: ArrayLike<number>): { readonly matrices: Float32Array; readonly parity: 1 | -1 } {
  const length = snapshot.jointCount * 16;
  if (!values || values.length !== length) {
    throw new GltfGpuSkinningPntError('jointMatrices must contain jointCount column-major MAT4 values');
  }
  const copied = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    const value = values[i]!;
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new GltfGpuSkinningPntError('jointMatrices must contain finite Float32 values');
    }
    copied[i] = rounded;
  }
  const joints = Array.from({ length: snapshot.jointCount }, (_, joint) => readMatrix(copied, joint));
  let primitiveParity = 0;
  for (let vertex = 0; vertex < snapshot.vertexCount; vertex += 1) {
    const at = vertex * 4;
    const active: Array<{ joint: number; weight: number }> = [];
    for (let k = 0; k < 4; k += 1) {
      const weight = snapshot.skin.weights0[at + k]!;
      if (weight > 0) active.push({ joint: snapshot.skin.jointIndices0[at + k]!, weight });
    }
    const parity = Math.sign(joints[active[0]!.joint]!.determinant);
    for (const influence of active) {
      if (Math.sign(joints[influence.joint]!.determinant) !== parity) {
        throw new GltfGpuSkinningPntError('mixed joint transform parity at vertex ' + vertex + ' is unsupported');
      }
    }
    if (primitiveParity !== 0 && parity !== primitiveParity) {
      throw new GltfGpuSkinningPntError('mixed primitive transform parity at vertex ' + vertex + ' is unsupported');
    }
    primitiveParity = parity;
    const columns = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const translation = [0, 0, 0];
    let sum = 0;
    for (const influence of active) {
      const matrix = joints[influence.joint]!;
      sum += influence.weight;
      for (let c = 0; c < 3; c += 1) {
        for (let r = 0; r < 3; r += 1) columns[c]![r] += matrix.columns[c]![r]! * influence.weight;
      }
      for (let r = 0; r < 3; r += 1) translation[r] += matrix.translation[r]! * influence.weight;
    }
    for (let c = 0; c < 3; c += 1) for (let r = 0; r < 3; r += 1) columns[c]![r] /= sum;
    for (let r = 0; r < 3; r += 1) translation[r] /= sum;
    const scale = Math.max(...columns.flat().map(Math.abs));
    const det = determinant3(columns[0]!, columns[1]!, columns[2]!);
    if (!Number.isFinite(scale) || scale < MIN_SCALE || scale > MAX_SCALE ||
        !Number.isFinite(det) || Math.abs(det) <= MAX_RELATIVE_DETERMINANT * scale ** 3 || Math.sign(det) !== parity) {
      throw new GltfGpuSkinningPntError('blended joint transform at vertex ' + vertex + ' is degenerate or disagrees with primitive parity');
    }
    const p = vertex * 3;
    const position = [
      columns[0]![0]! * snapshot.skin.positions[p]! + columns[1]![0]! * snapshot.skin.positions[p + 1]! +
        columns[2]![0]! * snapshot.skin.positions[p + 2]! + translation[0]!,
      columns[0]![1]! * snapshot.skin.positions[p]! + columns[1]![1]! * snapshot.skin.positions[p + 1]! +
        columns[2]![1]! * snapshot.skin.positions[p + 2]! + translation[1]!,
      columns[0]![2]! * snapshot.skin.positions[p]! + columns[1]![2]! * snapshot.skin.positions[p + 1]! +
        columns[2]![2]! * snapshot.skin.positions[p + 2]! + translation[2]!,
    ];
    if (position.some((value) => !Number.isFinite(value) || !Number.isFinite(Math.fround(value)))) {
      throw new GltfGpuSkinningPntError('skinned position exceeds Float32 range at vertex ' + vertex);
    }
    const a = columns[0]!, b = columns[1]!, c = columns[2]!;
    const co0 = [b[1]! * c[2]! - b[2]! * c[1]!, b[2]! * c[0]! - b[0]! * c[2]!, b[0]! * c[1]! - b[1]! * c[0]!];
    const co1 = [c[1]! * a[2]! - c[2]! * a[1]!, c[2]! * a[0]! - c[0]! * a[2]!, c[0]! * a[1]! - c[1]! * a[0]!];
    const co2 = [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
    const n = [snapshot.skin.normals[p]!, snapshot.skin.normals[p + 1]!, snapshot.skin.normals[p + 2]!];
    const normal = normalize3(
      (co0[0]! * n[0]! + co1[0]! * n[1]! + co2[0]! * n[2]!) / det,
      (co0[1]! * n[0]! + co1[1]! * n[1]! + co2[1]! * n[2]!) / det,
      (co0[2]! * n[0]! + co1[2]! * n[1]! + co2[2]! * n[2]!) / det,
      'skinned normal at vertex ' + vertex,
    );
    const tangentOffset = vertex * 4;
    const t = [snapshot.tangents[tangentOffset]!, snapshot.tangents[tangentOffset + 1]!, snapshot.tangents[tangentOffset + 2]!];
    const rawTangent = apply3({ columns: columns as unknown as Matrix3['columns'], translation: [0, 0, 0], scale, determinant: det }, t[0]!, t[1]!, t[2]!);
    const projection = rawTangent[0] * normal[0] + rawTangent[1] * normal[1] + rawTangent[2] * normal[2];
    const correctedTangent = normalize3(
      rawTangent[0] - normal[0] * projection,
      rawTangent[1] - normal[1] * projection,
      rawTangent[2] - normal[2] * projection,
      'skinned projected tangent at vertex ' + vertex,
    );
    for (let c = 0; c < 3; c += 1) {
      const value = correctedTangent[c]!;
      if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new GltfGpuSkinningPntError('skinned tangent exceeds Float32 range at vertex ' + vertex);
      }
    }
  }
  if (primitiveParity < 0 && !hasUniformInfluenceSignature(snapshot)) {
    throw new GltfGpuSkinningPntError(
      'negative parity requires identical per-vertex JOINTS_0/WEIGHTS_0 to guarantee one shared winding transform',
    );
  }
  return { matrices: copied, parity: primitiveParity === -1 ? -1 : 1 };
}

/**
 * CPU reference for skinned P/N/T. Negative parity is disabled by default;
 * with `allowUniformNegativeParity`, it accepts only a shared affine transform
 * (identical active influences at every vertex). Mixed-parity and ill-conditioned
 * joint/blended transforms reject. Negative parity flips tangent W and requires
 * CW front-face winding. TANGENT xyz uses the weighted linear matrix, NORMAL uses
 * inverse-transpose, then Gram–Schmidt removes Float32 drift.
 */
export function skinPntAttributesCpu(
  source: GltfGpuSkinningPntSource,
  jointMatrices: ArrayLike<number>,
  options: { readonly maxCpuSnapshotBytes?: number; readonly allowUniformNegativeParity?: boolean } = {},
): { readonly positions: Float32Array; readonly normals: Float32Array; readonly tangents: Float32Array } {
  const max = options.maxCpuSnapshotBytes ?? DEFAULT_MAX_CPU_BYTES;
  if (!Number.isSafeInteger(max) || max < 0) throw new GltfGpuSkinningPntError('maxCpuSnapshotBytes must be a non-negative safe integer');
  const snapshot = snapshotSource(source, max);
  const pose = poseMatrices(snapshot, jointMatrices);
  if (pose.parity < 0 && options.allowUniformNegativeParity !== true) {
    throw new GltfGpuSkinningPntError('negative joint transform parity requires allowUniformNegativeParity: true');
  }
  const matrices = pose.matrices;
  const positions = new Float32Array(snapshot.vertexCount * 3);
  const normals = new Float32Array(snapshot.vertexCount * 3);
  const tangents = new Float32Array(snapshot.vertexCount * 4);
  const jointData = Array.from({ length: snapshot.jointCount }, (_, joint) => readMatrix(matrices, joint));
  for (let vertex = 0; vertex < snapshot.vertexCount; vertex += 1) {
    const at = vertex * 4;
    const active: Array<{ joint: number; weight: number }> = [];
    for (let k = 0; k < 4; k += 1) {
      const weight = snapshot.skin.weights0[at + k]!;
      if (weight > 0) active.push({ joint: snapshot.skin.jointIndices0[at + k]!, weight });
    }
    const columns = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const translation = [0, 0, 0];
    let sum = 0;
    for (const influence of active) {
      const matrix = jointData[influence.joint]!;
      sum += influence.weight;
      for (let c = 0; c < 3; c += 1) for (let r = 0; r < 3; r += 1) {
        columns[c]![r] += matrix.columns[c]![r]! * influence.weight;
      }
      for (let r = 0; r < 3; r += 1) translation[r] += matrix.translation[r]! * influence.weight;
    }
    for (let c = 0; c < 3; c += 1) for (let r = 0; r < 3; r += 1) columns[c]![r] /= sum;
    for (let r = 0; r < 3; r += 1) translation[r] /= sum;
    const a = columns[0]!, b = columns[1]!, c = columns[2]!;
    const determinant = determinant3(a, b, c);
    const p = vertex * 3;
    const position = [
      a[0]! * snapshot.skin.positions[p]! + b[0]! * snapshot.skin.positions[p + 1]! + c[0]! * snapshot.skin.positions[p + 2]! + translation[0]!,
      a[1]! * snapshot.skin.positions[p]! + b[1]! * snapshot.skin.positions[p + 1]! + c[1]! * snapshot.skin.positions[p + 2]! + translation[1]!,
      a[2]! * snapshot.skin.positions[p]! + b[2]! * snapshot.skin.positions[p + 1]! + c[2]! * snapshot.skin.positions[p + 2]! + translation[2]!,
    ];
    positions.set(position.map(Math.fround), p);
    const n = [snapshot.skin.normals[p]!, snapshot.skin.normals[p + 1]!, snapshot.skin.normals[p + 2]!];
    const co0 = [b[1]! * c[2]! - b[2]! * c[1]!, b[2]! * c[0]! - b[0]! * c[2]!, b[0]! * c[1]! - b[1]! * c[0]!];
    const co1 = [c[1]! * a[2]! - c[2]! * a[1]!, c[2]! * a[0]! - c[0]! * a[2]!, c[0]! * a[1]! - c[1]! * a[0]!];
    const co2 = [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];
    const normal = normalize3(
      (co0[0]! * n[0]! + co1[0]! * n[1]! + co2[0]! * n[2]!) / determinant,
      (co0[1]! * n[0]! + co1[1]! * n[1]! + co2[1]! * n[2]!) / determinant,
      (co0[2]! * n[0]! + co1[2]! * n[1]! + co2[2]! * n[2]!) / determinant,
      'skinned normal at vertex ' + vertex,
    );
    normals.set(normal, p);
    const tOffset = vertex * 4;
    const tangent = apply3(
      { columns: columns as unknown as Matrix3['columns'], translation: [0, 0, 0], scale: 1, determinant },
      snapshot.tangents[tOffset]!, snapshot.tangents[tOffset + 1]!, snapshot.tangents[tOffset + 2]!,
    );
    const d = tangent[0] * normal[0] + tangent[1] * normal[1] + tangent[2] * normal[2];
    const ortho = normalize3(tangent[0] - normal[0] * d, tangent[1] - normal[1] * d, tangent[2] - normal[2] * d,
      'skinned projected tangent at vertex ' + vertex);
    tangents.set([ortho[0], ortho[1], ortho[2], snapshot.tangents[tOffset + 3]! * pose.parity], tOffset);
  }
  return { positions, normals, tangents };
}

interface TangentGpu {
  readonly output: GPUBuffer;
  readonly status: GPUBuffer;
  readonly matrices: GPUBuffer;
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly vertexCount: number;
  readonly jointCount: number;
  updatePose(values: Float32Array): void;
  encode(encoder: GPUCommandEncoder): void;
  copyStatus(encoder: GPUCommandEncoder, destination: GPUBuffer): void;
  dispose(): void;
}

const TANGENT_WGSL = `
struct Vec4Buffer { values: array<vec4<f32>> };
struct U32Vec4Buffer { values: array<vec4<u32>> };
struct MatrixBuffer { values: array<mat4x4<f32>> };
struct Params { vertexCount: u32, expectedParity: i32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<storage, read> baseTangents: Vec4Buffer;
@group(0) @binding(1) var<storage, read> inputJoints: U32Vec4Buffer;
@group(0) @binding(2) var<storage, read> inputWeights: Vec4Buffer;
@group(0) @binding(3) var<storage, read> jointMatrices: MatrixBuffer;
@group(0) @binding(4) var<storage, read> skinnedNormals: Vec4Buffer;
@group(0) @binding(5) var<storage, read_write> outputTangents: Vec4Buffer;
@group(0) @binding(6) var<storage, read_write> tangentStatus: atomic<u32>;
@group(0) @binding(7) var<uniform> params: Params;

fn det3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  return dot(a, cross(b, c));
}
fn stableMatrix(matrix: mat4x4<f32>) -> vec2<f32> {
  let scale = max(max(max(abs(matrix[0].x), abs(matrix[0].y)), abs(matrix[0].z)),
              max(max(max(abs(matrix[1].x), abs(matrix[1].y)), abs(matrix[1].z)),
                  max(max(abs(matrix[2].x), abs(matrix[2].y)), abs(matrix[2].z))));
  let determinant = det3(matrix[0].xyz, matrix[1].xyz, matrix[2].xyz);
  return vec2<f32>(scale, determinant);
}
fn failVertex(vertex: u32, w: f32, code: u32) {
  atomicOr(&tangentStatus, code);
  outputTangents.values[vertex] = vec4<f32>(0.0, 0.0, 0.0, w);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }
  let tangent = baseTangents.values[vertex];
  let w = select(1.0, tangent.w, tangent.w == -1.0 || tangent.w == 1.0);
  if (!all(abs(tangent.xyz) <= vec3<f32>(3.402823e38)) ||
      !(tangent.w == -1.0 || tangent.w == 1.0)) {
    failVertex(vertex, w, 1u);
    return;
  }
  let joints = inputJoints.values[vertex];
  let weights = inputWeights.values[vertex];
  var blend = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  var total = 0.0;
  var parity = 0;
  var paritySet = false;
  var mixedParity = false;
  for (var k = 0u; k < 4u; k += 1u) {
    if (weights[k] > 0.0) {
      let matrix = jointMatrices.values[joints[k]];
      let metrics = stableMatrix(matrix);
      let determinantThreshold = 1.0e-3 * metrics.x * metrics.x * metrics.x;
      if (!(metrics.x >= 1.0e-8 && metrics.x <= 1.0e12) ||
          !(abs(metrics.y) > determinantThreshold) || !(abs(metrics.y) <= 3.402823e38)) {
        failVertex(vertex, w, 2u);
        return;
      }
      let thisParity = select(-1, 1, metrics.y > 0.0);
      if (paritySet && thisParity != parity) { mixedParity = true; }
      parity = thisParity;
      paritySet = true;
      blend[0] += matrix[0] * weights[k];
      blend[1] += matrix[1] * weights[k];
      blend[2] += matrix[2] * weights[k];
      blend[3] += matrix[3] * weights[k];
      total += weights[k];
    }
  }
  if (mixedParity || parity != params.expectedParity || !(total > 0.0)) {
    failVertex(vertex, w, 2u);
    return;
  }
  blend = mat4x4<f32>(
    blend[0] / total, blend[1] / total, blend[2] / total, blend[3] / total
  );
  let a = blend[0].xyz;
  let b = blend[1].xyz;
  let c = blend[2].xyz;
  let scale = max(max(max(abs(a.x), abs(a.y)), abs(a.z)),
              max(max(max(abs(b.x), abs(b.y)), abs(b.z)),
                  max(max(abs(c.x), abs(c.y)), abs(c.z))));
  let determinant = det3(a, b, c);
  if (!(scale >= 1.0e-8 && scale <= 1.0e12) ||
      !(abs(determinant) > 1.0e-3 * scale * scale * scale) ||
      !(abs(determinant) <= 3.402823e38) ||
      (determinant > 0.0) != (params.expectedParity > 0)) {
    failVertex(vertex, w, 2u);
    return;
  }
  let n = normalize(skinnedNormals.values[vertex].xyz);
  let raw = (blend * vec4<f32>(tangent.xyz, 0.0)).xyz;
  let projected = raw - n * dot(n, raw);
  if (!all(abs(raw) <= vec3<f32>(3.402823e38)) ||
      max(max(abs(projected.x), abs(projected.y)), abs(projected.z)) > 1.0e15) {
    failVertex(vertex, w, 1u);
    return;
  }
  let projectedLength = length(projected);
  if (!(projectedLength > 1.0e-15) || !(abs(projectedLength) <= 3.402823e38)) {
    failVertex(vertex, w, 4u);
    return;
  }
  outputTangents.values[vertex] = vec4<f32>(projected / projectedLength, w * f32(params.expectedParity));
}
`;

const GATE_WGSL = `
struct DrawArgs { indexCount: u32, instanceCount: u32, firstIndex: u32, baseVertex: i32, firstInstance: u32 };
struct DrawParams { indexCount: u32, firstIndex: u32, baseVertex: i32, firstInstance: u32 };
@group(0) @binding(0) var<storage, read> skinStatus: array<u32>;
@group(0) @binding(1) var<storage, read> tangentStatus: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: DrawArgs;
@group(0) @binding(3) var<uniform> params: DrawParams;
@compute @workgroup_size(1)
fn main() {
  args.indexCount = params.indexCount;
  args.instanceCount = select(1u, 0u, skinStatus[0] != 0u || tangentStatus[0] != 0u);
  args.firstIndex = params.firstIndex;
  args.baseVertex = params.baseVertex;
  args.firstInstance = params.firstInstance;
}
`;

function createStaticBuffer(device: GPUDevice, label: string, data: ArrayBufferView, usage: number, owned: GPUBuffer[]): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(4, data.byteLength), usage, mappedAtCreation: true });
  owned.push(buffer);
  try {
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
    buffer.unmap();
    return buffer;
  } catch (error) {
    try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* Keep root failure. */ }
    try { buffer.destroy(); } catch { /* Keep root failure. */ }
    throw error;
  }
}

function checkedErrorScopes(device: GPUDevice, action: () => void): { readonly errors: Promise<void> } {
  device.pushErrorScope('out-of-memory');
  try { device.pushErrorScope('validation'); }
  catch (error) {
    const pending = device.popErrorScope();
    void pending.catch(() => {});
    throw error;
  }
  try { action(); }
  catch (error) {
    const validation = device.popErrorScope(), oom = device.popErrorScope();
    void Promise.all([validation, oom]).catch(() => {});
    throw error;
  }
  const validation = device.popErrorScope(), oom = device.popErrorScope();
  return {
    errors: Promise.all([validation, oom]).then(([validationError, oomError]) => {
      if (oomError) throw new GltfGpuSkinningPntError('WebGPU PNT skin setup OOM: ' + oomError.message);
      if (validationError) throw new GltfGpuSkinningPntError('WebGPU PNT skin setup validation: ' + validationError.message);
    }),
  };
}

function checkDrawU32(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value > 0xffffffff) {
    throw new GltfGpuSkinningPntError(name + ' must be a u32 integer');
  }
  return value;
}
function checkDrawI32(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < -0x80000000 || value > 0x7fffffff) {
    throw new GltfGpuSkinningPntError(name + ' must be an i32 integer');
  }
  return value;
}

/**
 * Standalone combined skinning path. It accepts only a single non-singular
 * determinant sign across all active influences and vertices in each pose.
 * Negative parity is disabled by default. Opt-in requires identical active
 * JOINTS_0/WEIGHTS_0 at every vertex, making the pose one shared affine transform;
 * `frame.frontFace` is then `cw` for the mesh-local deformation. Final raster winding must combine
 * this with the model/world determinant parity via `combineGltfSkinningPntFrontFace`; the shader's
 * tangent handedness must include the same model/world sign. Mixed signs, singular or ill-conditioned
 * transforms fail before upload. TANGENT xyz uses the weighted
 * linear transform, NORMAL uses inverse-transpose, then tangent is Gram–Schmidt
 * projected against the skinned normal. Tangent W is multiplied by parity.
 * This does not perform morphing, viewer integration, sorting, or per-frame readback.
 */
export async function createGltfGpuSkinningPntInstance(
  device: GPUDevice,
  source: GltfGpuSkinningPntSource,
  options: GltfGpuSkinningPntOptions,
): Promise<GltfGpuSkinningPntInstance> {
  if (!device || !device.limits || !device.queue) throw new GltfGpuSkinningPntError('a WebGPU device is required');
  if (!options || typeof options !== 'object') throw new GltfGpuSkinningPntError('options must be an object');
  const maxGpuBufferBytes = options.maxGpuBufferBytes ?? DEFAULT_MAX_GPU_BYTES;
  const maxCpuSnapshotBytes = options.maxCpuSnapshotBytes ?? DEFAULT_MAX_CPU_BYTES;
  const allowUniformNegativeParity = options.allowUniformNegativeParity === true;
  if (!Number.isSafeInteger(maxGpuBufferBytes) || maxGpuBufferBytes < 1 ||
      !Number.isSafeInteger(maxCpuSnapshotBytes) || maxCpuSnapshotBytes < 0) {
    throw new GltfGpuSkinningPntError('GPU/CPU budgets must be safe non-negative integers');
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 8) {
    throw new GltfGpuSkinningPntError('device requires at least eight storage buffers per compute stage');
  }
  let snapshot: Snapshot | undefined = snapshotSource(source, maxCpuSnapshotBytes);
  const vertices = snapshot.vertexCount;
  const joints = snapshot.jointCount;
  const pnCpuBytes = snapshot.skin.positions.byteLength + snapshot.skin.normals.byteLength +
    snapshot.skin.jointIndices0.byteLength + snapshot.skin.weights0.byteLength;
  const retainedCpuBytes = snapshot.cpuBytes + pnCpuBytes;
  if (!Number.isSafeInteger(retainedCpuBytes) || retainedCpuBytes > maxCpuSnapshotBytes) {
    throw new GltfGpuSkinningPntError('retained source snapshots exceed maxCpuSnapshotBytes');
  }
  const pnBytes = 96 * vertices + 64 * joints + 20;
  // Tangent stage owns base tangent, joints, weights, output vec4, joint matrices,
  // status and params. The shared normals input is owned by the P/N deformer.
  const tangentBytes = 64 * vertices + 64 * joints + 20;
  // Two status words, 20-byte indirect args, and 16-byte uniform parameters.
  const gateBytes = 44;
  const totalGpuBytes = pnBytes + tangentBytes + gateBytes;
  if (!Number.isSafeInteger(totalGpuBytes) || totalGpuBytes > maxGpuBufferBytes) {
    throw new GltfGpuSkinningPntError('aggregate skin P/N/T buffers exceed maxGpuBufferBytes');
  }
  const maxStorage = device.limits.maxStorageBufferBindingSize;
  const maxBuffer = device.limits.maxBufferSize;
  const maxGroups = device.limits.maxComputeWorkgroupsPerDimension;
  const dispatch = Math.ceil(vertices / WORKGROUP_SIZE);
  const tangentStorageSizes = [vertices * 16, vertices * 16, vertices * 16, joints * 64, vertices * 16, vertices * 16, 4];
  if (tangentStorageSizes.some((size) => !Number.isSafeInteger(size) || size > maxBuffer || size > maxStorage) ||
      16 > maxBuffer || 16 > device.limits.maxUniformBufferBindingSize ||
      20 > maxBuffer || dispatch > maxGroups) {
    throw new GltfGpuSkinningPntError('PNT tangent/gate buffers exceed this device limits');
  }
  const owned: GPUBuffer[] = [];
  let skin: GltfGpuSkinningDeformer | undefined;
  let tangentOwned: GPUBuffer[] = [];
  let tangentMatrices: GPUBuffer | undefined;
  let tangentParams: GPUBuffer | undefined;
  let tangentOutput: GPUBuffer | undefined;
  let tangentStatus: GPUBuffer | undefined;
  let tangentPipeline: GPUComputePipeline | undefined;
  let tangentBindGroup: GPUBindGroup | undefined;
  let skinGateStatus: GPUBuffer | undefined;
  let tangentGateStatus: GPUBuffer | undefined;
  let argsBuffer: GPUBuffer | undefined;
  let gateParams: GPUBuffer | undefined;
  let gatePipeline: GPUComputePipeline | undefined;
  let gateBindGroup: GPUBindGroup | undefined;
  let loss = { lost: false };
  void device.lost.then(() => { loss.lost = true; }, () => { loss.lost = true; });

  const requireSnapshot = (): Snapshot => {
    if (!snapshot) throw new GltfGpuSkinningPntError('PNT skin source snapshot was released');
    return snapshot;
  };
  const ensureDeviceAlive = (): void => {
    if (loss.lost) throw new GltfGpuSkinningPntError('GPU device lost during PNT skin setup');
  };

  try {
    // The existing P/N deformer owns its buffers. It receives the same stable snapshot.
    ensureDeviceAlive();
    skin = await createGltfGpuSkinningDeformer(device, requireSnapshot().skin, {
      maxCpuSnapshotBytes: pnCpuBytes,
    });
    ensureDeviceAlive();
    const matricesBytes = joints * 64;

    const tangentSetup = checkedErrorScopes(device, () => {
      const add = (buffer: GPUBuffer): GPUBuffer => { tangentOwned.push(buffer); return buffer; };
      const setupSnapshot = requireSnapshot();
      const baseT = createStaticBuffer(device, 'PNT base tangent vec4', setupSnapshot.tangents, STORAGE, tangentOwned);
      const jointsInput = createStaticBuffer(device, 'PNT joint indices', setupSnapshot.skin.jointIndices0, STORAGE, tangentOwned);
      const weightsInput = createStaticBuffer(device, 'PNT skin weights', setupSnapshot.skin.weights0, STORAGE, tangentOwned);
      tangentMatrices = add(device.createBuffer({
        label: 'PNT tangent joint matrices', size: matricesBytes, usage: STORAGE | COPY_DST,
      }));
      tangentOutput = add(device.createBuffer({
        label: 'PNT skinned orthogonal tangents', size: vertices * 16, usage: STORAGE | VERTEX | COPY_SRC,
      }));
      tangentStatus = add(device.createBuffer({
        label: 'PNT tangent status', size: 4, usage: STORAGE | COPY_SRC | COPY_DST,
      }));
      tangentParams = add(createStaticBuffer(device, 'PNT tangent parameters', new Int32Array([vertices, 1, 0, 0]), UNIFORM | COPY_DST, tangentOwned));
      const module = device.createShaderModule({ label: 'PNT tangent skin and orthogonalize WGSL', code: TANGENT_WGSL });
      tangentPipeline = device.createComputePipeline({
        label: 'PNT tangent skin pipeline', layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      tangentBindGroup = device.createBindGroup({
        label: 'PNT tangent skin bindings',
        layout: tangentPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: baseT } },
          { binding: 1, resource: { buffer: jointsInput } },
          { binding: 2, resource: { buffer: weightsInput } },
          { binding: 3, resource: { buffer: tangentMatrices } },
          { binding: 4, resource: { buffer: skin!.normalsBuffer } },
          { binding: 5, resource: { buffer: tangentOutput } },
          { binding: 6, resource: { buffer: tangentStatus } },
          { binding: 7, resource: { buffer: tangentParams } },
        ],
      });
    });
    await tangentSetup.errors;
    ensureDeviceAlive();

    const gateSetup = checkedErrorScopes(device, () => {
      skinGateStatus = device.createBuffer({ label: 'P/N skin status consumed by gate', size: 4, usage: STORAGE | COPY_DST });
      owned.push(skinGateStatus);
      tangentGateStatus = device.createBuffer({ label: 'T skin status consumed by gate', size: 4, usage: STORAGE | COPY_DST });
      owned.push(tangentGateStatus);
      argsBuffer = device.createBuffer({ label: 'PNT skin indirect draw args', size: 20, usage: STORAGE | INDIRECT | COPY_SRC });
      owned.push(argsBuffer);
      const indexCount = checkDrawU32(options.drawArgs.indexCount, 'drawArgs.indexCount');
      const firstIndex = checkDrawU32(options.drawArgs.firstIndex ?? 0, 'drawArgs.firstIndex');
      const baseVertex = checkDrawI32(options.drawArgs.baseVertex ?? 0, 'drawArgs.baseVertex');
      const firstInstance = checkDrawU32(options.drawArgs.firstInstance ?? 0, 'drawArgs.firstInstance');
      if (firstInstance !== 0 && !device.features?.has('indirect-first-instance')) {
        throw new GltfGpuSkinningPntError('nonzero firstInstance requires indirect-first-instance');
      }
      const bytes = new Uint8Array(new Uint32Array([indexCount, firstIndex, baseVertex >>> 0, firstInstance]).buffer);
      gateParams = createStaticBuffer(device, 'PNT skin draw parameters', bytes, UNIFORM, owned);
      const module = device.createShaderModule({ label: 'PNT skin fail-closed gate WGSL', code: GATE_WGSL });
      gatePipeline = device.createComputePipeline({
        label: 'PNT skin draw gate', layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      gateBindGroup = device.createBindGroup({
        label: 'PNT skin gate bindings',
        layout: gatePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: skinGateStatus } },
          { binding: 1, resource: { buffer: tangentGateStatus } },
          { binding: 2, resource: { buffer: argsBuffer } },
          { binding: 3, resource: { buffer: gateParams } },
        ],
      });
    });
    await gateSetup.errors;
    ensureDeviceAlive();

    let disposed = false;
    let submitting = false;
    let framePending = false;
    let disposeRequested = false;
    const disposedAll = (): void => {
      if (disposed) return;
      disposed = true;
      disposeRequested = false;
      gateBindGroup = undefined;
      gatePipeline = undefined;
      for (const buffer of owned) { try { buffer.destroy(); } catch { /* Continue. */ } }
      for (const buffer of tangentOwned) { try { buffer.destroy(); } catch { /* Continue. */ } }
      owned.length = 0;
      tangentOwned.length = 0;
      skin?.dispose();
      snapshot = undefined;
    };
    const ensureAlive = (): void => {
      if (disposed || disposeRequested) throw new GltfGpuSkinningPntError('PNT skin instance is disposed');
      if (loss.lost) throw new GltfGpuSkinningPntError('GPU device is lost');
      if (submitting || framePending) throw new GltfGpuSkinningPntError('PNT skin frame is already pending');
    };
    const indirect = argsBuffer!;
    const outputBuffers: GltfGpuSkinningPntDrawBuffers = Object.freeze({
      positions: skin.positionsBuffer,
      normals: skin.normalsBuffer,
      tangents: tangentOutput!,
    });
    return Object.freeze({
      vertexCount: vertices,
      jointCount: joints,
      cpuSnapshotBytes: retainedCpuBytes,
      get retainedCpuSnapshotBytes(): number { return snapshot ? retainedCpuBytes : 0; },
      drawBuffers: outputBuffers,
      indirectArgsBuffer: indirect,
      beginFrame(jointMatrices: ArrayLike<number>): GltfGpuSkinningPntEncoderFrame {
        ensureAlive();
        framePending = true;
        let frameParity: 1 | -1 = 1;
        try {
          const pose = poseMatrices(requireSnapshot(), jointMatrices);
          if (pose.parity < 0 && !allowUniformNegativeParity) {
            throw new GltfGpuSkinningPntError('negative joint transform parity requires allowUniformNegativeParity: true');
          }
          frameParity = pose.parity;
          skin!.updatePose(pose.matrices);
          tangentMatricesUpdate(device, tangentMatrices!, tangentStatus!, tangentParams!, pose.matrices, pose.parity);
        } catch (error) {
          framePending = false;
          if (disposeRequested) disposedAll();
          throw error;
        }

        let state: 'prepared' | 'encoded' | 'drawing' | 'drawn' | 'failed' | 'aborted' | 'submitted' = 'prepared';
        const ensureFrameAlive = (): void => {
          if (disposed) throw new GltfGpuSkinningPntError('PNT skin instance is disposed');
          if (loss.lost) throw new GltfGpuSkinningPntError('GPU device is lost');
          if (!framePending) throw new GltfGpuSkinningPntError('PNT skin frame is no longer active');
        };
        const releaseFrame = (): void => {
          framePending = false;
          if (disposeRequested) disposedAll();
        };
        return Object.freeze({
          parity: frameParity,
          frontFace: frameParity < 0 ? 'cw' as const : 'ccw' as const,
          encode(encoder: GPUCommandEncoder): void {
            ensureFrameAlive();
            if (state !== 'prepared') throw new GltfGpuSkinningPntError('PNT frame encode() must be called exactly once before draw()');
            if (!encoder || typeof encoder !== 'object') throw new GltfGpuSkinningPntError('a caller-owned GPUCommandEncoder is required');
            try {
              skin!.encode(encoder);
              skin!.copyValidationStatus(encoder, skinGateStatus!);
              const tangentPass = encoder.beginComputePass({ label: 'skin and orthogonalize tangent frame' });
              tangentPass.setPipeline(tangentPipeline!);
              tangentPass.setBindGroup(0, tangentBindGroup!);
              tangentPass.dispatchWorkgroups(dispatch);
              tangentPass.end();
              encoder.copyBufferToBuffer(tangentStatus!, 0, tangentGateStatus!, 0, 4);
              const gatePass = encoder.beginComputePass({ label: 'fail-closed PNT skin draw gate' });
              gatePass.setPipeline(gatePipeline!);
              gatePass.setBindGroup(0, gateBindGroup!);
              gatePass.dispatchWorkgroups(1);
              gatePass.end();
              state = 'encoded';
            } catch (error) {
              state = 'failed';
              throw error;
            }
          },
          draw(pass: GPURenderPassEncoder, setupDrawState: (
            pass: GltfGpuMorphPntPassSetup,
            buffers: GltfGpuSkinningPntDrawBuffers,
            frontFace?: 'ccw' | 'cw',
          ) => void): void {
            ensureFrameAlive();
            if (state !== 'encoded') throw new GltfGpuSkinningPntError('PNT frame draw() requires a successful encode()');
            if (!pass || typeof pass !== 'object' || typeof setupDrawState !== 'function') {
              state = 'failed';
              throw new GltfGpuSkinningPntError('a caller-owned render pass and setupDrawState are required');
            }
            state = 'drawing';
            try {
              setupDrawState(passFacade(pass), outputBuffers, frameParity < 0 ? 'cw' : 'ccw');
              pass.drawIndexedIndirect(indirect, 0);
              state = 'drawn';
            } catch (error) {
              state = 'failed';
              throw error;
            }
          },
          markSubmitted(): void {
            ensureFrameAlive();
            if (state !== 'drawn') throw new GltfGpuSkinningPntError('PNT frame must be encoded and drawn before markSubmitted()');
            state = 'submitted';
            releaseFrame();
          },
          markSubmittedAfterExternalDraw(): void {
            ensureFrameAlive();
            if (state !== 'encoded') {
              throw new GltfGpuSkinningPntError('external-gate commit requires an encoded PNT frame with no local draw');
            }
            state = 'submitted';
            releaseFrame();
          },
          abort(): void {
            if (state === 'submitted' || state === 'aborted') return;
            if (state === 'drawing') throw new GltfGpuSkinningPntError('cannot abort a PNT frame from its draw callback');
            if (!framePending) return;
            state = 'aborted';
            releaseFrame();
          },
        });
      },
      submitFrame(
        jointMatrices: ArrayLike<number>,
        renderPass: GPURenderPassDescriptor,
        setupDrawState: (
          pass: GltfGpuMorphPntPassSetup,
          buffers: GltfGpuSkinningPntDrawBuffers,
          frontFace?: 'ccw' | 'cw',
        ) => void,
      ): void {
        ensureAlive();
        if (!renderPass || typeof renderPass !== 'object' || typeof setupDrawState !== 'function') {
          throw new GltfGpuSkinningPntError('renderPass and setupDrawState are required');
        }
        submitting = true;
        try {
          const pose = poseMatrices(requireSnapshot(), jointMatrices);
          if (pose.parity < 0 && !allowUniformNegativeParity) {
            throw new GltfGpuSkinningPntError('uniform negative parity requires allowUniformNegativeParity: true');
          }
          skin!.updatePose(pose.matrices);
          tangentMatricesUpdate(device, tangentMatrices!, tangentStatus!, tangentParams!, pose.matrices, pose.parity);
          const encoder = device.createCommandEncoder({ label: 'PNT skin frame' });
          skin!.encode(encoder);
          skin!.copyValidationStatus(encoder, skinGateStatus!);
          const tangentPass = encoder.beginComputePass({ label: 'skin and orthogonalize tangent frame' });
          tangentPass.setPipeline(tangentPipeline!);
          tangentPass.setBindGroup(0, tangentBindGroup!);
          tangentPass.dispatchWorkgroups(dispatch);
          tangentPass.end();
          encoder.copyBufferToBuffer(tangentStatus!, 0, tangentGateStatus!, 0, 4);
          const gatePass = encoder.beginComputePass({ label: 'fail-closed PNT skin draw gate' });
          gatePass.setPipeline(gatePipeline!);
          gatePass.setBindGroup(0, gateBindGroup!);
          gatePass.dispatchWorkgroups(1);
          gatePass.end();
          const render = encoder.beginRenderPass(renderPass);
          try {
            setupDrawState(passFacade(render), outputBuffers, pose.parity < 0 ? 'cw' : 'ccw');
            render.drawIndexedIndirect(indirect, 0);
          } finally {
            render.end();
          }
          device.queue.submit([encoder.finish()]);
        } finally {
          submitting = false;
          if (disposeRequested) disposedAll();
        }
      },
      dispose(): void {
        if (disposed || disposeRequested) return;
        if (submitting || framePending) { disposeRequested = true; return; }
        disposedAll();
      },
    });
  } catch (error) {
    snapshot = undefined;
    gateBindGroup = undefined;
    gatePipeline = undefined;
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* Continue rollback. */ } }
    for (const buffer of tangentOwned) { try { buffer.destroy(); } catch { /* Continue rollback. */ } }
    skin?.dispose();
    if (error instanceof GltfGpuSkinningPntError) throw error;
    throw new GltfGpuSkinningPntError(error instanceof Error ? error.message : String(error));
  }
}

function tangentMatricesUpdate(
  device: GPUDevice,
  matricesBuffer: GPUBuffer,
  status: GPUBuffer,
  params: GPUBuffer,
  matrices: Float32Array,
  parity: 1 | -1,
): void {
  device.queue.writeBuffer(
    matricesBuffer,
    0,
    new Uint8Array(matrices.buffer as ArrayBuffer, matrices.byteOffset, matrices.byteLength),
  );
  device.queue.writeBuffer(status, 0, new Uint32Array([0]));
  device.queue.writeBuffer(params, 4, new Int32Array([parity]));
}

function passFacade(pass: GPURenderPassEncoder): GltfGpuMorphPntPassSetup {
  return {
    setPipeline: (pipeline) => pass.setPipeline(pipeline),
    setBindGroup: (index, bindGroup, offsets) => pass.setBindGroup(index, bindGroup, offsets),
    setVertexBuffer: (slot, buffer, offset, size) => pass.setVertexBuffer(slot, buffer, offset, size),
    setIndexBuffer: (buffer, format, offset, size) => pass.setIndexBuffer(buffer, format, offset, size),
    setViewport: (x, y, w, h, minDepth, maxDepth) => pass.setViewport(x, y, w, h, minDepth, maxDepth),
    setScissorRect: (x, y, w, h) => pass.setScissorRect(x, y, w, h),
    setStencilReference: (reference) => pass.setStencilReference(reference),
    setBlendConstant: (color) => pass.setBlendConstant(color),
  };
}
