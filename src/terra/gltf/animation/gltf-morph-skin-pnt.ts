import {
  createGltfGpuMorphDeformer,
  prepareGltfGpuMorphSource,
  validateGltfGpuMorphWeights,
  type GltfGpuMorphDeformer,
  type GltfGpuMorphLimits,
} from './gltf-morph-gpu.ts';
import { estimateGltfGpuMorphInstanceBufferBytes } from './gltf-morph-instance.ts';
import {
  createGltfGpuMorphPntFailClosedGate,
  type GltfGpuMorphPntFailClosedGate,
  type GltfGpuMorphPntFailClosedFrame,
  type GltfGpuMorphPntDrawBuffers,
  type GltfGpuMorphPntPassSetup,
} from './gltf-morph-pnt-fail-closed.ts';
import { skinPntAttributesCpu, type GltfGpuSkinningPntSource } from './gltf-skinning-pnt.ts';
import type { PreparedGltfGpuMorphSkinPntPrimitive } from './gltf-morph-skin-pnt-gltf-adapter.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const VERTEX = 0x20;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const GATE_BYTES = 44;
const MAX_U32 = 0xffffffff;
const MAX_F32 = 3.402823e38;
const MAX_POSE_VALIDATOR_CPU_BYTES = 128 * 1024 * 1024;
const DEFAULT_POSE_VALIDATOR_CPU_BYTES = MAX_POSE_VALIDATOR_CPU_BYTES;

export class GltfGpuMorphSkinPntError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuMorphSkinPntError';
  }
}

export interface GltfGpuMorphSkinPntInstanceOptions {
  /** Aggregate exact fixed GPU buffer cap, including morph, skin stages and indirect gate. */
  readonly maxInstanceGpuBytes?: number;
  readonly maxVertices?: number;
  readonly maxTargets?: number;
}

export interface GltfGpuMorphSkinPntDrawBuffers extends GltfGpuMorphPntDrawBuffers {}

/**
 * Exact fixed-buffer allocation for one morph→skin P/N/T instance, including
 * its fail-closed indirect gate. This excludes caller-owned input buffers,
 * CPU snapshots and driver allocation overhead.
 */
export function estimateGltfGpuMorphSkinPntFixedBufferBytes(
  vertexCount: number,
  targetCount: number,
  jointCount: number,
): number {
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > MAX_U32) {
    throw new GltfGpuMorphSkinPntError('vertexCount must be a positive u32 integer');
  }
  if (!Number.isSafeInteger(targetCount) || targetCount < 0 || targetCount > MAX_U32) {
    throw new GltfGpuMorphSkinPntError('targetCount must be a non-negative u32 integer');
  }
  if (!Number.isSafeInteger(jointCount) || jointCount < 1 || jointCount > 256) {
    throw new GltfGpuMorphSkinPntError('jointCount must be in [1, 256]');
  }
  const morphBytes = estimateGltfGpuMorphInstanceBufferBytes(vertexCount, targetCount);
  const skinBytes = vertexCount * 48 * 2 + jointCount * 64 + 4 + 16;
  const total = morphBytes + skinBytes + GATE_BYTES;
  if (!Number.isSafeInteger(total)) {
    throw new GltfGpuMorphSkinPntError('aggregate morph+skin fixed buffer size exceeds safe integer range');
  }
  return total;
}

export interface GltfGpuMorphSkinPntFrame {
  /** Encode morph, skin, status aggregation and indirect gate in the caller's shared encoder. */
  encode(encoder: GPUCommandEncoder): void;
  /** Record this primitive's gated indexed draw in a render pass from the same encoder. */
  draw(
    renderPass: GPURenderPassEncoder,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
  ): void;
  /** Call after queue.submit for the encoder containing this frame. */
  commit(): void;
  /** Call after discarding the encoder containing this frame. */
  cancel(): void;
}

export type GltfGpuMorphSkinPntPassRole = 'shadow' | 'color';
export type GltfGpuMorphSkinPntCascadePassRole = 'color' | `shadow-cascade-${number}`;
type GltfGpuMorphSkinPntInternalPassRole = GltfGpuMorphSkinPntPassRole | `shadow-cascade-${number}`;

function isValidDeclaredPassRoles(roles: readonly GltfGpuMorphSkinPntInternalPassRole[]): boolean {
  if (roles.length === 2 && roles[0] === 'shadow' && roles[1] === 'color') return true;
  if (roles.length < 2 || roles.length > 5 || roles[roles.length - 1] !== 'color') return false;
  for (let index = 0; index < roles.length - 1; index += 1) {
    if (roles[index] !== 'shadow-cascade-' + index) return false;
  }
  return true;
}

export interface GltfGpuMorphSkinPntMultiPassFrame {
  /** Encode the shared morph, skin, validity status, and indirect args once. */
  encode(encoder: GPUCommandEncoder): void;
  /** Record exactly one draw for each of the declared roles, in either order. */
  drawPass(
    role: GltfGpuMorphSkinPntPassRole,
    renderPass: GPURenderPassEncoder,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
  ): void;
  /** Commit only after the encoder containing both role draws has been submitted. */
  commit(): void;
  /** Cancel only after discarding the encoder containing any partial work. */
  cancel(): void;
}

/** One shared PNT pose used for one to four cascade shadow draws plus one color draw. */
export interface GltfGpuMorphSkinPntCascadedFrame {
  encode(encoder: GPUCommandEncoder): void;
  drawPass(
    role: GltfGpuMorphSkinPntCascadePassRole,
    renderPass: GPURenderPassEncoder,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
  ): void;
  commit(): void;
  cancel(): void;
}

export interface GltfGpuMorphSkinPntInstance {
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly fixedGpuBufferBytes: number;
  readonly drawBuffers: GltfGpuMorphSkinPntDrawBuffers;
  readonly indirectArgsBuffer: GPUBuffer;
  /**
   * Reserve this instance for one paired pose. Each instance owns reusable pose
   * buffers, so only one token may be open per instance. Encode every token
   * before opening the shared render pass; then draw tokens in that pass, submit
   * once, and commit each. On any failure discard the encoder before cancel().
   */
  beginFrame(weights: ArrayLike<number>, jointMatrices: ArrayLike<number>): GltfGpuMorphSkinPntFrame;
  /**
   * Reserve one pose for exactly two pass roles: one 'shadow' and one 'color'.
   * Both use the same computed P/N/T buffers and same indirect validity args.
   * Encode once, record each role once (either order), submit one encoder, then
   * commit. The ordinary beginFrame() remains single-draw.
   */
  beginMultiPassFrame(
    weights: ArrayLike<number>,
    jointMatrices: ArrayLike<number>,
  ): GltfGpuMorphSkinPntMultiPassFrame;
  /**
   * Reserve one pose for 1–4 uniquely named shadow-cascade roles plus one color
   * role. Draw 'shadow-cascade-0'..N-1 and 'color' exactly once in one encoder.
   */
  beginCascadedFrame(
    weights: ArrayLike<number>,
    jointMatrices: ArrayLike<number>,
    cascadeCount: number,
  ): GltfGpuMorphSkinPntCascadedFrame;
  /** Convenience path that creates and submits a private encoder for this instance. */
  submitFrame(
    weights: ArrayLike<number>,
    jointMatrices: ArrayLike<number>,
    renderPass: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
  ): void;
  /** Caller owns the original GLB and material/index buffers. Outputs are overwritten by each later submission. */
  dispose(): void;
}

interface LossState { lost: boolean; }
const sharedArrayBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;

function isSharedBuffer(buffer: ArrayBufferLike): boolean {
  if (!sharedArrayBufferByteLength) return false;
  try {
    sharedArrayBufferByteLength.call(buffer);
    return true;
  } catch {
    return false;
  }
}

interface SkinStage {
  readonly buffers: GltfGpuMorphSkinPntDrawBuffers;
  readonly status: GPUBuffer;
  updatePose(matrices: Float32Array): void;
  encode(encoder: GPUCommandEncoder): void;
  dispose(): void;
}

const PN_WGSL = `
struct Vec4Buffer { values: array<vec4<f32>> };
struct U32Vec4Buffer { values: array<vec4<u32>> };
struct MatrixBuffer { values: array<mat4x4<f32>> };
struct Params { vertexCount: u32, jointCount: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> morphPositions: Vec4Buffer;
@group(0) @binding(1) var<storage, read> morphNormals: Vec4Buffer;
@group(0) @binding(2) var<storage, read> joints0: U32Vec4Buffer;
@group(0) @binding(3) var<storage, read> weights0: Vec4Buffer;
@group(0) @binding(4) var<storage, read> jointMatrices: MatrixBuffer;
@group(0) @binding(5) var<storage, read_write> outputPositions: Vec4Buffer;
@group(0) @binding(6) var<storage, read_write> outputNormals: Vec4Buffer;
@group(0) @binding(7) var<storage, read_write> skinStatus: atomic<u32>;
@group(0) @binding(8) var<uniform> params: Params;

fn finite3(value: vec3<f32>) -> bool { return all(abs(value) <= vec3<f32>(${MAX_F32})); }
fn det3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 { return dot(a, cross(b, c)); }
fn failVertex(vertex: u32, code: u32) {
  atomicOr(&skinStatus, code);
  outputPositions.values[vertex] = vec4<f32>(0.0);
  outputNormals.values[vertex] = vec4<f32>(0.0);
}
fn normalizeStable(value: vec3<f32>) -> vec4<f32> {
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!(scale > 1.0e-20 / 1.732051) || !finite3(value)) { return vec4<f32>(0.0); }
  var scaled = value;
  if (scale > 1.0e19) { scaled = value * 2.710505431213761e-20; }
  else { scaled = value / scale; }
  let lengthScaled = length(scaled);
  if (!(lengthScaled > 0.0) || !(abs(lengthScaled) <= ${MAX_F32})) { return vec4<f32>(0.0); }
  if (scale <= 1.0e19 && scale <= 1.0e-20 / lengthScaled) { return vec4<f32>(0.0); }
  return vec4<f32>(scaled / lengthScaled, 1.0);
}
@compute @workgroup_size(64)
fn skinPn(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }
  let sourcePosition = morphPositions.values[vertex].xyz;
  let sourceNormal = morphNormals.values[vertex].xyz;
  if (!finite3(sourcePosition) || !finite3(sourceNormal)) { failVertex(vertex, 1u); return; }
  let jointIndices = joints0.values[vertex];
  let influenceWeights = weights0.values[vertex];
  var blend = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  var totalWeight = 0.0;
  for (var k = 0u; k < 4u; k += 1u) {
    let weight = influenceWeights[k];
    if (!(weight >= 0.0) || !(abs(weight) <= ${MAX_F32})) { failVertex(vertex, 1u); return; }
    if (weight > 0.0) {
      let joint = jointIndices[k];
      if (joint >= params.jointCount) { failVertex(vertex, 1u); return; }
      let matrix = jointMatrices.values[joint];
      if (!all(abs(matrix[0]) <= vec4<f32>(${MAX_F32})) ||
          !all(abs(matrix[1]) <= vec4<f32>(${MAX_F32})) ||
          !all(abs(matrix[2]) <= vec4<f32>(${MAX_F32})) ||
          !all(abs(matrix[3]) <= vec4<f32>(${MAX_F32})) ||
          matrix[0].w != 0.0 || matrix[1].w != 0.0 || matrix[2].w != 0.0 || matrix[3].w != 1.0) {
        failVertex(vertex, 1u); return;
      }
      let scale = max(max(max(abs(matrix[0].x), abs(matrix[0].y)), abs(matrix[0].z)),
                  max(max(max(abs(matrix[1].x), abs(matrix[1].y)), abs(matrix[1].z)),
                  max(max(abs(matrix[2].x), abs(matrix[2].y)), abs(matrix[2].z))));
      let determinant = det3(matrix[0].xyz, matrix[1].xyz, matrix[2].xyz);
      if (!(scale >= 1.0e-8 && scale <= 1.0e12) ||
          !(determinant > 1.0e-3 * scale * scale * scale) ||
          !(abs(determinant) <= ${MAX_F32})) { failVertex(vertex, 2u); return; }
      blend[0] = blend[0] + matrix[0] * weight;
      blend[1] = blend[1] + matrix[1] * weight;
      blend[2] = blend[2] + matrix[2] * weight;
      blend[3] = blend[3] + matrix[3] * weight;
      totalWeight += weight;
    }
  }
  if (!(totalWeight > 0.0) || !(abs(totalWeight - 1.0) <= 1.0e-3)) { failVertex(vertex, 1u); return; }
  blend[0] = blend[0] / totalWeight;
  blend[1] = blend[1] / totalWeight;
  blend[2] = blend[2] / totalWeight;
  blend[3] = blend[3] / totalWeight;
  let a = blend[0].xyz;
  let b = blend[1].xyz;
  let c = blend[2].xyz;
  let scale = max(max(max(abs(a.x), abs(a.y)), abs(a.z)),
              max(max(max(abs(b.x), abs(b.y)), abs(b.z)),
                  max(max(abs(c.x), abs(c.y)), abs(c.z))));
  let determinant = det3(a, b, c);
  if (!(scale >= 1.0e-8 && scale <= 1.0e12) ||
      !(determinant > 1.0e-3 * scale * scale * scale) ||
      !(abs(determinant) <= ${MAX_F32})) { failVertex(vertex, 2u); return; }

  let position = (blend * vec4<f32>(sourcePosition, 1.0)).xyz;
  if (!finite3(position)) { failVertex(vertex, 1u); return; }
  let co0 = cross(b, c);
  let co1 = cross(c, a);
  let co2 = cross(a, b);
  let transformedNormal = (co0 * sourceNormal.x + co1 * sourceNormal.y + co2 * sourceNormal.z) / determinant;
  let normalized = normalizeStable(transformedNormal);
  if (normalized.w == 0.0) { failVertex(vertex, 2u); return; }
  outputPositions.values[vertex] = vec4<f32>(position, 1.0);
  outputNormals.values[vertex] = vec4<f32>(normalized.xyz, 0.0);
}
`;

const T_WGSL = `
struct Vec4Buffer { values: array<vec4<f32>> };
struct U32Vec4Buffer { values: array<vec4<u32>> };
struct MatrixBuffer { values: array<mat4x4<f32>> };
struct Params { vertexCount: u32, jointCount: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> baseTangents: Vec4Buffer;
@group(0) @binding(1) var<storage, read> joints0: U32Vec4Buffer;
@group(0) @binding(2) var<storage, read> weights0: Vec4Buffer;
@group(0) @binding(3) var<storage, read> jointMatrices: MatrixBuffer;
@group(0) @binding(4) var<storage, read> skinnedNormals: Vec4Buffer;
@group(0) @binding(5) var<storage, read_write> outputTangents: Vec4Buffer;
@group(0) @binding(6) var<storage, read_write> skinStatus: atomic<u32>;
@group(0) @binding(7) var<uniform> params: Params;
fn finite3(value: vec3<f32>) -> bool { return all(abs(value) <= vec3<f32>(${MAX_F32})); }
fn det3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 { return dot(a, cross(b, c)); }
fn failVertex(vertex: u32, handedness: f32, code: u32) {
  atomicOr(&skinStatus, code);
  outputTangents.values[vertex] = vec4<f32>(0.0, 0.0, 0.0, handedness);
}
fn normalizeStable(value: vec3<f32>) -> vec4<f32> {
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!(scale > 1.0e-15 / 1.732051) || !finite3(value)) { return vec4<f32>(0.0); }
  var scaled = value;
  if (scale > 1.0e19) { scaled = value * 2.710505431213761e-20; }
  else { scaled = value / scale; }
  let lengthScaled = length(scaled);
  if (!(lengthScaled > 0.0) || !(abs(lengthScaled) <= ${MAX_F32})) { return vec4<f32>(0.0); }
  if (scale <= 1.0e19 && scale <= 1.0e-15 / lengthScaled) { return vec4<f32>(0.0); }
  return vec4<f32>(scaled / lengthScaled, 1.0);
}
@compute @workgroup_size(64)
fn skinTangent(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }
  let tangent = baseTangents.values[vertex];
  if (!finite3(tangent.xyz) || !(tangent.w == -1.0 || tangent.w == 1.0)) {
    failVertex(vertex, 1.0, 1u); return;
  }
  let jointIndices = joints0.values[vertex];
  let influenceWeights = weights0.values[vertex];
  var blend = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  var totalWeight = 0.0;
  for (var k = 0u; k < 4u; k += 1u) {
    let weight = influenceWeights[k];
    if (weight > 0.0) {
      let joint = jointIndices[k];
      if (joint >= params.jointCount) { failVertex(vertex, tangent.w, 1u); return; }
      let matrix = jointMatrices.values[joint];
      let scale = max(max(max(abs(matrix[0].x), abs(matrix[0].y)), abs(matrix[0].z)),
                  max(max(max(abs(matrix[1].x), abs(matrix[1].y)), abs(matrix[1].z)),
                  max(max(abs(matrix[2].x), abs(matrix[2].y)), abs(matrix[2].z))));
      let determinant = det3(matrix[0].xyz, matrix[1].xyz, matrix[2].xyz);
      if (!(scale >= 1.0e-8 && scale <= 1.0e12) ||
          !(determinant > 1.0e-3 * scale * scale * scale) ||
          !(abs(determinant) <= ${MAX_F32})) { failVertex(vertex, tangent.w, 2u); return; }
      blend[0] = blend[0] + matrix[0] * weight;
      blend[1] = blend[1] + matrix[1] * weight;
      blend[2] = blend[2] + matrix[2] * weight;
      blend[3] = blend[3] + matrix[3] * weight;
      totalWeight += weight;
    }
  }
  if (!(totalWeight > 0.0) || !(abs(totalWeight - 1.0) <= 1.0e-3)) {
    failVertex(vertex, tangent.w, 1u); return;
  }
  blend[0] = blend[0] / totalWeight;
  blend[1] = blend[1] / totalWeight;
  blend[2] = blend[2] / totalWeight;
  blend[3] = blend[3] / totalWeight;
  let a = blend[0].xyz;
  let b = blend[1].xyz;
  let c = blend[2].xyz;
  let scale = max(max(max(abs(a.x), abs(a.y)), abs(a.z)),
              max(max(max(abs(b.x), abs(b.y)), abs(b.z)),
                  max(max(abs(c.x), abs(c.y)), abs(c.z))));
  let determinant = det3(a, b, c);
  if (!(scale >= 1.0e-8 && scale <= 1.0e12) ||
      !(determinant > 1.0e-3 * scale * scale * scale) ||
      !(abs(determinant) <= ${MAX_F32})) { failVertex(vertex, tangent.w, 2u); return; }
  let normal = skinnedNormals.values[vertex].xyz;
  let transformed = (blend * vec4<f32>(tangent.xyz, 0.0)).xyz;
  let projected = transformed - normal * dot(normal, transformed);
  let normalized = normalizeStable(projected);
  if (normalized.w == 0.0) { failVertex(vertex, tangent.w, 4u); return; }
  outputTangents.values[vertex] = vec4<f32>(normalized.xyz, tangent.w);
}
`;

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) {
    throw new GltfGpuMorphSkinPntError(label + ' must be a positive safe integer');
  }
  return result;
}

interface SkinPoseValidationSource {
  readonly vertexCount: number;
  readonly jointIndices0: Uint32Array;
  readonly weights0: Float32Array;
  readonly jointCount: number;
}
type PoseValidationSource = GltfGpuSkinningPntSource | SkinPoseValidationSource;

function validatePoseMatrices(
  source: PoseValidationSource,
  matrices: ArrayLike<number>,
  staticInfluencesValidated = false,
): Float32Array {
  const expected = source.jointCount * 16;
  if (matrices === null || typeof matrices !== 'object' || matrices.length !== expected) {
    throw new GltfGpuMorphSkinPntError('jointMatrices must contain jointCount column-major MAT4 values');
  }
  const copy = new Float32Array(expected);
  for (let i = 0; i < expected; i += 1) {
    const value = matrices[i]!;
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new GltfGpuMorphSkinPntError('jointMatrices must contain finite Float32 values');
    }
    copy[i] = rounded;
  }
  for (let joint = 0; joint < source.jointCount; joint += 1) {
    const o = joint * 16;
    if (copy[o + 3] !== 0 || copy[o + 7] !== 0 || copy[o + 11] !== 0 || copy[o + 15] !== 1) {
      throw new GltfGpuMorphSkinPntError('jointMatrices[' + joint + '] must be affine');
    }
    const a = [copy[o]!, copy[o + 1]!, copy[o + 2]!];
    const b = [copy[o + 4]!, copy[o + 5]!, copy[o + 6]!];
    const c = [copy[o + 8]!, copy[o + 9]!, copy[o + 10]!];
    const scale = Math.max(...a.map(Math.abs), ...b.map(Math.abs), ...c.map(Math.abs));
    const det = a[0]! * (b[1]! * c[2]! - b[2]! * c[1]!) -
      b[0]! * (a[1]! * c[2]! - a[2]! * c[1]!) +
      c[0]! * (a[1]! * b[2]! - a[2]! * b[1]!);
    if (!(scale >= 1e-8 && scale <= 1e12) || !(det > 1e-3 * scale ** 3) || !Number.isFinite(det)) {
      throw new GltfGpuMorphSkinPntError('negative, singular, or ill-conditioned joint transforms are unsupported');
    }
  }
  const vertexCount = 'vertexCount' in source ? source.vertexCount : source.positions.length / 3;
  const blend = new Float64Array(9);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const at = vertex * 4;
    blend.fill(0);
    let sum = 0;
    for (let influence = 0; influence < 4; influence += 1) {
      const weight = source.weights0[at + influence]!;
      if (!staticInfluencesValidated && (!(weight >= 0) || !Number.isFinite(weight))) {
        throw new GltfGpuMorphSkinPntError('source weights are invalid');
      }
      if (weight === 0) continue;
      const joint = source.jointIndices0[at + influence]!;
      if (!staticInfluencesValidated && joint >= source.jointCount) {
        throw new GltfGpuMorphSkinPntError('source joint index is out of range');
      }
      const o = joint * 16;
      for (let column = 0; column < 3; column += 1) for (let row = 0; row < 3; row += 1) {
        blend[column * 3 + row] += copy[o + column * 4 + row]! * weight;
      }
      sum += weight;
    }
    if (!staticInfluencesValidated && Math.abs(sum - 1) > 1e-3) {
      throw new GltfGpuMorphSkinPntError('source weights must sum to one');
    }
    for (let i = 0; i < blend.length; i += 1) blend[i] /= sum;
    const a0 = blend[0]!, a1 = blend[1]!, a2 = blend[2]!;
    const b0 = blend[3]!, b1 = blend[4]!, b2 = blend[5]!;
    const c0 = blend[6]!, c1 = blend[7]!, c2 = blend[8]!;
    const scale = Math.max(Math.abs(a0), Math.abs(a1), Math.abs(a2), Math.abs(b0), Math.abs(b1),
      Math.abs(b2), Math.abs(c0), Math.abs(c1), Math.abs(c2));
    const det = a0 * (b1 * c2 - b2 * c1) -
      b0 * (a1 * c2 - a2 * c1) +
      c0 * (a1 * b2 - a2 * b1);
    if (!(scale >= 1e-8 && scale <= 1e12) || !(det > 1e-3 * scale ** 3) || !Number.isFinite(det)) {
      throw new GltfGpuMorphSkinPntError('weighted joint transform is negative, singular, or ill-conditioned at vertex ' + vertex);
    }
  }
  return copy;
}

function staticBuffer(device: GPUDevice, label: string, data: ArrayBufferView, usage: number, owned: GPUBuffer[]): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(4, data.byteLength), usage, mappedAtCreation: true });
  owned.push(buffer);
  try {
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
    buffer.unmap();
    return buffer;
  } catch (error) {
    try { if (buffer.mapState === 'mapped') buffer.unmap(); } catch { /* Preserve primary error. */ }
    try { buffer.destroy(); } catch { /* Preserve primary error. */ }
    throw error;
  }
}

function createScope(device: GPUDevice): { pop(): Promise<readonly (GPUError | null)[]> } {
  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const pop = Promise.resolve(device.popErrorScope());
    void pop.catch(() => {});
    throw error;
  }
  let active = true;
  return {
    pop(): Promise<readonly (GPUError | null)[]> {
      if (!active) throw new GltfGpuMorphSkinPntError('GPU setup scope was already popped');
      active = false;
      const validation = Promise.resolve(device.popErrorScope());
      const oom = Promise.resolve(device.popErrorScope());
      return Promise.all([validation, oom]);
    },
  };
}

async function createSkinStage(
  device: GPUDevice,
  prepared: PreparedGltfGpuMorphSkinPntPrimitive,
  morpher: GltfGpuMorphDeformer,
  loss: LossState,
  maxBytes: number,
): Promise<SkinStage> {
  const source = prepared.source;
  const vertices = morpher.vertexCount;
  const joints = source.jointCount;
  const workgroups = Math.ceil(vertices / WORKGROUP_SIZE);
  if (workgroups > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new GltfGpuMorphSkinPntError('vertex count exceeds device dispatch limit');
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 8) {
    throw new GltfGpuMorphSkinPntError('morph+skin requires eight storage buffers per compute stage');
  }
  const outputBytes = vertices * 16;
  const skinBytes = vertices * 48 * 2 + joints * 64 + 4 + 16;
  if (!Number.isSafeInteger(skinBytes) || skinBytes > maxBytes) {
    throw new GltfGpuMorphSkinPntError('skin stage buffers exceed aggregate instance budget');
  }
  for (const [label, size] of [
    ['skin stage output', outputBytes],
    ['skin tangent input', source.tangents.byteLength],
    ['skin joints', source.jointIndices0.byteLength],
    ['skin weights', source.weights0.byteLength],
    ['skin joint matrices', joints * 64],
  ] as const) {
    if (!Number.isSafeInteger(size) || size > device.limits.maxBufferSize || size > device.limits.maxStorageBufferBindingSize) {
      throw new GltfGpuMorphSkinPntError(label + ' exceeds device buffer limits');
    }
  }

  const owned: GPUBuffer[] = [];
  let scope: ReturnType<typeof createScope> | undefined;
  try {
    scope = createScope(device);
    const tangentsInput = staticBuffer(device, 'morph+skin base tangents', source.tangents, STORAGE, owned);
    const jointsInput = staticBuffer(device, 'morph+skin JOINTS_0', source.jointIndices0, STORAGE, owned);
    const weightsInput = staticBuffer(device, 'morph+skin WEIGHTS_0', source.weights0, STORAGE, owned);
    const matrices = device.createBuffer({ label: 'morph+skin joint matrices', size: joints * 64, usage: STORAGE | COPY_DST });
    owned.push(matrices);
    const positions = device.createBuffer({ label: 'morph+skin output positions', size: outputBytes, usage: STORAGE | VERTEX | COPY_SRC });
    owned.push(positions);
    const normals = device.createBuffer({ label: 'morph+skin output normals', size: outputBytes, usage: STORAGE | VERTEX | COPY_SRC });
    owned.push(normals);
    const tangents = device.createBuffer({ label: 'morph+skin output tangents', size: outputBytes, usage: STORAGE | VERTEX | COPY_SRC });
    owned.push(tangents);
    const status = device.createBuffer({ label: 'morph+skin validation status', size: 4, usage: STORAGE | COPY_DST | COPY_SRC });
    owned.push(status);
    const params = staticBuffer(device, 'morph+skin dispatch parameters', new Uint32Array([vertices, joints, 0, 0]), UNIFORM, owned);
    const pnModule = device.createShaderModule({ label: 'morph then skin POSITION/NORMAL WGSL', code: PN_WGSL });
    const tangentModule = device.createShaderModule({ label: 'morph then skin tangent WGSL', code: T_WGSL });
    const pnPipeline = device.createComputePipeline({
      label: 'morph then skin POSITION/NORMAL pipeline',
      layout: 'auto',
      compute: { module: pnModule, entryPoint: 'skinPn' },
    });
    const tangentPipeline = device.createComputePipeline({
      label: 'morph then skin tangent pipeline',
      layout: 'auto',
      compute: { module: tangentModule, entryPoint: 'skinTangent' },
    });
    const pnBindGroup = device.createBindGroup({
      label: 'morph then skin POSITION/NORMAL bindings',
      layout: pnPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: morpher.positionsBuffer } },
        { binding: 1, resource: { buffer: morpher.normalsBuffer } },
        { binding: 2, resource: { buffer: jointsInput } },
        { binding: 3, resource: { buffer: weightsInput } },
        { binding: 4, resource: { buffer: matrices } },
        { binding: 5, resource: { buffer: positions } },
        { binding: 6, resource: { buffer: normals } },
        { binding: 7, resource: { buffer: status } },
        { binding: 8, resource: { buffer: params } },
      ],
    });
    const tangentBindGroup = device.createBindGroup({
      label: 'morph then skin tangent bindings',
      layout: tangentPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: tangentsInput } },
        { binding: 1, resource: { buffer: jointsInput } },
        { binding: 2, resource: { buffer: weightsInput } },
        { binding: 3, resource: { buffer: matrices } },
        { binding: 4, resource: { buffer: normals } },
        { binding: 5, resource: { buffer: tangents } },
        { binding: 6, resource: { buffer: status } },
        { binding: 7, resource: { buffer: params } },
      ],
    });

    const scopeErrors = scope.pop();
    scope = undefined;
    const errors = await scopeErrors;
    if (errors.some((error) => error !== null)) {
      const first = errors.find((error) => error !== null)!;
      throw new GltfGpuMorphSkinPntError('GPU skin stage setup failed: ' + first.message);
    }
    if (loss.lost) throw new GltfGpuMorphSkinPntError('GPU device was lost during morph+skin setup');
    const modules = await Promise.all([pnModule.getCompilationInfo(), tangentModule.getCompilationInfo()]);
    const diagnostics = modules.flatMap((info) => info.messages).filter((message) => message.type === 'error');
    if (diagnostics.length) {
      throw new GltfGpuMorphSkinPntError('morph+skin WGSL failed: ' + diagnostics.map((item) => item.message).join('; '));
    }
    if (loss.lost) throw new GltfGpuMorphSkinPntError('GPU device was lost during morph+skin setup');

    let disposed = false;
    let currentMatrices: Float32Array | undefined;
    return {
      buffers: Object.freeze({ positions, normals, tangents }),
      status,
      updatePose(pose): void {
        if (disposed || loss.lost) throw new GltfGpuMorphSkinPntError('morph+skin stage is unavailable');
        currentMatrices = pose;
        const poseUpload = new ArrayBuffer(pose.byteLength);
        new Float32Array(poseUpload).set(pose);
        device.queue.writeBuffer(matrices, 0, poseUpload);
        device.queue.writeBuffer(status, 0, new Uint32Array([0]));
      },
      encode(encoder): void {
        if (disposed || loss.lost || !currentMatrices) throw new GltfGpuMorphSkinPntError('morph+skin stage has no current pose');
        const pnPass = encoder.beginComputePass({ label: 'skin morphed positions and normals' });
        pnPass.setPipeline(pnPipeline);
        pnPass.setBindGroup(0, pnBindGroup);
        pnPass.dispatchWorkgroups(workgroups);
        pnPass.end();
        const tangentPass = encoder.beginComputePass({ label: 'skin and orthogonalize morphed tangents' });
        tangentPass.setPipeline(tangentPipeline);
        tangentPass.setBindGroup(0, tangentBindGroup);
        tangentPass.dispatchWorkgroups(workgroups);
        tangentPass.end();
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        currentMatrices = undefined;
        for (const buffer of owned) { try { buffer.destroy(); } catch { /* Keep releasing all buffers. */ } }
        owned.length = 0;
      },
    };
  } catch (error) {
    if (scope) {
      try {
        const errors = await scope.pop();
        void errors;
      } catch { /* Preserve setup failure. */ }
    }
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* Keep releasing all buffers. */ } }
    throw error;
  }
}

function snapshotSkinSource(source: GltfGpuSkinningPntSource): GltfGpuSkinningPntSource {
  if (!source || typeof source !== 'object') throw new GltfGpuMorphSkinPntError('prepared skin source is required');
  const copyF32 = (values: Float32Array, label: string): Float32Array => {
    if (!(values instanceof Float32Array)) throw new GltfGpuMorphSkinPntError(label + ' must be Float32Array');
    if (isSharedBuffer(values.buffer)) throw new GltfGpuMorphSkinPntError(label + ' cannot use SharedArrayBuffer');
    const result = new Float32Array(values.length);
    for (let i = 0; i < result.length; i += 1) {
      const value = values[i]!;
      if (!Number.isFinite(value)) throw new GltfGpuMorphSkinPntError(label + ' must contain finite values');
      result[i] = value;
    }
    return result;
  };
  const positions = copyF32(source.positions, 'positions');
  const normals = copyF32(source.normals, 'normals');
  const tangents = copyF32(source.tangents, 'tangents');
  const weights0 = copyF32(source.weights0, 'weights0');
  if (!(source.jointIndices0 instanceof Uint32Array)) {
    throw new GltfGpuMorphSkinPntError('jointIndices0 must be Uint32Array');
  }
  if (isSharedBuffer(source.jointIndices0.buffer)) {
    throw new GltfGpuMorphSkinPntError('jointIndices0 cannot use SharedArrayBuffer');
  }
  const jointIndices0 = new Uint32Array(source.jointIndices0.length);
  for (let i = 0; i < jointIndices0.length; i += 1) jointIndices0[i] = source.jointIndices0[i]!;
  const jointCount = source.jointCount;
  if (!Number.isSafeInteger(jointCount) || jointCount < 1 ||
      positions.length === 0 || positions.length % 3 !== 0 ||
      normals.length !== positions.length || tangents.length !== positions.length / 3 * 4 ||
      weights0.length !== positions.length / 3 * 4 || jointIndices0.length !== weights0.length) {
    throw new GltfGpuMorphSkinPntError('prepared skin source lengths are inconsistent');
  }
  return Object.freeze({ positions, normals, tangents, jointIndices0, weights0, jointCount });
}

function sameWeights(left: Float32Array | undefined, right: ArrayLike<number>): boolean {
  if (!left || left.length !== right.length) return false;
  for (let index = 0; index < left.length; index += 1) if (left[index] !== right[index]) return false;
  return true;
}

function copyWeights(weights: ArrayLike<number>, targets: number): Float32Array {
  try {
    // The validator pads GPU uniforms to four lanes, but producer and gate APIs
    // accept exactly one logical weight per target; keep the logical snapshot.
    return validateGltfGpuMorphWeights(weights, targets).slice(0, targets);
  } catch (error) {
    throw new GltfGpuMorphSkinPntError(error instanceof Error ? error.message : String(error));
  }
}

export interface GltfGpuMorphSkinPntPose {
  readonly weights: Float32Array;
  readonly jointMatrices: Float32Array;
}

function validateFrameValues(
  source: PoseValidationSource,
  targetCount: number,
  weights: ArrayLike<number>,
  jointMatrices: ArrayLike<number>,
  staticInfluencesValidated = false,
): GltfGpuMorphSkinPntPose {
  return Object.freeze({
    weights: copyWeights(weights, targetCount),
    jointMatrices: validatePoseMatrices(source, jointMatrices, staticInfluencesValidated),
  });
}

function poseValidatorTableSize(vertexCount: number): number {
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > 0x3fffffff) {
    throw new GltfGpuMorphSkinPntError('pose validator vertex count is outside the bounded hash-table range');
  }
  let size = 2;
  const minimum = vertexCount * 2;
  while (size < minimum) size *= 2;
  return size;
}

/** Upper bound for owned CPU workspace during exact JOINTS/WEIGHTS signature deduplication. */
export function estimateGltfGpuMorphSkinPntPoseValidatorWorkingBytes(vertexCount: number): number {
  const tableBytes = poseValidatorTableSize(vertexCount) * Uint32Array.BYTES_PER_ELEMENT;
  const worstCase = vertexCount * 64 + tableBytes;
  if (!Number.isSafeInteger(worstCase)) {
    throw new GltfGpuMorphSkinPntError('pose validator working-set estimate exceeds safe integer range');
  }
  return worstCase;
}

function hashInfluenceSignature(vertex: number, weightBits: Uint32Array, jointIndices0: Uint32Array): number {
  let hash = 0x811c9dc5;
  const offset = vertex * 4;
  for (let i = 0; i < 4; i += 1) {
    hash = Math.imul(hash ^ jointIndices0[offset + i]!, 0x01000193);
    hash = Math.imul(hash ^ weightBits[offset + i]!, 0x01000193);
  }
  return hash >>> 0;
}

function equalInfluenceSignatures(
  leftVertex: number,
  rightVertex: number,
  weightBits: Uint32Array,
  jointIndices0: Uint32Array,
): boolean {
  const left = leftVertex * 4;
  const right = rightVertex * 4;
  for (let i = 0; i < 4; i += 1) {
    if (jointIndices0[left + i] !== jointIndices0[right + i] ||
        weightBits[left + i] !== weightBits[right + i]) return false;
  }
  return true;
}

function snapshotPoseValidationSource(
  source: GltfGpuSkinningPntSource,
  maxWorkingBytes: number,
): SkinPoseValidationSource {
  if (!source || typeof source !== 'object' || !(source.positions instanceof Float32Array) ||
      !(source.normals instanceof Float32Array) || !(source.tangents instanceof Float32Array) ||
      !(source.weights0 instanceof Float32Array) || !(source.jointIndices0 instanceof Uint32Array)) {
    throw new GltfGpuMorphSkinPntError('prepared skin source arrays have invalid types');
  }
  for (const values of [source.positions, source.normals, source.tangents, source.weights0, source.jointIndices0]) {
    if (isSharedBuffer(values.buffer)) throw new GltfGpuMorphSkinPntError('prepared skin source cannot use SharedArrayBuffer');
  }
  const vertexCount = source.positions.length / 3;
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || source.normals.length !== vertexCount * 3 ||
      source.tangents.length !== vertexCount * 4 || source.weights0.length !== vertexCount * 4 ||
      source.jointIndices0.length !== vertexCount * 4 || !Number.isSafeInteger(source.jointCount) || source.jointCount < 1) {
    throw new GltfGpuMorphSkinPntError('prepared skin source lengths are inconsistent');
  }
  const workingBytes = estimateGltfGpuMorphSkinPntPoseValidatorWorkingBytes(vertexCount);
  if (workingBytes > maxWorkingBytes) {
    throw new GltfGpuMorphSkinPntError('pose validator deduplication workspace exceeds maxWorkingBytes');
  }
  const weights0 = new Float32Array(source.weights0.length);
  weights0.set(source.weights0);
  const jointIndices0 = new Uint32Array(source.jointIndices0.length);
  jointIndices0.set(source.jointIndices0);
  const sourceSnapshot = { vertexCount, weights0, jointIndices0, jointCount: source.jointCount };
  validateStaticSkinInfluences(sourceSnapshot);

  const weightBits = new Uint32Array(weights0.buffer);
  const tableSize = poseValidatorTableSize(vertexCount);
  const table = new Uint32Array(tableSize);
  const mask = tableSize - 1;
  let uniqueCount = 0;
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    let slot = hashInfluenceSignature(vertex, weightBits, jointIndices0) & mask;
    while (table[slot] !== 0) {
      const representative = table[slot]! - 1;
      if (equalInfluenceSignatures(vertex, representative, weightBits, jointIndices0)) break;
      slot = (slot + 1) & mask;
    }
    if (table[slot] === 0) {
      table[slot] = vertex + 1;
      uniqueCount += 1;
    }
  }

  const uniqueWeights = new Float32Array(uniqueCount * 4);
  const uniqueJoints = new Uint32Array(uniqueCount * 4);
  let unique = 0;
  for (let slot = 0; slot < table.length; slot += 1) {
    const stored = table[slot]!;
    if (stored === 0) continue;
    const sourceOffset = (stored - 1) * 4;
    const destinationOffset = unique * 4;
    for (let i = 0; i < 4; i += 1) {
      uniqueWeights[destinationOffset + i] = weights0[sourceOffset + i]!;
      uniqueJoints[destinationOffset + i] = jointIndices0[sourceOffset + i]!;
    }
    unique += 1;
  }
  return Object.freeze({
    vertexCount: uniqueCount,
    weights0: uniqueWeights,
    jointIndices0: uniqueJoints,
    jointCount: source.jointCount,
  });
}

function validateStaticSkinInfluences(source: SkinPoseValidationSource): void {
  for (let vertex = 0; vertex < source.vertexCount; vertex += 1) {
    const offset = vertex * 4;
    let totalWeight = 0;
    for (let influence = 0; influence < 4; influence += 1) {
      const weight = source.weights0[offset + influence]!;
      if (!(weight >= 0) || !Number.isFinite(weight)) throw new GltfGpuMorphSkinPntError('source weights are invalid');
      if (weight === 0) continue;
      if (source.jointIndices0[offset + influence]! >= source.jointCount) {
        throw new GltfGpuMorphSkinPntError('source joint index is out of range');
      }
      totalWeight += weight;
    }
    if (Math.abs(totalWeight - 1) > 1e-3) throw new GltfGpuMorphSkinPntError('source weights must sum to one');
  }
}

export interface GltfGpuMorphSkinPntPoseValidator {
  readonly targetCount: number;
  /** Number of exact JOINTS_0/WEIGHTS_0 signatures checked for weighted determinant validity per pose. */
  readonly influenceSignatureCount: number;
  validate(weights: ArrayLike<number>, jointMatrices: ArrayLike<number>): GltfGpuMorphSkinPntPose;
  dispose(): void;
}

/**
 * Snapshot and validate pose-relevant influences once, deduplicating exact four-lane
 * JOINTS_0/WEIGHTS_0 signatures. Per-pose weighted determinant checks run once per
 * unique signature, while matrix and morph-weight validation remains per pose.
 *
 * Peak typed-array payload is preflighted by maxWorkingBytes (default 128 MiB):
 * at most 32 bytes/vertex for copied input influences, 4 bytes per hash-table slot
 * (table load stays at or below 1/2), and 32 bytes per unique signature. This excludes
 * caller arrays and JavaScript engine/object overhead. The validator owns the compact
 * snapshot until dispose(); exact duplicates are compared by full bitwise signature,
 * so hash collisions cannot merge different influences.
 */
export function createGltfGpuMorphSkinPntPoseValidator(
  prepared: PreparedGltfGpuMorphSkinPntPrimitive,
  options: { readonly maxWorkingBytes?: number } = {},
): GltfGpuMorphSkinPntPoseValidator {
  if (!prepared || typeof prepared !== 'object' || !prepared.morph || !prepared.source) {
    throw new GltfGpuMorphSkinPntError('prepared morph+skin primitive is required');
  }
  const maxWorkingBytes = options.maxWorkingBytes ?? DEFAULT_POSE_VALIDATOR_CPU_BYTES;
  if (!Number.isSafeInteger(maxWorkingBytes) || maxWorkingBytes < 0 ||
      maxWorkingBytes > MAX_POSE_VALIDATOR_CPU_BYTES) {
    throw new GltfGpuMorphSkinPntError('maxWorkingBytes must be a non-negative safe integer no greater than 128 MiB');
  }
  const sourceSnapshot = snapshotPoseValidationSource(prepared.source, maxWorkingBytes);
  const targetCount = prepared.morph.targetCount;
  const influenceSignatureCount = sourceSnapshot.vertexCount;
  let liveSource: SkinPoseValidationSource | undefined = sourceSnapshot;
  return Object.freeze({
    targetCount,
    influenceSignatureCount,
    validate(weights: ArrayLike<number>, jointMatrices: ArrayLike<number>): GltfGpuMorphSkinPntPose {
      if (!liveSource) throw new GltfGpuMorphSkinPntError('morph+skin pose validator has been disposed');
      return validateFrameValues(liveSource, targetCount, weights, jointMatrices, true);
    },
    dispose(): void { liveSource = undefined; },
  });
}

/** Validate and snapshot morph weights plus their matching mesh-local joint palette as one frame. */
export function validateGltfGpuMorphSkinPntPose(
  prepared: PreparedGltfGpuMorphSkinPntPrimitive,
  weights: ArrayLike<number>,
  jointMatrices: ArrayLike<number>,
): GltfGpuMorphSkinPntPose {
  if (!prepared || typeof prepared !== 'object' || !prepared.morph || !prepared.source) {
    throw new GltfGpuMorphSkinPntError('prepared morph+skin primitive is required');
  }
  const sourceSnapshot = snapshotSkinSource(prepared.source);
  return validateFrameValues(sourceSnapshot, prepared.morph.targetCount, weights, jointMatrices);
}

function morphThenSkinPntCpu(
  source: GltfGpuSkinningPntSource,
  targets: PreparedGltfGpuMorphSkinPntPrimitive['morph']['source']['targets'],
  weights: ArrayLike<number>,
  matrices: ArrayLike<number>,
): ReturnType<typeof skinPntAttributesCpu> {
  const weightSnapshot = copyWeights(weights, targets.length);
  const positions = new Float32Array(source.positions);
  const normals = new Float32Array(source.normals);
  for (let target = 0; target < targets.length; target += 1) {
    const morphTarget = targets[target]!;
    const weight = weightSnapshot[target]!;
    for (let component = 0; component < positions.length; component += 1) {
      positions[component] = positions[component]! + (morphTarget.positionDeltas?.[component] ?? 0) * weight;
      normals[component] = normals[component]! + (morphTarget.normalDeltas?.[component] ?? 0) * weight;
      if (!Number.isFinite(positions[component]) || !Number.isFinite(normals[component])) {
        throw new GltfGpuMorphSkinPntError('morphed P/N component exceeds finite Float32 range');
      }
      positions[component] = Math.fround(positions[component]!);
      normals[component] = Math.fround(normals[component]!);
    }
  }
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    const offset = vertex * 3;
    const length = Math.hypot(normals[offset]!, normals[offset + 1]!, normals[offset + 2]!);
    if (!(length > 1e-20) || !Number.isFinite(length)) {
      throw new GltfGpuMorphSkinPntError('morphed normal is outside the supported GPU length envelope');
    }
    normals[offset] = Math.fround(normals[offset]! / length);
    normals[offset + 1] = Math.fround(normals[offset + 1]! / length);
    normals[offset + 2] = Math.fround(normals[offset + 2]! / length);
  }
  return skinPntAttributesCpu({ ...source, positions, normals }, matrices);
}

/** CPU oracle for the implemented order: morph P/N, normalize normals, then skin P/N/T. */
export function skinMorphPntAttributesCpu(
  prepared: PreparedGltfGpuMorphSkinPntPrimitive,
  weights: ArrayLike<number>,
  jointMatrices: ArrayLike<number>,
): ReturnType<typeof skinPntAttributesCpu> {
  return morphThenSkinPntCpu(prepared.source, prepared.morph.source.targets, weights, jointMatrices);
}

/**
 * Experimental caller-owned composition. It evaluates POSITION/NORMAL morphs
 * first, then skins P/N/T in two compute passes, merges both status sources, and
 * performs one fail-closed indexed-indirect draw. It supports only positive,
 * stable joint parity, OPAQUE indexed triangles, and base TANGENT with no morph
 * tangent deltas. Buffers are per-instance and reused; no readback is used.
 */
export async function createGltfGpuMorphSkinPntInstance(
  device: GPUDevice,
  prepared: PreparedGltfGpuMorphSkinPntPrimitive,
  options: GltfGpuMorphSkinPntInstanceOptions = {},
): Promise<GltfGpuMorphSkinPntInstance> {
  if (!device || typeof device !== 'object') throw new GltfGpuMorphSkinPntError('device must be a GPUDevice');
  if (!prepared || typeof prepared !== 'object') throw new GltfGpuMorphSkinPntError('prepared GLB primitive is required');
  if (!options || typeof options !== 'object') throw new GltfGpuMorphSkinPntError('options must be an object');
  const cap = positiveLimit(options.maxInstanceGpuBytes, 64 * 1024 * 1024, 'maxInstanceGpuBytes');
  const maxVertices = positiveLimit(options.maxVertices, 1_000_000, 'maxVertices');
  const maxTargets = positiveLimit(options.maxTargets, 64, 'maxTargets');
  const sourceSnapshot = snapshotSkinSource(prepared.source);
  const preparedSnapshot: PreparedGltfGpuMorphSkinPntPrimitive = Object.freeze({
    ...prepared,
    source: sourceSnapshot,
  });
  const limits: GltfGpuMorphLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  };
  const morphSnapshot = prepareGltfGpuMorphSource(prepared.morph.source, limits);
  const vertices = morphSnapshot.vertexCount;
  const targetCount = morphSnapshot.targetCount;
  const joints = sourceSnapshot.jointCount;
  if (vertices > maxVertices || targetCount > maxTargets || vertices !== sourceSnapshot.positions.length / 3 ||
      sourceSnapshot.normals.length !== vertices * 3 || sourceSnapshot.tangents.length !== vertices * 4 ||
      sourceSnapshot.jointIndices0.length !== vertices * 4 || sourceSnapshot.weights0.length !== vertices * 4 ||
      !Number.isSafeInteger(joints) || joints < 1 || joints > 256) {
    throw new GltfGpuMorphSkinPntError('morph and skin source counts exceed bounded composition limits');
  }
  const morphBytes = estimateGltfGpuMorphInstanceBufferBytes(vertices, targetCount);
  const aggregateBytes = estimateGltfGpuMorphSkinPntFixedBufferBytes(vertices, targetCount, joints);
  if (aggregateBytes > cap) {
    throw new GltfGpuMorphSkinPntError('aggregate morph+skin buffers exceed maxInstanceGpuBytes (' + cap + ')');
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 8) {
    throw new GltfGpuMorphSkinPntError('morph+skin requires eight storage buffers per compute stage');
  }
  if (vertices > MAX_U32 || joints > MAX_U32 || Math.ceil(vertices / WORKGROUP_SIZE) > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new GltfGpuMorphSkinPntError('morph+skin source exceeds u32 or compute dispatch limits');
  }
  const loss: LossState = { lost: false };
  void device.lost.then(() => { loss.lost = true; }, () => { loss.lost = true; });
  let morpher: GltfGpuMorphDeformer | undefined;
  let stage: SkinStage | undefined;
  let gate: GltfGpuMorphPntFailClosedGate | undefined;
  try {
    morpher = await createGltfGpuMorphDeformer(device, morphSnapshot);
    if (loss.lost) throw new GltfGpuMorphSkinPntError('GPU device was lost while creating morph stage');
    stage = await createSkinStage(device, preparedSnapshot, morpher, loss, cap - morphBytes - GATE_BYTES);
    if (loss.lost) throw new GltfGpuMorphSkinPntError('GPU device was lost while creating skin stage');
    let activeMatrices: Float32Array | undefined;
    let lastWeights: Float32Array | undefined;
    const positionNormalProducer = {
      vertexCount: vertices,
      targetCount,
      positionsBuffer: stage.buffers.positions,
      normalsBuffer: stage.buffers.normals,
      updateWeights(weights: ArrayLike<number>): void {
        const copied = copyWeights(weights, targetCount);
        if (lastWeights && !sameWeights(lastWeights, copied)) {
          throw new GltfGpuMorphSkinPntError('P/N and tangent producers did not receive identical frame weights');
        }
        lastWeights = copied;
        morpher!.updateWeights(copied);
        if (!activeMatrices) throw new GltfGpuMorphSkinPntError('joint matrices must be supplied for every frame');
        stage!.updatePose(activeMatrices);
      },
      encode(encoder: GPUCommandEncoder): void { morpher!.encode(encoder); },
      copyValidationStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, offset = 0): void {
        morpher!.copyValidationStatus(encoder, destination, offset);
      },
      dispose(): void {},
    };
    const tangentProducer = {
      vertexCount: vertices,
      targetCount,
      tangentsBuffer: stage.buffers.tangents,
      statusBuffer: stage.status,
      updateWeights(weights: ArrayLike<number>): void {
        if (!sameWeights(lastWeights, weights)) {
          throw new GltfGpuMorphSkinPntError('P/N and tangent producers did not receive the same frame weights');
        }
      },
      encode(encoder: GPUCommandEncoder): void { stage!.encode(encoder); },
      copyStatus(encoder: GPUCommandEncoder, destination: GPUBuffer): void {
        encoder.copyBufferToBuffer(stage!.status, 0, destination, 0, 4);
      },
      dispose(): void {},
    };
    gate = await createGltfGpuMorphPntFailClosedGate(
      device,
      positionNormalProducer as unknown as Parameters<typeof createGltfGpuMorphPntFailClosedGate>[1],
      tangentProducer as unknown as Parameters<typeof createGltfGpuMorphPntFailClosedGate>[2],
      { drawArgs: { indexCount: prepared.morph.indexCount } },
    );
    if (loss.lost) throw new GltfGpuMorphSkinPntError('GPU device was lost before morph+skin instance publication');

    let submitting = false;
    let disposeRequested = false;
    let disposed = false;
    let activeFrameToken: object | undefined;
    const disposeNow = (): void => {
      if (disposed) return;
      disposed = true;
      disposeRequested = false;
      gate?.dispose();
      stage?.dispose();
      morpher?.dispose();
      lastWeights = undefined;
      activeMatrices = undefined;
    };
    const assertActive = (): void => {
      if (disposed || disposeRequested) throw new GltfGpuMorphSkinPntError('morph+skin instance is disposed');
      if (loss.lost) throw new GltfGpuMorphSkinPntError('GPU device is lost');
      if (submitting) throw new GltfGpuMorphSkinPntError('morph+skin frame submission is not reentrant');
    };
    const releaseFrame = (token: object): void => {
      if (activeFrameToken !== token) throw new GltfGpuMorphSkinPntError('morph+skin frame token is stale');
      activeFrameToken = undefined;
      submitting = false;
      activeMatrices = undefined;
      lastWeights = undefined;
      if (disposeRequested) disposeNow();
    };
    const beginFrameInternal = (
      weights: ArrayLike<number>,
      jointMatrices: ArrayLike<number>,
      roles?: readonly GltfGpuMorphSkinPntInternalPassRole[],
    ): {
      encode(encoder: GPUCommandEncoder): void;
      draw(renderPass: GPURenderPassEncoder, setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void): void;
      drawPass(role: GltfGpuMorphSkinPntInternalPassRole, renderPass: GPURenderPassEncoder, setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void): void;
      commit(): void;
      cancel(): void;
    } => {
      assertActive();
      if (roles && !isValidDeclaredPassRoles(roles)) {
        throw new GltfGpuMorphSkinPntError('multi-pass roles must be shadow+color or 1–4 cascades+color');
      }
      submitting = true;
      const token = {};
      activeFrameToken = token;
      let lowFrame: GltfGpuMorphPntFailClosedFrame;
      try {
        // Validate the complete paired pose before any queue write.
        const pose = validateFrameValues(sourceSnapshot, targetCount, weights, jointMatrices);
        activeMatrices = pose.jointMatrices;
        lastWeights = undefined;
        lowFrame = gate!.beginFrame(pose.weights, pose.weights, { expectedDrawCount: roles ? roles.length : 1 });
      } catch (error) {
        activeFrameToken = undefined;
        submitting = false;
        activeMatrices = undefined;
        lastWeights = undefined;
        if (disposeRequested) disposeNow();
        throw error;
      }
      let encoded = false;
      let drawCount = 0;
      const completedRoles = new Set<GltfGpuMorphSkinPntInternalPassRole>();
      let poisoned = false;
      const assertToken = (): void => {
        if (activeFrameToken !== token || disposed) throw new GltfGpuMorphSkinPntError('morph+skin frame token is no longer active');
        if (loss.lost) throw new GltfGpuMorphSkinPntError('GPU device is lost');
        if (poisoned) throw new GltfGpuMorphSkinPntError('morph+skin frame token is poisoned; discard its encoder and cancel');
      };
      return Object.freeze({
        encode(encoder: GPUCommandEncoder): void {
          assertToken();
          if (encoded) throw new GltfGpuMorphSkinPntError('morph+skin frame encode may be called only once');
          encoded = true;
          try {
            lowFrame.encode(encoder);
          } catch (error) {
            poisoned = true;
            throw error;
          }
        },
        draw(renderPass: GPURenderPassEncoder, setupDrawState: (
          pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers,
        ) => void): void {
          assertToken();
          if (roles) throw new GltfGpuMorphSkinPntError('use drawPass(role, ...) for a declared multi-pass frame');
          drawOnce(renderPass, setupDrawState);
        },
        drawPass(role: GltfGpuMorphSkinPntInternalPassRole, renderPass: GPURenderPassEncoder, setupDrawState: (
          pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers,
        ) => void): void {
          assertToken();
          if (!roles) throw new GltfGpuMorphSkinPntError('drawPass roles require a multi-pass frame API');
          if (!roles.includes(role)) throw new GltfGpuMorphSkinPntError('undeclared multipass role ' + role);
          if (completedRoles.has(role)) throw new GltfGpuMorphSkinPntError('pass role ' + role + ' was already drawn');
          drawOnce(renderPass, setupDrawState);
          completedRoles.add(role);
        },
        commit(): void {
          assertToken();
          if (!encoded || drawCount !== (roles ? roles.length : 1) ||
              (roles && roles.some((role) => !completedRoles.has(role)))) {
            throw new GltfGpuMorphSkinPntError('commit requires encoded morph+skin work and every declared pass role');
          }
          lowFrame.commit();
          releaseFrame(token);
        },
        cancel(): void {
          if (activeFrameToken !== token) return;
          lowFrame.cancel();
          releaseFrame(token);
        },
      });
      function drawOnce(
        renderPass: GPURenderPassEncoder,
        setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
      ): void {
        if (!encoded) throw new GltfGpuMorphSkinPntError('encode the morph+skin frame before drawing');
        if (drawCount >= (roles ? roles.length : 1)) throw new GltfGpuMorphSkinPntError('morph+skin frame draw count exceeds its declared pass count');
        drawCount += 1;
        try {
          lowFrame.draw(renderPass, setupDrawState);
        } catch (error) {
          poisoned = true;
          throw error;
        }
      }
    };
    const beginFrame = (weights: ArrayLike<number>, jointMatrices: ArrayLike<number>): GltfGpuMorphSkinPntFrame => {
      const frame = beginFrameInternal(weights, jointMatrices);
      return Object.freeze({ encode: frame.encode, draw: frame.draw, commit: frame.commit, cancel: frame.cancel });
    };
    const beginMultiPassFrame = (weights: ArrayLike<number>, jointMatrices: ArrayLike<number>): GltfGpuMorphSkinPntMultiPassFrame => {
      const frame = beginFrameInternal(weights, jointMatrices, ['shadow', 'color']);
      return Object.freeze({ encode: frame.encode, drawPass: frame.drawPass, commit: frame.commit, cancel: frame.cancel });
    };
    const beginCascadedFrame = (
      weights: ArrayLike<number>,
      jointMatrices: ArrayLike<number>,
      cascadeCount: number,
    ): GltfGpuMorphSkinPntCascadedFrame => {
      if (!Number.isSafeInteger(cascadeCount) || cascadeCount < 1 || cascadeCount > 4) {
        throw new GltfGpuMorphSkinPntError('cascadeCount must be an integer in [1, 4]');
      }
      const roles: GltfGpuMorphSkinPntInternalPassRole[] = [];
      for (let index = 0; index < cascadeCount; index += 1) roles.push(('shadow-cascade-' + index) as GltfGpuMorphSkinPntInternalPassRole);
      roles.push('color');
      const frame = beginFrameInternal(weights, jointMatrices, roles);
      return Object.freeze({ encode: frame.encode, drawPass: frame.drawPass, commit: frame.commit, cancel: frame.cancel });
    };
    return Object.freeze({
      vertexCount: vertices,
      targetCount,
      fixedGpuBufferBytes: aggregateBytes,
      drawBuffers: gate.drawBuffers,
      indirectArgsBuffer: gate.indirectArgsBuffer,
      beginFrame,
      beginMultiPassFrame,
      beginCascadedFrame,
      submitFrame(weights: ArrayLike<number>, jointMatrices: ArrayLike<number>, renderPass: GPURenderPassDescriptor,
        setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void): void {
        if (!renderPass || typeof renderPass !== 'object') throw new GltfGpuMorphSkinPntError('renderPass must be an object');
        const frame = beginFrame(weights, jointMatrices);
        try {
          const encoder = device.createCommandEncoder({ label: 'morph+skin fail-closed frame' });
          frame.encode(encoder);
          const render = encoder.beginRenderPass(renderPass);
          try {
            frame.draw(render, setupDrawState);
          } finally {
            render.end();
          }
          device.queue.submit([encoder.finish()]);
          frame.commit();
        } catch (error) {
          frame.cancel();
          throw error;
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
    stage?.dispose();
    morpher?.dispose();
    if (error instanceof GltfGpuMorphSkinPntError) throw error;
    throw new GltfGpuMorphSkinPntError(error instanceof Error ? error.message : String(error));
  }
}
