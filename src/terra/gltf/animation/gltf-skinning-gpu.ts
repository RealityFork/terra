/**
 * Reusable, correctness-first GPU-only glTF position/normal skinning.
 *
 * Source attributes are snapshotted once. For every pose, updatePose() performs
 * an O(vertexCount * 4) CPU conditioning/overflow check before queue.writeBuffer.
 * The matrix/status buffers are shared: callers must submit the encoder produced
 * for a pose before calling updatePose() for the next pose. Do not have multiple
 * unsubmitted command buffers in flight for one deformer. encode() records compute
 * work only; it never reads back or recreates buffers.
 * A GPU status word also protects against f32/backend differences. If the
 * shader rejects a vertex it writes zero position/normal for that vertex and
 * sets a nonzero status word. After encode(), callers can copy that word to a
 * COPY_DST staging buffer, submit, and map asynchronously; the API deliberately
 * does not read it back per frame.
 *
 * Numeric support envelope: each per-vertex weighted 3x3 linear transform must
 * have a maximum absolute coefficient in [1e-8, 1e12] and satisfy
 * abs(det) > 1e-3 * scale^3. Additional Float32 intermediate/output bounds
 * apply. Valid glTF transforms outside this conservative GPU range are rejected
 * during updatePose(); the CPU reference may accept a wider numeric range.
 *
 * Device-loss handling is caller-owned: watch device.lost, stop submitting or
 * updating this deformer, and call dispose(). This helper does not recreate its
 * buffers after loss. dispose() releases its CPU source snapshots as well as
 * destroying its owned GPU buffers.
 */
const STORAGE = 0x80, VERTEX = 0x20, COPY_SRC = 0x04, COPY_DST = 0x08, UNIFORM = 0x40;
const F32_MAX = 3.4028234663852886e38;
const MIN_SCALE = 1e-8, MAX_SCALE = 1e12, MIN_RELATIVE_DET = 1e-3;
const MAX_NORMAL_COMPONENT = 1e15, MIN_NORMAL_LENGTH = 1e-15;
const DEFAULT_CPU_SNAPSHOT_LIMIT = 128 * 1024 * 1024;
const WORKGROUP_SIZE = 64;

export class GltfGpuSkinningError extends Error {
  constructor(message: string) { super(message); this.name = 'GltfGpuSkinningError'; }
}

export interface GltfGpuSkinningSource {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly jointIndices0: Uint32Array;
  readonly weights0: Float32Array;
  readonly jointCount: number;
}

export interface GltfGpuSkinningOptions {
  /** Cap for owned CPU source snapshots used by per-pose preflight. Default 128 MiB. */
  readonly maxCpuSnapshotBytes?: number;
}

export interface GltfGpuSkinningDeformer {
  readonly vertexCount: number;
  readonly jointCount: number;
  /** CPU snapshot size at creation, retained as diagnostic metadata after dispose(). */
  readonly cpuSnapshotBytes: number;
  /** Bytes currently retained for pose preflight; becomes zero after dispose(). */
  readonly retainedCpuSnapshotBytes: number;
  /** Packed vec4 output, suitable for a float32x4 vertex attribute. */
  readonly positionsBuffer: GPUBuffer;
  /** Packed vec4 output, suitable for a float32x4 vertex attribute. */
  readonly normalsBuffer: GPUBuffer;
  /**
   * Validates this pose in O(vertexCount*4), then queues its matrix upload.
   * Submit the encoder for the prior pose before calling this again.
   */
  updatePose(jointMatrices: ArrayLike<number>): void;
  /**
   * Adds compute work to a caller-owned encoder. No buffer mapping or readback.
   * Finish and submit this encoder before the next updatePose() call. Optional
   * timestampWrites is diagnostic-only and does not alter the compute workload.
   */
  encode(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): void;
  /**
   * Copy the status word after encode(): zero means no GPU-side guard fired;
   * nonzero means at least one vertex was zeroed due to an unstable/non-finite
   * transform. Copy to a COPY_DST staging buffer, submit, and map asynchronously
   * if the caller needs to diagnose backend/f32 divergence from CPU preflight.
   */
  copyValidationStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, destinationOffset?: number): void;
  dispose(): void;
}

interface Snapshot {
  positions: Float32Array;
  normals: Float32Array;
  joints: Uint32Array;
  weights: Float32Array;
  vertexCount: number;
  jointCount: number;
  bytes: number;
}

const COMPUTE_WGSL = `
struct Vec4Buffer { values: array<vec4<f32>> };
struct U32Vec4Buffer { values: array<vec4<u32>> };
struct MatrixBuffer { values: array<mat4x4<f32>> };
struct Params { vertexCount: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<storage, read> inputPositions: Vec4Buffer;
@group(0) @binding(1) var<storage, read> inputNormals: Vec4Buffer;
@group(0) @binding(2) var<storage, read> inputJoints: U32Vec4Buffer;
@group(0) @binding(3) var<storage, read> inputWeights: Vec4Buffer;
@group(0) @binding(4) var<storage, read> jointMatrices: MatrixBuffer;
@group(0) @binding(5) var<storage, read_write> outputPositions: Vec4Buffer;
@group(0) @binding(6) var<storage, read_write> outputNormals: Vec4Buffer;
@group(0) @binding(7) var<storage, read_write> validationStatus: atomic<u32>;
@group(0) @binding(8) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }
  let joints = inputJoints.values[vertex];
  let weights = inputWeights.values[vertex];
  var blend = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
  var totalWeight = 0.0;
  for (var k = 0u; k < 4u; k += 1u) {
    if (weights[k] > 0.0) {
      let matrix = jointMatrices.values[joints[k]];
      blend[0] += matrix[0] * weights[k];
      blend[1] += matrix[1] * weights[k];
      blend[2] += matrix[2] * weights[k];
      blend[3] += matrix[3] * weights[k];
      totalWeight += weights[k];
    }
  }
  blend = mat4x4<f32>(
    blend[0] / totalWeight, blend[1] / totalWeight,
    blend[2] / totalWeight, blend[3] / totalWeight
  );

  let a = blend[0].xyz;
  let b = blend[1].xyz;
  let c = blend[2].xyz;
  let scale = max(max(max(abs(a.x), abs(a.y)), abs(a.z)),
              max(max(max(abs(b.x), abs(b.y)), abs(b.z)),
                  max(max(abs(c.x), abs(c.y)), abs(c.z))));
  let co0 = cross(b, c);
  let co1 = cross(c, a);
  let co2 = cross(a, b);
  let determinant = dot(a, co0);
  let determinantThreshold = 1.0e-3 * scale * scale * scale;
  if (!(abs(scale) <= 3.402823e38) || !(abs(determinant) <= 3.402823e38) ||
      scale < 1.0e-8 || scale > 1.0e12 ||
      abs(determinant) <= determinantThreshold) {
    atomicStore(&validationStatus, 1u);
    outputPositions.values[vertex] = vec4<f32>(0.0);
    outputNormals.values[vertex] = vec4<f32>(0.0);
    return;
  }

  let normalMatrix = mat3x3<f32>(co0 / determinant, co1 / determinant, co2 / determinant);
  let position = blend * vec4<f32>(inputPositions.values[vertex].xyz, 1.0);
  let normalRaw = normalMatrix * inputNormals.values[vertex].xyz;
  if (!all(abs(position) <= vec4<f32>(3.402823e38)) ||
      !all(abs(normalRaw) <= vec3<f32>(3.402823e38)) ||
      max(max(abs(normalRaw.x), abs(normalRaw.y)), abs(normalRaw.z)) > 1.0e15 ||
      length(normalRaw) < 1.0e-15) {
    atomicStore(&validationStatus, 1u);
    outputPositions.values[vertex] = vec4<f32>(0.0);
    outputNormals.values[vertex] = vec4<f32>(0.0);
    return;
  }
  outputPositions.values[vertex] = vec4<f32>(position.xyz, 1.0);
  outputNormals.values[vertex] = vec4<f32>(normalize(normalRaw), 0.0);
}
`;

function positiveInteger(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) {
    throw new GltfGpuSkinningError(label + ' must be a positive safe integer');
  }
  return value;
}
function snapshotSource(source: GltfGpuSkinningSource, maxBytes = Number.POSITIVE_INFINITY): Snapshot {
  if (!source || typeof source !== 'object') throw new GltfGpuSkinningError('source must be an object');
  const jointCount = positiveInteger(source.jointCount, 'jointCount');
  const { positions, normals, jointIndices0, weights0 } = source;
  if (!(positions instanceof Float32Array) || !(normals instanceof Float32Array) ||
      !(jointIndices0 instanceof Uint32Array) || !(weights0 instanceof Float32Array)) {
    throw new GltfGpuSkinningError('positions/normals/weights0 must be Float32Array and jointIndices0 Uint32Array');
  }
  if (!positions.length || positions.length % 3) throw new GltfGpuSkinningError('positions must contain nonempty VEC3 data');
  const vertexCount = positions.length / 3;
  if (normals.length !== positions.length || jointIndices0.length !== vertexCount * 4 ||
      weights0.length !== vertexCount * 4) {
    throw new GltfGpuSkinningError('source attributes have mismatched vertex/influence counts');
  }
  const bytes = positions.byteLength + normals.byteLength + jointIndices0.byteLength + weights0.byteLength;
  if (bytes > maxBytes) throw new GltfGpuSkinningError('CPU validation snapshot exceeds maxCpuSnapshotBytes');
  for (let i = 0; i < positions.length; i += 1) {
    if (!Number.isFinite(positions[i]) || !Number.isFinite(normals[i])) {
      throw new GltfGpuSkinningError('positions/normals must contain finite float32 values');
    }
  }
  for (let v = 0; v < vertexCount; v += 1) {
    const n = v * 3;
    if (!(Math.hypot(normals[n]!, normals[n + 1]!, normals[n + 2]!) > 0)) {
      throw new GltfGpuSkinningError('normal at vertex ' + v + ' must be nonzero');
    }
    let sum = 0;
    let nonZeroWeights = 0;
    const nonZeroJointIndices = new Set<number>();
    for (let k = 0; k < 4; k += 1) {
      const i = v * 4 + k;
      const weight = weights0[i]!;
      if (jointIndices0[i]! >= jointCount) throw new GltfGpuSkinningError('joint index at vertex ' + v + ' is out of range');
      if (!Number.isFinite(weight) || weight < 0) throw new GltfGpuSkinningError('weights at vertex ' + v + ' must be finite and non-negative');
      if (weight > 0) {
        if (nonZeroJointIndices.has(jointIndices0[i]!)) {
          throw new GltfGpuSkinningError('joint index at vertex ' + v + ' repeats with non-zero weights');
        }
        nonZeroJointIndices.add(jointIndices0[i]!);
        sum += weight;
        nonZeroWeights += 1;
      }
    }
    if (!(sum > 0) || Math.abs(sum - 1) > 2e-7 * nonZeroWeights) {
      throw new GltfGpuSkinningError('weights at vertex ' + v + ' must sum to one');
    }
  }
  return {
    positions: positions.slice(),
    normals: normals.slice(),
    joints: jointIndices0.slice(),
    weights: weights0.slice(),
    vertexCount,
    jointCount,
    bytes,
  };
}

function validatePose(snapshot: Snapshot, values: ArrayLike<number>): Float32Array {
  const count = snapshot.jointCount * 16;
  if (!values || values.length !== count) throw new GltfGpuSkinningError('jointMatrices must contain jointCount column-major MAT4 values');
  const matrices = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    const value = values[i]!;
    const f32 = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(f32)) throw new GltfGpuSkinningError('jointMatrices must contain finite float32 values');
    matrices[i] = f32;
  }
  for (let j = 0; j < snapshot.jointCount; j += 1) {
    const o = j * 16;
    if (matrices[o + 3] !== 0 || matrices[o + 7] !== 0 || matrices[o + 11] !== 0 || matrices[o + 15] !== 1) {
      throw new GltfGpuSkinningError('jointMatrices[' + j + '] must be affine column-major matrices');
    }
  }

  for (let v = 0; v < snapshot.vertexCount; v += 1) {
    const m = new Float64Array(12);
    let sum = 0;
    for (let k = 0; k < 4; k += 1) {
      const influence = v * 4 + k;
      const weight = snapshot.weights[influence]!;
      if (!weight) continue;
      const o = snapshot.joints[influence]! * 16;
      for (let c = 0; c < 3; c += 1) for (let r = 0; r < 3; r += 1) {
        m[c * 3 + r] += matrices[o + c * 4 + r]! * weight;
      }
      for (let r = 0; r < 3; r += 1) m[9 + r] += matrices[o + 12 + r]! * weight;
      sum += weight;
    }
    for (let i = 0; i < 12; i += 1) m[i] /= sum;
    const a = [m[0]!, m[1]!, m[2]!];
    const b = [m[3]!, m[4]!, m[5]!];
    const c = [m[6]!, m[7]!, m[8]!];
    const scale = Math.max(...a.map(Math.abs), ...b.map(Math.abs), ...c.map(Math.abs));
    if (!Number.isFinite(scale) || scale < MIN_SCALE || scale > MAX_SCALE) {
      throw new GltfGpuSkinningError('weighted transform at vertex ' + v + ' has unsupported scale');
    }
    const cross = (x: number[], y: number[]): number[] => [
      x[1]! * y[2]! - x[2]! * y[1]!,
      x[2]! * y[0]! - x[0]! * y[2]!,
      x[0]! * y[1]! - x[1]! * y[0]!,
    ];
    const co0 = cross(b, c), co1 = cross(c, a), co2 = cross(a, b);
    const determinant = a[0]! * co0[0]! + a[1]! * co0[1]! + a[2]! * co0[2]!;
    if (!Number.isFinite(determinant) || Math.abs(determinant) <= MIN_RELATIVE_DET * scale * scale * scale) {
      throw new GltfGpuSkinningError('weighted normal transform at vertex ' + v + ' is singular/ill-conditioned for float32');
    }
    const no = v * 3;
    const n = [snapshot.normals[no]!, snapshot.normals[no + 1]!, snapshot.normals[no + 2]!];
    const normal = [
      (co0[0]! * n[0]! + co1[0]! * n[1]! + co2[0]! * n[2]!) / determinant,
      (co0[1]! * n[0]! + co1[1]! * n[1]! + co2[1]! * n[2]!) / determinant,
      (co0[2]! * n[0]! + co1[2]! * n[1]! + co2[2]! * n[2]!) / determinant,
    ];
    const normalLength = Math.hypot(...normal);
    if (normal.some((x) => !Number.isFinite(x) || Math.abs(x) > MAX_NORMAL_COMPONENT) ||
        !Number.isFinite(normalLength) || normalLength < MIN_NORMAL_LENGTH) {
      throw new GltfGpuSkinningError('weighted normal at vertex ' + v + ' is unstable');
    }
    const p = v * 3;
    const point = [snapshot.positions[p]!, snapshot.positions[p + 1]!, snapshot.positions[p + 2]!];
    const out = [
      m[0]! * point[0]! + m[3]! * point[1]! + m[6]! * point[2]! + m[9]!,
      m[1]! * point[0]! + m[4]! * point[1]! + m[7]! * point[2]! + m[10]!,
      m[2]! * point[0]! + m[5]! * point[1]! + m[8]! * point[2]! + m[11]!,
    ];
    if (out.some((x) => !Number.isFinite(x) || Math.abs(x) > F32_MAX / 16 || !Number.isFinite(Math.fround(x)))) {
      throw new GltfGpuSkinningError('weighted position at vertex ' + v + ' exceeds float32 range');
    }
  }
  return matrices;
}

function packedVec4(values: Float32Array): Float32Array {
  const out = new Float32Array(values.length / 3 * 4);
  for (let v = 0; v < values.length / 3; v += 1) {
    out[v * 4] = values[v * 3]!;
    out[v * 4 + 1] = values[v * 3 + 1]!;
    out[v * 4 + 2] = values[v * 3 + 2]!;
  }
  return out;
}
function staticBuffer(device: GPUDevice, label: string, data: ArrayBufferView, usage: number): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(4, data.byteLength), usage, mappedAtCreation: true });
  try {
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
    buffer.unmap();
    return buffer;
  } catch (error) {
    try {
      if (buffer.mapState === 'mapped') buffer.unmap();
    } catch { /* Destroy below while preserving the original mapping failure. */ }
    try { buffer.destroy(); } catch { /* Preserve the original mapping failure. */ }
    throw error;
  }
}

export function validateGltfGpuSkinningSource(
  source: GltfGpuSkinningSource,
  maxCpuSnapshotBytes = DEFAULT_CPU_SNAPSHOT_LIMIT,
): { readonly vertexCount: number; readonly jointCount: number; readonly snapshotBytes: number } {
  if (!Number.isSafeInteger(maxCpuSnapshotBytes) || maxCpuSnapshotBytes < 0) {
    throw new GltfGpuSkinningError('maxCpuSnapshotBytes must be a non-negative safe integer');
  }
  const snapshot = snapshotSource(source, maxCpuSnapshotBytes);
  return { vertexCount: snapshot.vertexCount, jointCount: snapshot.jointCount, snapshotBytes: snapshot.bytes };
}

/** Pure CPU preflight for one pose; performs the same conservative float32 checks used by updatePose(). */
export function validateGltfGpuSkinningPose(
  source: GltfGpuSkinningSource,
  jointMatrices: ArrayLike<number>,
  maxCpuSnapshotBytes = DEFAULT_CPU_SNAPSHOT_LIMIT,
): void {
  if (!Number.isSafeInteger(maxCpuSnapshotBytes) || maxCpuSnapshotBytes < 0) {
    throw new GltfGpuSkinningError('maxCpuSnapshotBytes must be a non-negative safe integer');
  }
  const snapshot = snapshotSource(source, maxCpuSnapshotBytes);
  validatePose(snapshot, jointMatrices);
}

export async function createGltfGpuSkinningDeformer(
  device: GPUDevice,
  source: GltfGpuSkinningSource,
  options: GltfGpuSkinningOptions = {},
): Promise<GltfGpuSkinningDeformer> {
  if (!device || !device.limits || !device.queue) throw new GltfGpuSkinningError('a WebGPU device is required');
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new GltfGpuSkinningError('options must be an object');
  }
  const maxCpuSnapshotBytes = options.maxCpuSnapshotBytes ?? DEFAULT_CPU_SNAPSHOT_LIMIT;
  if (!Number.isSafeInteger(maxCpuSnapshotBytes) || maxCpuSnapshotBytes < 0) {
    throw new GltfGpuSkinningError('maxCpuSnapshotBytes must be a non-negative safe integer');
  }
  const snapshot = snapshotSource(source, maxCpuSnapshotBytes);
  if (!Number.isSafeInteger(maxCpuSnapshotBytes) || maxCpuSnapshotBytes < 0 || snapshot.bytes > maxCpuSnapshotBytes) {
    throw new GltfGpuSkinningError('CPU validation snapshot exceeds maxCpuSnapshotBytes');
  }
  const outBytes = snapshot.vertexCount * 16;
  const inputBytes = outBytes;
  const matrixBytes = snapshot.jointCount * 64;
  const limits = device.limits;
  for (const [label, size] of [
    ['position attribute', inputBytes], ['normal attribute', inputBytes],
    ['joint attribute', inputBytes], ['weight attribute', inputBytes],
    ['joint matrices', matrixBytes], ['output positions', outBytes], ['output normals', outBytes],
  ] as const) {
    if (!Number.isSafeInteger(size) || size > limits.maxStorageBufferBindingSize || size > limits.maxBufferSize) {
      throw new GltfGpuSkinningError(label + ' exceeds this device storage/buffer limit');
    }
  }
  const workgroups = Math.ceil(snapshot.vertexCount / WORKGROUP_SIZE);
  if (workgroups > limits.maxComputeWorkgroupsPerDimension) {
    throw new GltfGpuSkinningError('vertex count exceeds compute dispatch limit');
  }

  const owned: GPUBuffer[] = [];
  let validationScopeOpen = false;
  let outOfMemoryScopeOpen = false;
  const scopePops: Promise<GPUError | null>[] = [];
  const popScope = (filter: 'validation' | 'out-of-memory'): Promise<GPUError | null> => {
    if (filter === 'validation') {
      if (!validationScopeOpen) return Promise.resolve(null);
      validationScopeOpen = false;
    } else {
      if (!outOfMemoryScopeOpen) return Promise.resolve(null);
      outOfMemoryScopeOpen = false;
    }
    let pending: Promise<GPUError | null>;
    try { pending = Promise.resolve(device.popErrorScope()); }
    catch (error) { pending = Promise.reject(error); }
    scopePops.push(pending);
    return pending;
  };
  const drainScopes = async (): Promise<void> => {
    if (validationScopeOpen) popScope('validation');
    if (outOfMemoryScopeOpen) popScope('out-of-memory');
    await Promise.allSettled(scopePops);
  };
  try {
    device.pushErrorScope('out-of-memory');
    outOfMemoryScopeOpen = true;
    device.pushErrorScope('validation');
    validationScopeOpen = true;
    const add = (buffer: GPUBuffer): GPUBuffer => { owned.push(buffer); return buffer; };
    const positionsInput = add(staticBuffer(device, 'skinning input positions', packedVec4(snapshot.positions), STORAGE));
    const normalsInput = add(staticBuffer(device, 'skinning input normals', packedVec4(snapshot.normals), STORAGE));
    const jointsInput = add(staticBuffer(device, 'skinning JOINTS_0', snapshot.joints, STORAGE));
    const weightsInput = add(staticBuffer(device, 'skinning WEIGHTS_0', snapshot.weights, STORAGE));
    const matrices = add(device.createBuffer({ label: 'skinning joint matrices', size: matrixBytes, usage: STORAGE | COPY_DST }));
    const outputPositions = add(device.createBuffer({ label: 'skinned positions', size: outBytes, usage: STORAGE | VERTEX | COPY_SRC }));
    const outputNormals = add(device.createBuffer({ label: 'skinned normals', size: outBytes, usage: STORAGE | VERTEX | COPY_SRC }));
    const status = add(device.createBuffer({ label: 'skinning validation status', size: 4, usage: STORAGE | COPY_SRC | COPY_DST }));
    const params = add(staticBuffer(device, 'skinning dispatch parameters', new Uint32Array([snapshot.vertexCount, 0, 0, 0]), UNIFORM));
    const shader = device.createShaderModule({ label: 'reusable glTF skinning compute', code: COMPUTE_WGSL });
    const pipeline = device.createComputePipeline({
      label: 'reusable glTF skinning compute pipeline',
      layout: 'auto',
      compute: { module: shader, entryPoint: 'main' },
    });
    const bindGroup = device.createBindGroup({
      label: 'reusable glTF skinning bindings',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: positionsInput } },
        { binding: 1, resource: { buffer: normalsInput } },
        { binding: 2, resource: { buffer: jointsInput } },
        { binding: 3, resource: { buffer: weightsInput } },
        { binding: 4, resource: { buffer: matrices } },
        { binding: 5, resource: { buffer: outputPositions } },
        { binding: 6, resource: { buffer: outputNormals } },
        { binding: 7, resource: { buffer: status } },
        { binding: 8, resource: { buffer: params } },
      ],
    });
    const validationPromise = popScope('validation');
    const outOfMemoryPromise = popScope('out-of-memory');
    const [validationError, outOfMemoryError] = await Promise.all([validationPromise, outOfMemoryPromise]);
    if (outOfMemoryError) throw new GltfGpuSkinningError('WebGPU deformer setup out of memory: ' + outOfMemoryError.message);
    if (validationError) throw new GltfGpuSkinningError('WebGPU deformer setup validation failed: ' + validationError.message);

    let disposed = false;
    let poseReady = false;
    let retainedSnapshot: Snapshot | undefined = snapshot;
    const ensureAlive = (): void => { if (disposed) throw new GltfGpuSkinningError('deformer is disposed'); };
    return {
      vertexCount: snapshot.vertexCount,
      jointCount: snapshot.jointCount,
      cpuSnapshotBytes: snapshot.bytes,
      get retainedCpuSnapshotBytes(): number { return retainedSnapshot?.bytes ?? 0; },
      positionsBuffer: outputPositions,
      normalsBuffer: outputNormals,
      updatePose(jointMatrices): void {
        ensureAlive();
        const currentSnapshot = retainedSnapshot;
        if (!currentSnapshot) throw new GltfGpuSkinningError('deformer is disposed');
        const validated = validatePose(currentSnapshot, jointMatrices);
        device.queue.writeBuffer(matrices, 0, new Uint8Array(validated.buffer as ArrayBuffer, validated.byteOffset, validated.byteLength));
        device.queue.writeBuffer(status, 0, new Uint32Array([0]));
        poseReady = true;
      },
      encode(encoder, timestampWrites): void {
        ensureAlive();
        if (!poseReady) throw new GltfGpuSkinningError('updatePose() must be called before encode()');
        const pass = encoder.beginComputePass({
          label: 'reusable glTF skinning deformer',
          ...(timestampWrites ? { timestampWrites } : {}),
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(workgroups);
        pass.end();
      },
      copyValidationStatus(encoder, destination, destinationOffset = 0): void {
        ensureAlive();
        if (!poseReady) throw new GltfGpuSkinningError('updatePose() must be called before status copy');
        if (!Number.isSafeInteger(destinationOffset) || destinationOffset < 0 || destinationOffset % 4 !== 0 ||
            destinationOffset + 4 > destination.size || (destination.usage & COPY_DST) === 0) {
          throw new GltfGpuSkinningError('status target needs four writable bytes at an aligned offset');
        }
        encoder.copyBufferToBuffer(status, 0, destination, destinationOffset, 4);
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        retainedSnapshot = undefined;
        for (const buffer of owned) {
          try { buffer.destroy(); } catch { /* Continue releasing all owned resources. */ }
        }
        owned.length = 0;
      },
    };
  } catch (error) {
    await drainScopes();
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* Continue cleanup. */ } }
    throw error;
  }
}

