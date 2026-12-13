/**
 * Experimental GPU skinning with a same-frame fail-closed indexed-indirect gate.
 *
 * CPU pose update is O(joints), while the compute shader validates each weighted
 * vertex. Every frame must use one encoder in this order: encodeFrame() (which
 * clears status, skins, then finalizes indirect arguments), optional status copy,
 * caller render pass using drawIndexedIndirect(), then finish+submit before the
 * next updatePose(). The shared pose/output/status/args buffers do not support
 * multiple unsubmitted frames. A bad vertex zeros its output and suppresses the
 * entire indexed draw in that same encoder. This is an experiment, not a
 * production skinning path or a GPU performance claim.
 *
 * Device-loss handling is caller-owned: watch device.lost, stop updating or
 * encoding this deformer, and call dispose(). This helper does not recreate
 * buffers after loss. dispose() releases CPU source snapshots and owned buffers.
 *
 * Numeric support envelope: each per-vertex weighted 3x3 linear transform must
 * have a maximum absolute coefficient in [1e-8, 1e12] and satisfy
 * abs(det) > 1e-3 * scale^3. Additional Float32 intermediate/output bounds
 * apply. Valid glTF transforms outside this conservative GPU range are rejected
 * during updatePose(); CPU skinning may accept a wider numeric range.
 */
const STORAGE = 0x80, VERTEX = 0x20, INDEX = 0x10, UNIFORM = 0x40;
const INDIRECT = 0x100, COPY_SRC = 0x04, COPY_DST = 0x08;
const MAX_F32 = 3.4028234663852886e38;
const MIN_SCALE = 1e-8, MAX_SCALE = 1e12, MIN_RELATIVE_DET = 1e-3;
const WG_SIZE = 64;
const DEFAULT_SNAPSHOT_LIMIT = 128 * 1024 * 1024;

export class GltfIndirectSkinningError extends Error {
  constructor(message: string) { super(message); this.name = 'GltfIndirectSkinningError'; }
}

export interface GltfIndirectSkinningSource {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly jointIndices0: Uint32Array;
  readonly weights0: Float32Array;
  readonly indices: Uint16Array | Uint32Array;
  readonly jointCount: number;
}

export interface GltfIndirectSkinningOptions {
  readonly maxCpuSnapshotBytes?: number;
}

/** Timestamp descriptors are optional benchmark diagnostics; absent by default. */
export interface GltfIndirectSkinningPassTimestamps {
  readonly skin?: GPUComputePassTimestampWrites;
  readonly finalize?: GPUComputePassTimestampWrites;
}

export interface GltfIndirectSkinningDeformer {
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly jointCount: number;
  readonly indexFormat: GPUIndexFormat;
  /** CPU snapshot size at creation, retained as diagnostic metadata after dispose(). */
  readonly cpuSnapshotBytes: number;
  /** Bytes currently retained for validation; becomes zero after dispose(). */
  readonly retainedCpuSnapshotBytes: number;
  readonly positionsBuffer: GPUBuffer;
  readonly normalsBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  /** Five indexed-indirect arguments; zero indexCount/instanceCount means fail-closed. */
  readonly drawIndirectBuffer: GPUBuffer;
  /** O(joints) finite/affine preflight and shared-buffer upload. */
  updatePose(jointMatrices: ArrayLike<number>): void;
  /** Clear status, skin all vertices, then produce current-frame indirect args. */
  encodeFrame(encoder: GPUCommandEncoder, timestamps?: GltfIndirectSkinningPassTimestamps): void;
  /** Copy the post-skin diagnostic status after encodeFrame(), before submit. */
  copyValidationStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, destinationOffset?: number): void;
  dispose(): void;
}

interface Snapshot {
  positions: Float32Array;
  normals: Float32Array;
  joints: Uint32Array;
  weights: Float32Array;
  indices: Uint16Array | Uint32Array;
  vertexCount: number;
  jointCount: number;
  bytes: number;
}

const SKIN_WGSL = `
struct Vec4Buffer { values: array<vec4<f32>> };
struct U32Vec4Buffer { values: array<vec4<u32>> };
struct Matrices { values: array<mat4x4<f32>> };
struct Params { vertexCount: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<storage, read> inputPositions: Vec4Buffer;
@group(0) @binding(1) var<storage, read> inputNormals: Vec4Buffer;
@group(0) @binding(2) var<storage, read> inputJoints: U32Vec4Buffer;
@group(0) @binding(3) var<storage, read> inputWeights: Vec4Buffer;
@group(0) @binding(4) var<storage, read> jointMatrices: Matrices;
@group(0) @binding(5) var<storage, read_write> outputPositions: Vec4Buffer;
@group(0) @binding(6) var<storage, read_write> outputNormals: Vec4Buffer;
@group(0) @binding(7) var<storage, read_write> validationStatus: atomic<u32>;
@group(0) @binding(8) var<uniform> params: Params;

fn finiteScalar(value: f32) -> bool { return abs(value) <= 3.402823e38; }
fn failVertex(vertex: u32) {
  atomicOr(&validationStatus, 1u);
  outputPositions.values[vertex] = vec4<f32>(0.0);
  outputNormals.values[vertex] = vec4<f32>(0.0);
}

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
      let m = jointMatrices.values[joints[k]];
      blend[0] += m[0] * weights[k];
      blend[1] += m[1] * weights[k];
      blend[2] += m[2] * weights[k];
      blend[3] += m[3] * weights[k];
      totalWeight += weights[k];
    }
  }
  if (!finiteScalar(totalWeight) || totalWeight <= 0.0) { failVertex(vertex); return; }
  blend = mat4x4<f32>(blend[0] / totalWeight, blend[1] / totalWeight,
                      blend[2] / totalWeight, blend[3] / totalWeight);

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
  let threshold = 1.0e-3 * scale * scale * scale;
  if (!finiteScalar(scale) || !finiteScalar(determinant) ||
      scale < 1.0e-8 || scale > 1.0e12 || abs(determinant) <= threshold) {
    failVertex(vertex);
    return;
  }

  let position = blend * vec4<f32>(inputPositions.values[vertex].xyz, 1.0);
  let normalRaw = mat3x3<f32>(co0 / determinant, co1 / determinant, co2 / determinant) *
                  inputNormals.values[vertex].xyz;
  if (!all(abs(position) <= vec4<f32>(3.402823e38)) ||
      !all(abs(normalRaw) <= vec3<f32>(3.402823e38)) ||
      max(max(abs(normalRaw.x), abs(normalRaw.y)), abs(normalRaw.z)) > 1.0e15 ||
      length(normalRaw) < 1.0e-15) {
    failVertex(vertex);
    return;
  }
  outputPositions.values[vertex] = vec4<f32>(position.xyz, 1.0);
  outputNormals.values[vertex] = vec4<f32>(normalize(normalRaw), 0.0);
}
`;

const FINALIZE_WGSL = `
struct Args { indexCount: u32, instanceCount: u32, firstIndex: u32, baseVertex: i32, firstInstance: u32 };
@group(0) @binding(0) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(1) var<storage, read> drawTemplate: array<u32>;
@group(0) @binding(2) var<storage, read_write> drawArgs: Args;
@compute @workgroup_size(1)
fn main() {
  if (atomicLoad(&status) == 0u) {
    drawArgs.indexCount = drawTemplate[0];
    drawArgs.instanceCount = drawTemplate[1];
    drawArgs.firstIndex = drawTemplate[2];
    drawArgs.baseVertex = bitcast<i32>(drawTemplate[3]);
    drawArgs.firstInstance = drawTemplate[4];
  } else {
    drawArgs.indexCount = 0u;
    drawArgs.instanceCount = 0u;
    drawArgs.firstIndex = 0u;
    drawArgs.baseVertex = 0;
    drawArgs.firstInstance = 0u;
  }
}
`;

function positiveInteger(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) {
    throw new GltfIndirectSkinningError(label + ' must be a positive safe integer');
  }
  return value;
}

function snapshotSource(source: GltfIndirectSkinningSource, maxBytes: number): Snapshot {
  if (!source || typeof source !== 'object') throw new GltfIndirectSkinningError('source must be an object');
  const jointCount = positiveInteger(source.jointCount, 'jointCount');
  const { positions, normals, jointIndices0, weights0, indices } = source;
  if (!(positions instanceof Float32Array) || !(normals instanceof Float32Array) ||
      !(jointIndices0 instanceof Uint32Array) || !(weights0 instanceof Float32Array) ||
      (!(indices instanceof Uint16Array) && !(indices instanceof Uint32Array))) {
    throw new GltfIndirectSkinningError('source arrays must be Float32 xyz/normals/weights, Uint32 joints, and Uint16/Uint32 indices');
  }
  if (!positions.length || positions.length % 3) throw new GltfIndirectSkinningError('positions must contain nonempty xyz triples');
  const vertexCount = positions.length / 3;
  if (normals.length !== positions.length || jointIndices0.length !== vertexCount * 4 ||
      weights0.length !== vertexCount * 4) {
    throw new GltfIndirectSkinningError('attribute vertex/influence counts do not match');
  }
  if (!indices.length || indices.length % 3 || indices.length > 0xffffffff) {
    throw new GltfIndirectSkinningError('indices must be a nonempty triangle list within indexed-indirect limits');
  }
  const bytes = positions.byteLength + normals.byteLength + jointIndices0.byteLength +
    weights0.byteLength + indices.byteLength;
  if (bytes > maxBytes) throw new GltfIndirectSkinningError('CPU source snapshot exceeds maxCpuSnapshotBytes');

  // Allocate normal ArrayBuffer-backed arrays and copy with intrinsic typed-array
  // methods. Never trust subclass .slice() results, and validate exactly the owned
  // values that will be uploaded. This also closes validation/copy TOCTOU for
  // SharedArrayBuffer-backed sources.
  const ownedPositions = new Float32Array(positions.length);
  Float32Array.prototype.set.call(ownedPositions, positions);
  const ownedNormals = new Float32Array(normals.length);
  Float32Array.prototype.set.call(ownedNormals, normals);
  const ownedJoints = new Uint32Array(jointIndices0.length);
  Uint32Array.prototype.set.call(ownedJoints, jointIndices0);
  const ownedWeights = new Float32Array(weights0.length);
  Float32Array.prototype.set.call(ownedWeights, weights0);
  const ownedIndices = indices instanceof Uint16Array
    ? new Uint16Array(indices.length)
    : new Uint32Array(indices.length);
  if (indices instanceof Uint16Array) Uint16Array.prototype.set.call(ownedIndices as Uint16Array, indices);
  else Uint32Array.prototype.set.call(ownedIndices as Uint32Array, indices);

  for (let i = 0; i < ownedPositions.length; i += 1) {
    if (!Number.isFinite(ownedPositions[i]) || !Number.isFinite(ownedNormals[i])) {
      throw new GltfIndirectSkinningError('positions and normals must be finite');
    }
  }
  for (let v = 0; v < vertexCount; v += 1) {
    const no = v * 3;
    if (!(Math.hypot(ownedNormals[no]!, ownedNormals[no + 1]!, ownedNormals[no + 2]!) > 0)) {
      throw new GltfIndirectSkinningError('normal at vertex ' + v + ' must be nonzero');
    }
    let sum = 0;
    let nonZeroWeights = 0;
    const nonZeroJointIndices = new Set<number>();
    for (let k = 0; k < 4; k += 1) {
      const at = v * 4 + k;
      const weight = ownedWeights[at]!;
      if (ownedJoints[at]! >= jointCount) throw new GltfIndirectSkinningError('joint index at vertex ' + v + ' is out of range');
      if (!Number.isFinite(weight) || weight < 0) throw new GltfIndirectSkinningError('weight at vertex ' + v + ' must be finite and nonnegative');
      if (weight > 0) {
        if (nonZeroJointIndices.has(ownedJoints[at]!)) {
          throw new GltfIndirectSkinningError('joint index at vertex ' + v + ' repeats with non-zero weights');
        }
        nonZeroJointIndices.add(ownedJoints[at]!);
        sum += weight;
        nonZeroWeights += 1;
      }
    }
    if (!(sum > 0) || Math.abs(sum - 1) > 2e-7 * nonZeroWeights) throw new GltfIndirectSkinningError('four weights at vertex ' + v + ' must sum to one');
  }
  for (let i = 0; i < ownedIndices.length; i += 1) {
    if (ownedIndices[i]! >= vertexCount) throw new GltfIndirectSkinningError('index ' + i + ' references a missing vertex');
  }
  return {
    positions: ownedPositions, normals: ownedNormals, joints: ownedJoints,
    weights: ownedWeights, indices: ownedIndices, vertexCount, jointCount, bytes,
  };
}

function packVec4(values: Float32Array): Float32Array {
  const packed = new Float32Array(values.length / 3 * 4);
  for (let i = 0; i < values.length / 3; i += 1) {
    packed[i * 4] = values[i * 3]!;
    packed[i * 4 + 1] = values[i * 3 + 1]!;
    packed[i * 4 + 2] = values[i * 3 + 2]!;
  }
  return packed;
}

function staticBuffer(device: GPUDevice, label: string, values: ArrayBufferView, usage: number): GPUBuffer {
  const allocationSize = Math.max(4, Math.ceil(values.byteLength / 4) * 4);
  const buffer = device.createBuffer({ label, size: allocationSize, usage, mappedAtCreation: true });
  try {
    new Uint8Array(buffer.getMappedRange()).set(
      new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength),
    );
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

function checkedMatrices(jointCount: number, values: ArrayLike<number>): Float32Array {
  if (!values || values.length !== jointCount * 16) {
    throw new GltfIndirectSkinningError('jointMatrices must have exactly 16 values per joint');
  }
  const result = new Float32Array(values.length);
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i]!;
    const f32 = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(f32)) {
      throw new GltfIndirectSkinningError('jointMatrices must be finite float32 values');
    }
    result[i] = f32;
  }
  for (let j = 0; j < jointCount; j += 1) {
    const o = j * 16;
    if (result[o + 3] !== 0 || result[o + 7] !== 0 || result[o + 11] !== 0 || result[o + 15] !== 1) {
      throw new GltfIndirectSkinningError('jointMatrices[' + j + '] must be affine column-major');
    }
  }
  return result;
}

export async function createGltfIndirectSkinningDeformer(
  device: GPUDevice,
  source: GltfIndirectSkinningSource,
  options: GltfIndirectSkinningOptions = {},
): Promise<GltfIndirectSkinningDeformer> {
  if (!device || !device.limits || !device.queue) throw new GltfIndirectSkinningError('a WebGPU device is required');
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new GltfIndirectSkinningError('options must be an object');
  }
  const maxSnapshot = options.maxCpuSnapshotBytes ?? DEFAULT_SNAPSHOT_LIMIT;
  if (!Number.isSafeInteger(maxSnapshot) || maxSnapshot < 0) throw new GltfIndirectSkinningError('maxCpuSnapshotBytes must be nonnegative');
  const snapshot = snapshotSource(source, maxSnapshot);
  const outputBytes = snapshot.vertexCount * 16;
  const matrixBytes = snapshot.jointCount * 64;
  const indexBytes = snapshot.indices.byteLength;
  const indexAllocationBytes = Math.max(4, Math.ceil(indexBytes / 4) * 4);
  for (const [label, size] of [
    ['vertex attribute/output', outputBytes], ['joint matrix', matrixBytes],
  ] as const) {
    if (!Number.isSafeInteger(size) || size > device.limits.maxStorageBufferBindingSize ||
        size > device.limits.maxBufferSize) {
      throw new GltfIndirectSkinningError(label + ' exceeds device storage binding/buffer limits');
    }
  }
  if (!Number.isSafeInteger(indexAllocationBytes) || indexAllocationBytes > device.limits.maxBufferSize) {
    throw new GltfIndirectSkinningError('index buffer exceeds the device buffer limit');
  }
  const workgroups = Math.ceil(snapshot.vertexCount / WG_SIZE);
  if (workgroups > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new GltfIndirectSkinningError('vertex count exceeds compute dispatch limit');
  }

  const buffers: GPUBuffer[] = [];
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
    const own = (buffer: GPUBuffer): GPUBuffer => { buffers.push(buffer); return buffer; };
    const inputPosition = own(staticBuffer(device, 'indirect skin input positions', packVec4(snapshot.positions), STORAGE));
    const inputNormal = own(staticBuffer(device, 'indirect skin input normals', packVec4(snapshot.normals), STORAGE));
    const inputJoints = own(staticBuffer(device, 'indirect skin JOINTS_0', snapshot.joints, STORAGE));
    const inputWeights = own(staticBuffer(device, 'indirect skin WEIGHTS_0', snapshot.weights, STORAGE));
    const matrixBuffer = own(device.createBuffer({ label: 'indirect skin joint matrices', size: matrixBytes, usage: STORAGE | COPY_DST }));
    const positionsBuffer = own(device.createBuffer({
      label: 'indirect skinned positions', size: outputBytes, usage: STORAGE | VERTEX | COPY_SRC,
    }));
    const normalsBuffer = own(device.createBuffer({
      label: 'indirect skinned normals', size: outputBytes, usage: STORAGE | VERTEX | COPY_SRC,
    }));
    const statusBuffer = own(device.createBuffer({
      label: 'indirect skin validation status', size: 4, usage: STORAGE | COPY_SRC | COPY_DST,
    }));
    const paramsBuffer = own(staticBuffer(device, 'indirect skin parameters', new Uint32Array([snapshot.vertexCount, 0, 0, 0]), UNIFORM));
    const templateBuffer = own(staticBuffer(
      device,
      'validated indexed draw template',
      new Uint32Array([snapshot.indices.length, 1, 0, 0, 0]),
      STORAGE,
    ));
    const drawIndirectBuffer = own(device.createBuffer({
      label: 'fail-closed indexed indirect args',
      size: 20,
      usage: STORAGE | INDIRECT | COPY_SRC,
    }));
    const indexBuffer = own(staticBuffer(device, 'validated mesh indices', snapshot.indices, INDEX));

    const skinModule = device.createShaderModule({ label: 'GPU skinning with global fail flag', code: SKIN_WGSL });
    const skinPipeline = device.createComputePipeline({
      label: 'GPU skinning fail-closed pipeline', layout: 'auto',
      compute: { module: skinModule, entryPoint: 'main' },
    });
    const skinBindings = device.createBindGroup({
      label: 'GPU skinning bindings',
      layout: skinPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inputPosition } },
        { binding: 1, resource: { buffer: inputNormal } },
        { binding: 2, resource: { buffer: inputJoints } },
        { binding: 3, resource: { buffer: inputWeights } },
        { binding: 4, resource: { buffer: matrixBuffer } },
        { binding: 5, resource: { buffer: positionsBuffer } },
        { binding: 6, resource: { buffer: normalsBuffer } },
        { binding: 7, resource: { buffer: statusBuffer } },
        { binding: 8, resource: { buffer: paramsBuffer } },
      ],
    });

    const finalizeModule = device.createShaderModule({ label: 'indexed draw fail-closed finalizer', code: FINALIZE_WGSL });
    const finalizePipeline = device.createComputePipeline({
      label: 'indexed draw finalizer pipeline', layout: 'auto',
      compute: { module: finalizeModule, entryPoint: 'main' },
    });
    const finalizeBindings = device.createBindGroup({
      label: 'indexed draw finalizer bindings',
      layout: finalizePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: statusBuffer } },
        { binding: 1, resource: { buffer: templateBuffer } },
        { binding: 2, resource: { buffer: drawIndirectBuffer } },
      ],
    });
    const validationPromise = popScope('validation');
    const outOfMemoryPromise = popScope('out-of-memory');
    const [validationError, outOfMemoryError] = await Promise.all([validationPromise, outOfMemoryPromise]);
    if (outOfMemoryError) throw new GltfIndirectSkinningError('WebGPU setup out of memory: ' + outOfMemoryError.message);
    if (validationError) throw new GltfIndirectSkinningError('WebGPU setup validation failed: ' + validationError.message);

    let disposed = false;
    let poseReady = false;
    let retainedSnapshot: Snapshot | undefined = snapshot;
    const ensureAlive = (): void => { if (disposed) throw new GltfIndirectSkinningError('deformer disposed'); };
    return {
      vertexCount: snapshot.vertexCount, indexCount: snapshot.indices.length,
      jointCount: snapshot.jointCount,
      indexFormat: snapshot.indices instanceof Uint16Array ? 'uint16' : 'uint32',
      cpuSnapshotBytes: snapshot.bytes,
      get retainedCpuSnapshotBytes(): number { return retainedSnapshot?.bytes ?? 0; },
      positionsBuffer, normalsBuffer, indexBuffer, drawIndirectBuffer,
      updatePose(values): void {
        ensureAlive();
        const currentSnapshot = retainedSnapshot;
        if (!currentSnapshot) throw new GltfIndirectSkinningError('deformer disposed');
        const matrices = checkedMatrices(currentSnapshot.jointCount, values);
        device.queue.writeBuffer(matrixBuffer, 0, new Uint8Array(matrices.buffer as ArrayBuffer, matrices.byteOffset, matrices.byteLength));
        poseReady = true;
      },
      encodeFrame(encoder, timestamps): void {
        ensureAlive();
        if (!poseReady) throw new GltfIndirectSkinningError('updatePose() must precede encodeFrame()');
        encoder.clearBuffer(statusBuffer, 0, 4);
        const skinPass = encoder.beginComputePass({
          label: 'skin weighted vertices and validate frame',
          ...(timestamps?.skin ? { timestampWrites: timestamps.skin } : {}),
        });
        skinPass.setPipeline(skinPipeline);
        skinPass.setBindGroup(0, skinBindings);
        skinPass.dispatchWorkgroups(workgroups);
        skinPass.end();
        const finalizePass = encoder.beginComputePass({
          label: 'finalize all-or-none indirect draw',
          ...(timestamps?.finalize ? { timestampWrites: timestamps.finalize } : {}),
        });
        finalizePass.setPipeline(finalizePipeline);
        finalizePass.setBindGroup(0, finalizeBindings);
        finalizePass.dispatchWorkgroups(1);
        finalizePass.end();
      },
      copyValidationStatus(encoder, destination, offset = 0): void {
        ensureAlive();
        if (!poseReady) throw new GltfIndirectSkinningError('updatePose() must precede status copy');
        if (!Number.isSafeInteger(offset) || offset < 0 || offset % 4 !== 0 ||
            offset + 4 > destination.size || (destination.usage & COPY_DST) === 0) {
          throw new GltfIndirectSkinningError('status destination needs four COPY_DST bytes at an aligned offset');
        }
        encoder.copyBufferToBuffer(statusBuffer, 0, destination, offset, 4);
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        retainedSnapshot = undefined;
        for (const buffer of buffers) {
          try { buffer.destroy(); } catch { /* Continue releasing all owned resources. */ }
        }
        buffers.length = 0;
      },
    };
  } catch (error) {
    await drainScopes();
    for (const buffer of buffers) { try { buffer.destroy(); } catch { /* Finish release. */ } }
    throw error;
  }
}
