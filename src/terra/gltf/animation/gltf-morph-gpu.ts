/**
 * Experimental GPU morphing of dense POSITION/NORMAL xyz arrays.
 *
 * The caller supplies one dense position/normal pair and zero or more target
 * delta pairs. Missing deltas are treated as zero. Target deltas are summed as
 * base + sum(delta * weight), including finite negative/zero weights; normals
 * are normalized only after all weighted deltas are accumulated.
 *
 * Source arrays are copied into private Float32Arrays and validated before GPU
 * allocation; SharedArrayBuffer-backed inputs are rejected because concurrent
 * mutation cannot be snapshotted consistently. GPU input errors fail creation
 * before any resource is allocated. updateWeights() writes one shared weights
 * buffer, so submit the encoder for a pose before updating weights again.
 * encode() clears validation status and dispatches the morph pass. Output is
 * packed vec4 STORAGE|VERTEX buffers.
 *
 * Non-finite/overflowed positions and non-finite or length <= 1e-20 normals
 * set status bits and write a safe zero vec4 for the affected vertex. The
 * positive normal-length floor is a GPU numeric safety envelope; the CPU
 * reference can normalize smaller nonzero lengths. This module does not
 * suppress any draw and is not fail-closed rendering. It has no glTF importer,
 * viewer, animation, tangent, or other attribute integration.
 */
const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const VERTEX = 0x20;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;

export class GltfGpuMorphError extends Error {
  constructor(message: string) { super(message); this.name = 'GltfGpuMorphError'; }
}

export const GltfGpuMorphStatus = {
  NonFiniteOrOverflow: 1,
  InvalidNormal: 2,
} as const;

export interface GltfGpuMorphTarget {
  /** Dense xyz position deltas, exactly vertexCount * 3 floats, optional. */
  readonly positionDeltas?: Float32Array;
  /** Dense xyz normal deltas, exactly vertexCount * 3 floats, optional. */
  readonly normalDeltas?: Float32Array;
}

export interface GltfGpuMorphSource {
  /** Dense xyz base positions. */
  readonly positions: Float32Array;
  /** Dense xyz base normals. */
  readonly normals: Float32Array;
  /** Ordered target deltas; an empty list copies base positions and normalizes base normals. */
  readonly targets: readonly GltfGpuMorphTarget[];
}

export interface GltfGpuMorphLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
}

export interface ValidatedGltfGpuMorphSource {
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly outputBytes: number;
  readonly targetBytes: number;
  readonly weightBytes: number;
}

const MORPH_SOURCE_SNAPSHOT_BRAND: unique symbol = Symbol('GltfGpuMorphSourceSnapshot');

export interface GltfGpuMorphSourceSnapshot extends ValidatedGltfGpuMorphSource {
  readonly [MORPH_SOURCE_SNAPSHOT_BRAND]: true;
}

const preparedMorphSources = new WeakMap<object, GltfGpuMorphSource>();

export interface GltfGpuMorphDeformer {
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly positionsBuffer: GPUBuffer;
  readonly normalsBuffer: GPUBuffer;
  /** Replace weights for the next encoded pose; see shared-buffer submit contract above. */
  updateWeights(weights: ArrayLike<number>): void;
  /** Clear status, then compute all morphed vertices. */
  encode(encoder: GPUCommandEncoder): void;
  /** Copy status after encode() into a COPY_DST buffer for asynchronous diagnostics. */
  copyValidationStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, destinationOffset?: number): void;
  dispose(): void;
}

const WGSL = `
struct Params { vertexCount: u32, targetCount: u32, pad0: u32, pad1: u32 };
struct Vec4Array { values: array<vec4<f32>> };
struct FloatArray { values: array<f32> };

@group(0) @binding(0) var<storage, read> basePositions: Vec4Array;
@group(0) @binding(1) var<storage, read> baseNormals: Vec4Array;
@group(0) @binding(2) var<storage, read> positionDeltas: Vec4Array;
@group(0) @binding(3) var<storage, read> normalDeltas: Vec4Array;
@group(0) @binding(4) var<storage, read> weights: FloatArray;
@group(0) @binding(5) var<storage, read_write> outputPositions: Vec4Array;
@group(0) @binding(6) var<storage, read_write> outputNormals: Vec4Array;
@group(0) @binding(7) var<storage, read_write> validationStatus: atomic<u32>;
@group(0) @binding(8) var<uniform> params: Params;

fn finiteScalar(value: f32) -> bool { return abs(value) <= 3.402823e38; }
fn finiteVec3(value: vec3<f32>) -> bool {
  return all(abs(value) <= vec3<f32>(3.402823e38));
}
fn failVertex(vertex: u32, code: u32) {
  atomicOr(&validationStatus, code);
  outputPositions.values[vertex] = vec4<f32>(0.0);
  outputNormals.values[vertex] = vec4<f32>(0.0);
}

@compute @workgroup_size(64)
fn morph(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }

  var position = basePositions.values[vertex].xyz;
  var normal = baseNormals.values[vertex].xyz;
  if (!finiteVec3(position) || !finiteVec3(normal)) {
    failVertex(vertex, 1u);
    return;
  }

  for (var targetIndex = 0u; targetIndex < params.targetCount; targetIndex += 1u) {
    let weight = weights.values[targetIndex];
    let deltaIndex = targetIndex * params.vertexCount + vertex;
    position += positionDeltas.values[deltaIndex].xyz * weight;
    normal += normalDeltas.values[deltaIndex].xyz * weight;
    if (!finiteVec3(position) || !finiteVec3(normal)) {
      failVertex(vertex, 1u);
      return;
    }
  }

  let normalScale = max(max(abs(normal.x), abs(normal.y)), abs(normal.z));
  if (!finiteScalar(normalScale)) {
    failVertex(vertex, 1u);
    return;
  }
  if (!(normalScale > 0.0)) {
    failVertex(vertex, 2u);
    return;
  }
  // Reject vectors whose maximum component proves the whole length is
  // below the floor, avoiding a huge reciprocal for tiny values.
  if (normalScale <= 1.0e-20 / 1.732051) {
    failVertex(vertex, 2u);
    return;
  }
  var scaledNormal = normal;
  if (normalScale > 1.0e19) {
    // A direct 1/normalScale may be subnormal and flush to zero. This power-
    // of-two factor avoids that reciprocal and keeps the square sum finite.
    scaledNormal = normal * 2.710505431213761e-20;
  } else {
    scaledNormal = normal / normalScale;
  }
  let scaledLength = length(scaledNormal);
  if (!finiteScalar(scaledLength) || !(scaledLength > 0.0)) {
    failVertex(vertex, 1u);
    return;
  }
  // Compare in scaled space to avoid squaring tiny inputs into subnormals or
  // overflowing length(normal) for large but finite components.
  if (normalScale <= 1.0e19 && normalScale <= 1.0e-20 / scaledLength) {
    failVertex(vertex, 2u);
    return;
  }
  outputPositions.values[vertex] = vec4<f32>(position, 1.0);
  outputNormals.values[vertex] = vec4<f32>(scaledNormal / scaledLength, 0.0);
}
`;

const CLEAR_WGSL = `
@group(0) @binding(0) var<storage, read_write> status: atomic<u32>;
@compute @workgroup_size(1)
fn clearStatus() {
  atomicStore(&status, 0u);
}
`;

const typedArrayPrototype = Object.getPrototypeOf(Float32Array.prototype) as object;
const getTypedArrayLength = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'length')!.get!;
const getTypedArrayBuffer = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')!.get!;
const getSharedArrayBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')!.get!;

function isSharedArrayBuffer(buffer: ArrayBufferLike): boolean {
  if (getSharedArrayBufferByteLength === undefined) return false;
  try {
    getSharedArrayBufferByteLength.call(buffer);
    return true;
  } catch {
    return false;
  }
}

interface DenseFloat32Input {
  readonly values: Float32Array;
  readonly length: number;
}

function inspectDenseFloat32(values: unknown, label: string, expectedLength?: number): DenseFloat32Input {
  if (!(values instanceof Float32Array)) throw new GltfGpuMorphError(`${label} must be a Float32Array`);
  let length: number;
  let buffer: ArrayBufferLike;
  try {
    // Use intrinsic typed-array accessors so subclass getters cannot spoof
    // length/buffer during validation or packing.
    length = getTypedArrayLength.call(values) as number;
    buffer = getTypedArrayBuffer.call(values) as ArrayBufferLike;
  } catch {
    throw new GltfGpuMorphError(`${label} must be an attached Float32Array`);
  }
  if (isSharedArrayBuffer(buffer)) {
    throw new GltfGpuMorphError(`${label} cannot use SharedArrayBuffer-backed data`);
  }
  if (expectedLength !== undefined && length !== expectedLength) {
    throw new GltfGpuMorphError(`${label} length must equal ${expectedLength}`);
  }
  if (length % 3 !== 0) throw new GltfGpuMorphError(`${label} must contain packed xyz triples`);
  return { values, length };
}

function snapshotDenseFloat32(input: DenseFloat32Input, label: string): Float32Array {
  const snapshot = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    const value = input.values[i]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new GltfGpuMorphError(`${label} component ${i} must be a finite Float32 value`);
    }
    snapshot[i] = value;
  }
  return snapshot;
}

interface MorphSourceSnapshot {
  readonly source: GltfGpuMorphSource;
  readonly vertexCount: number;
  readonly targetCount: number;
}

/** Copy and validate caller data before GPU allocation or asynchronous setup. */
function snapshotGltfGpuMorphSource(
  source: GltfGpuMorphSource,
  limits?: GltfGpuMorphLimits,
): MorphSourceSnapshot {
  if (source === null || typeof source !== 'object') {
    throw new GltfGpuMorphError('source must be an object');
  }
  const sourceTargets = source.targets;
  if (!Array.isArray(sourceTargets)) throw new GltfGpuMorphError('source.targets must be an array');
  const positionsInput = inspectDenseFloat32(source.positions, 'base POSITION');
  const vertexCount = positionsInput.length / 3;
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > 0xffffffff) {
    throw new GltfGpuMorphError('source must contain at least one vertex and fit the shader u32 vertex count');
  }
  const normalsInput = inspectDenseFloat32(source.normals, 'base NORMAL', positionsInput.length);
  const targetCount = sourceTargets.length;
  if (targetCount > 0xffffffff) throw new GltfGpuMorphError('target count exceeds shader u32 range');
  // Reject size/limit excess before allocating the CPU snapshots.
  validateSnapshotSizes({ vertexCount, targetCount }, limits);
  const positions = snapshotDenseFloat32(positionsInput, 'base POSITION');
  const normals = snapshotDenseFloat32(normalsInput, 'base NORMAL');
  const targets: GltfGpuMorphTarget[] = [];
  for (let targetIndex = 0; targetIndex < targetCount; targetIndex += 1) {
    const target = sourceTargets[targetIndex];
    if (target === null || typeof target !== 'object') throw new GltfGpuMorphError(`target ${targetIndex} must be an object`);
    const positionDeltas = target.positionDeltas;
    const normalDeltas = target.normalDeltas;
    targets.push({
      ...(positionDeltas === undefined ? {} : {
        positionDeltas: snapshotDenseFloat32(
          inspectDenseFloat32(positionDeltas, `target ${targetIndex} POSITION delta`, positions.length),
          `target ${targetIndex} POSITION delta`,
        ),
      }),
      ...(normalDeltas === undefined ? {} : {
        normalDeltas: snapshotDenseFloat32(
          inspectDenseFloat32(normalDeltas, `target ${targetIndex} NORMAL delta`, positions.length),
          `target ${targetIndex} NORMAL delta`,
        ),
      }),
    });
  }
  return { source: { positions, normals, targets }, vertexCount, targetCount };
}

function validateSnapshotSizes(
  snapshot: Pick<MorphSourceSnapshot, 'vertexCount' | 'targetCount'>,
  limits?: GltfGpuMorphLimits,
): ValidatedGltfGpuMorphSource {
  const { vertexCount, targetCount } = snapshot;
  const targetBytes = Math.max(16, targetCount * vertexCount * 16);
  const outputBytes = vertexCount * 16;
  const weightBytes = Math.max(16, targetCount * 4);
  if (![targetBytes, outputBytes, weightBytes].every((value) => Number.isSafeInteger(value) && value <= 0xffffffff)) {
    throw new GltfGpuMorphError('GPU buffer byte size exceeds WebGPU u32 allocation range');
  }
  if (limits !== undefined) {
    const groups = Math.ceil(vertexCount / WORKGROUP_SIZE);
    if (outputBytes > limits.maxBufferSize || targetBytes > limits.maxBufferSize || weightBytes > limits.maxBufferSize || 16 > limits.maxBufferSize) {
      throw new GltfGpuMorphError('morph data exceeds device maxBufferSize');
    }
    if (outputBytes > limits.maxStorageBufferBindingSize || targetBytes > limits.maxStorageBufferBindingSize ||
        weightBytes > limits.maxStorageBufferBindingSize || 4 > limits.maxStorageBufferBindingSize) {
      throw new GltfGpuMorphError('morph data exceeds device maxStorageBufferBindingSize');
    }
    if (groups > limits.maxComputeWorkgroupsPerDimension) {
      throw new GltfGpuMorphError('morph vertex count exceeds maxComputeWorkgroupsPerDimension');
    }
  }
  return { vertexCount, targetCount, outputBytes, targetBytes, weightBytes };
}

/**
 * Snapshot caller arrays once into an opaque, privately held source and validate
 * sizes. The handle exposes counts only; its private arrays cannot be mutated
 * between wrapper validation and GPU upload.
 */
export function prepareGltfGpuMorphSource(
  source: GltfGpuMorphSource,
  limits?: GltfGpuMorphLimits,
): GltfGpuMorphSourceSnapshot {
  const snapshot = snapshotGltfGpuMorphSource(source, limits);
  const validated = validateSnapshotSizes(snapshot, limits);
  const handle = Object.freeze({ ...validated }) as GltfGpuMorphSourceSnapshot;
  preparedMorphSources.set(handle, snapshot.source);
  return handle;
}

/** Validate data and conservative buffer/workgroup limits before any allocation. */
export function validateGltfGpuMorphSource(
  source: GltfGpuMorphSource,
  limits?: GltfGpuMorphLimits,
): ValidatedGltfGpuMorphSource {
  const snapshot = snapshotGltfGpuMorphSource(source, limits);
  return validateSnapshotSizes(snapshot, limits);
}

/** Validate and snapshot one finite Float32 weight per target. */
export function validateGltfGpuMorphWeights(weights: ArrayLike<number>, targetCount: number): Float32Array {
  if (weights === null || typeof weights !== 'object' || !Number.isSafeInteger(weights.length) || weights.length !== targetCount) {
    throw new GltfGpuMorphError(`weights length must equal target count ${targetCount}`);
  }
  const packed = new Float32Array(Math.max(4, targetCount));
  for (let i = 0; i < targetCount; i += 1) {
    const value = weights[i];
    const f32 = Math.fround(value!);
    if (!Number.isFinite(value) || !Number.isFinite(f32)) {
      throw new GltfGpuMorphError(`weight ${i} must be a finite Float32 value`);
    }
    packed[i] = f32;
  }
  return packed;
}

function packedVec4(values: Float32Array, vertexCount: number): Float32Array {
  const packed = new Float32Array(vertexCount * 4);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    packed[vertex * 4] = values[vertex * 3]!;
    packed[vertex * 4 + 1] = values[vertex * 3 + 1]!;
    packed[vertex * 4 + 2] = values[vertex * 3 + 2]!;
  }
  return packed;
}

function packedTargets(
  targets: readonly GltfGpuMorphTarget[],
  vertexCount: number,
  kind: 'positionDeltas' | 'normalDeltas',
): Float32Array {
  const packed = new Float32Array(Math.max(4, targets.length * vertexCount * 4));
  for (let target = 0; target < targets.length; target += 1) {
    const values = targets[target]![kind];
    if (values === undefined) continue;
    const targetOffset = target * vertexCount * 4;
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      packed[targetOffset + vertex * 4] = values[vertex * 3]!;
      packed[targetOffset + vertex * 4 + 1] = values[vertex * 3 + 1]!;
      packed[targetOffset + vertex * 4 + 2] = values[vertex * 3 + 2]!;
    }
  }
  return packed;
}

function bytesOf(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(values.byteLength);
  bytes.set(new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength));
  return bytes;
}

function createBuffer(device: GPUDevice, label: string, bytes: Uint8Array<ArrayBuffer>, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(4, bytes.byteLength), usage, mappedAtCreation: true });
  try {
    new Uint8Array(buffer.getMappedRange()).set(bytes);
    buffer.unmap();
    return buffer;
  } catch (error) {
    try { buffer.destroy(); } catch { /* Keep the mapped initialization failure. */ }
    throw error;
  }
}

/**
 * Build reusable output/source buffers and compute pipelines for one fixed mesh.
 * This function validates limits before allocating; it does not parse GLTF.
 */
export async function createGltfGpuMorphDeformer(
  device: GPUDevice,
  source: GltfGpuMorphSource | GltfGpuMorphSourceSnapshot,
): Promise<GltfGpuMorphDeformer> {
  if (device.limits.maxStorageBuffersPerShaderStage < 8) {
    throw new GltfGpuMorphError('device requires at least 8 storage buffers per shader stage');
  }
  const deviceLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  };
  const sourceSnapshot = preparedMorphSources.has(source as object)
    ? source as GltfGpuMorphSourceSnapshot
    : prepareGltfGpuMorphSource(source as GltfGpuMorphSource, deviceLimits);
  const sourceData = preparedMorphSources.get(sourceSnapshot);
  if (sourceData === undefined) throw new GltfGpuMorphError('morph source snapshot is invalid or expired');
  const validated = validateSnapshotSizes(sourceSnapshot, deviceLimits);
  const { vertexCount, targetCount, outputBytes } = validated;
  const buffers: GPUBuffer[] = [];
  let disposed = false;
  let errorScopeDepth = 0;
  try {
    device.pushErrorScope('out-of-memory');
    errorScopeDepth = 1;
    try {
      device.pushErrorScope('validation');
      errorScopeDepth = 2;
    } catch (error) {
      const oomScope = device.popErrorScope();
      errorScopeDepth = 0;
      void oomScope.catch(() => {});
      throw error;
    }
    const basePos = createBuffer(device, 'morph base positions', bytesOf(packedVec4(sourceData.positions, vertexCount)), STORAGE);
    buffers.push(basePos);
    const baseNorm = createBuffer(device, 'morph base normals', bytesOf(packedVec4(sourceData.normals, vertexCount)), STORAGE);
    buffers.push(baseNorm);
    const deltaPos = createBuffer(device, 'morph packed position deltas', bytesOf(packedTargets(sourceData.targets, vertexCount, 'positionDeltas')), STORAGE);
    buffers.push(deltaPos);
    const deltaNorm = createBuffer(device, 'morph packed normal deltas', bytesOf(packedTargets(sourceData.targets, vertexCount, 'normalDeltas')), STORAGE);
    buffers.push(deltaNorm);
    const weightData = new Float32Array(Math.max(4, targetCount));
    const weights = createBuffer(device, 'morph target weights', bytesOf(weightData), STORAGE | COPY_DST);
    buffers.push(weights);
    const positionOutput = device.createBuffer({ label: 'morphed positions STORAGE|VERTEX', size: outputBytes, usage: STORAGE | VERTEX | COPY_SRC });
    buffers.push(positionOutput);
    const normalOutput = device.createBuffer({ label: 'morphed normals STORAGE|VERTEX', size: outputBytes, usage: STORAGE | VERTEX | COPY_SRC });
    buffers.push(normalOutput);
    const status = device.createBuffer({ label: 'morph validation status', size: 4, usage: STORAGE | COPY_SRC });
    buffers.push(status);
    const paramsData = new Uint32Array([vertexCount, targetCount, 0, 0]);
    const paramsBytes = new Uint8Array(paramsData.byteLength);
    paramsBytes.set(new Uint8Array(paramsData.buffer));
    const params = createBuffer(device, 'morph compute parameters', paramsBytes, UNIFORM);
    buffers.push(params);

    const clearModule = device.createShaderModule({ label: 'morph validation clear shader', code: CLEAR_WGSL });
    const module = device.createShaderModule({ label: 'experimental POSITION/NORMAL morph compute', code: WGSL });
    const allocationValidation = device.popErrorScope();
    errorScopeDepth -= 1;
    const allocationOutOfMemory = device.popErrorScope();
    errorScopeDepth -= 1;
    const [allocationValidationError, allocationOutOfMemoryError] = await Promise.all([
      allocationValidation,
      allocationOutOfMemory,
    ]);
    if (allocationValidationError) {
      throw new GltfGpuMorphError(`WebGPU morph buffer setup validation failed: ${allocationValidationError.message}`);
    }
    if (allocationOutOfMemoryError) {
      throw new GltfGpuMorphError(`WebGPU morph buffer setup out-of-memory: ${allocationOutOfMemoryError.message}`);
    }
    for (const [label, shaderModule] of [['clear', clearModule], ['morph', module]] as const) {
      const compilation = await shaderModule.getCompilationInfo();
      const errors = compilation.messages
        .filter((message) => message.type === 'error')
        .map((message) => `${message.lineNum}:${message.linePos} ${message.message}`);
      if (errors.length > 0) {
        throw new GltfGpuMorphError(`WGSL ${label} shader compilation failed:\\n${errors.join('\\n')}`);
      }
    }
    const clearPipeline = await device.createComputePipelineAsync({
      label: 'morph validation clear pipeline',
      layout: 'auto',
      compute: { module: clearModule, entryPoint: 'clearStatus' },
    });
    const morphPipeline = await device.createComputePipelineAsync({
      label: 'morph attributes compute pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'morph' },
    });
    device.pushErrorScope('out-of-memory');
    errorScopeDepth = 1;
    try {
      device.pushErrorScope('validation');
      errorScopeDepth = 2;
    } catch (error) {
      const oomScope = device.popErrorScope();
      errorScopeDepth = 0;
      void oomScope.catch(() => {});
      throw error;
    }
    const clearBindGroup = device.createBindGroup({
      layout: clearPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: status } }],
    });
    const bindGroup = device.createBindGroup({
      layout: morphPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: basePos } },
        { binding: 1, resource: { buffer: baseNorm } },
        { binding: 2, resource: { buffer: deltaPos } },
        { binding: 3, resource: { buffer: deltaNorm } },
        { binding: 4, resource: { buffer: weights } },
        { binding: 5, resource: { buffer: positionOutput } },
        { binding: 6, resource: { buffer: normalOutput } },
        { binding: 7, resource: { buffer: status } },
        { binding: 8, resource: { buffer: params } },
      ],
    });
    const bindValidation = device.popErrorScope();
    errorScopeDepth -= 1;
    const bindOutOfMemory = device.popErrorScope();
    errorScopeDepth -= 1;
    const [validationError, outOfMemoryError] = await Promise.all([bindValidation, bindOutOfMemory]);
    if (validationError) throw new GltfGpuMorphError(`WebGPU morph bind-group validation failed: ${validationError.message}`);
    if (outOfMemoryError) throw new GltfGpuMorphError(`WebGPU morph bind-group out-of-memory: ${outOfMemoryError.message}`);

    return {
      vertexCount,
      targetCount,
      positionsBuffer: positionOutput,
      normalsBuffer: normalOutput,
      updateWeights(nextWeights: ArrayLike<number>): void {
        if (disposed) throw new GltfGpuMorphError('morph deformer has been disposed');
        const packedWeights = validateGltfGpuMorphWeights(nextWeights, targetCount);
        device.queue.writeBuffer(weights, 0, bytesOf(packedWeights));
      },
      encode(encoder: GPUCommandEncoder): void {
        if (disposed) throw new GltfGpuMorphError('morph deformer has been disposed');
        const clear = encoder.beginComputePass({ label: 'clear morph validation status' });
        clear.setPipeline(clearPipeline);
        clear.setBindGroup(0, clearBindGroup);
        clear.dispatchWorkgroups(1);
        clear.end();
        const morph = encoder.beginComputePass({ label: 'morph POSITION and NORMAL targets' });
        morph.setPipeline(morphPipeline);
        morph.setBindGroup(0, bindGroup);
        morph.dispatchWorkgroups(Math.ceil(vertexCount / WORKGROUP_SIZE));
        morph.end();
      },
      copyValidationStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, destinationOffset = 0): void {
        if (disposed) throw new GltfGpuMorphError('morph deformer has been disposed');
        if (!Number.isSafeInteger(destinationOffset) || destinationOffset < 0 || destinationOffset % 4 !== 0) {
          throw new GltfGpuMorphError('status destination offset must be a non-negative multiple of 4');
        }
        encoder.copyBufferToBuffer(status, 0, destination, destinationOffset, 4);
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of buffers) buffer.destroy();
      },
    };
  } catch (error) {
    const pendingScopes: Promise<GPUError | null>[] = [];
    while (errorScopeDepth > 0) {
      errorScopeDepth -= 1;
      try { pendingScopes.push(device.popErrorScope()); } catch { /* Keep the original setup failure. */ }
    }
    await Promise.allSettled(pendingScopes);
    for (const buffer of buffers) buffer.destroy();
    if (error instanceof GltfGpuMorphError) throw error;
    throw new GltfGpuMorphError(error instanceof Error ? error.message : String(error));
  }
}
