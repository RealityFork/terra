/**
 * Standalone glTF TANGENT morph prototype.
 *
 * Base tangents are packed VEC4 (xyz direction + handedness sign). Morph target
 * accessors are dense FLOAT VEC3 displacements; only xyz is accumulated and
 * normalized. The base w sign is copied bit-for-bit and is never displaced.
 * This helper does not apply skinning, transform matrices, bitangent generation,
 * normal re-orthogonalization, viewer integration, or draw suppression.
 *
 * The GPU path reports invalid/overflowed tangents through a status word and
 * writes a safe zero xyz with the original w for the affected vertex. It uses a
 * <=1e-20 length floor for GPU safety; the CPU helper mirrors that floor.
 * Callers own encoder submission ordering: write weights, encode this helper,
 * enqueue any consumer of its output, and submit before changing weights again.
 */
const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const VERTEX = 0x20;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;
const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;
const sharedBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;
const typedArrayPrototype = Object.getPrototypeOf(Float32Array.prototype) as object;
const typedArrayLength = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'length')?.get;
const typedArrayBuffer = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')?.get;

export class GltfMorphTangentError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphTangentError';
  }
}

export interface GltfMorphTangentSource {
  /** Packed base tangent VEC4 array: xyz normalized tangent, w exactly -1 or +1. */
  readonly tangents: Float32Array;
  /** Ordered dense xyz tangent deltas; undefined target data contributes zero. */
  readonly targets: readonly (Float32Array | undefined)[];
}

export interface GltfMorphTangentOptions {
  readonly maxVertices?: number;
  readonly maxTargets?: number;
  /** Per-deformer GPU buffer cap. Excludes CPU snapshots, caller buffers and driver overhead. */
  readonly maxGpuBufferBytes?: number;
}

export interface GltfMorphTangentCpuResult {
  readonly tangents: Float32Array;
}

export interface GltfMorphTangentValidated {
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly gpuBufferBytes: number;
}

const TANGENT_SOURCE_SNAPSHOT_BRAND: unique symbol = Symbol('GltfMorphTangentSourceSnapshot');
export interface GltfMorphTangentSourceSnapshot extends GltfMorphTangentValidated {
  readonly [TANGENT_SOURCE_SNAPSHOT_BRAND]: true;
}
const preparedTangentSources = new WeakMap<object, ReturnType<typeof validateSource>>();

/**
 * Owned per-primitive tangent deformer. Output and status buffers are borrowed
 * and must not be destroyed by the caller. Call dispose() after device loss;
 * loss prevents further methods but does not auto-release owned buffers.
 */
export interface GltfGpuMorphTangentDeformer {
  readonly vertexCount: number;
  readonly targetCount: number;
  /** Borrowed STORAGE|VERTEX output, packed float32x4. Instance owns it. */
  readonly tangentsBuffer: GPUBuffer;
  /** Borrowed STORAGE|COPY_SRC status word for setup-only diagnostics. */
  readonly statusBuffer: GPUBuffer;
  updateWeights(weights: ArrayLike<number>): void;
  /** Clears status, then computes normalized xyz and copies base handedness. */
  encode(encoder: GPUCommandEncoder): void;
  /** Setup-only diagnostic copy; destination must be COPY_DST and at least 4 bytes at offset. */
  copyStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, destinationOffset?: number): void;
  dispose(): void;
}

const WGSL = `
struct Vec4Array { values: array<vec4<f32>> };
struct FloatArray { values: array<f32> };
struct Params { vertexCount: u32, targetCount: u32, pad0: u32, pad1: u32 };

@group(0) @binding(0) var<storage, read> baseTangents: Vec4Array;
@group(0) @binding(1) var<storage, read> tangentDeltas: Vec4Array;
@group(0) @binding(2) var<storage, read> weights: FloatArray;
@group(0) @binding(3) var<storage, read_write> outputTangents: Vec4Array;
@group(0) @binding(4) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(5) var<uniform> params: Params;

fn finiteScalar(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}
fn finiteVec3(value: vec3<f32>) -> bool {
  return finiteScalar(value.x) && finiteScalar(value.y) && finiteScalar(value.z);
}
fn failVertex(vertex: u32, handedness: f32, code: u32) {
  atomicOr(&status, code);
  outputTangents.values[vertex] = vec4<f32>(0.0, 0.0, 0.0, handedness);
}

@compute @workgroup_size(64)
fn morphTangents(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }
  let base = baseTangents.values[vertex];
  let handedness = base.w;
  var tangent = base.xyz;
  if (!finiteVec3(tangent) || !(handedness == -1.0 || handedness == 1.0)) {
    failVertex(vertex, handedness, 1u);
    return;
  }
  for (var targetIndex = 0u; targetIndex < params.targetCount; targetIndex += 1u) {
    let deltaIndex = targetIndex * params.vertexCount + vertex;
    tangent += tangentDeltas.values[deltaIndex].xyz * weights.values[targetIndex];
    if (!finiteVec3(tangent)) {
      failVertex(vertex, handedness, 1u);
      return;
    }
  }

  let scale = max(max(abs(tangent.x), abs(tangent.y)), abs(tangent.z));
  if (!finiteScalar(scale) || !(scale > 0.0) || scale <= 1.0e-20 / 1.732051) {
    failVertex(vertex, handedness, 2u);
    return;
  }
  var scaled = tangent;
  if (scale > 1.0e19) {
    scaled = tangent * 2.710505431213761e-20;
  } else {
    scaled = tangent / scale;
  }
  let length = sqrt(dot(scaled, scaled));
  if (!finiteScalar(length) || !(length > 0.0) ||
      (scale <= 1.0e19 && scale <= 1.0e-20 / length)) {
    failVertex(vertex, handedness, 2u);
    return;
  }
  outputTangents.values[vertex] = vec4<f32>(scaled / length, handedness);
}
`;

const CLEAR_WGSL = `
@group(0) @binding(0) var<storage, read_write> status: atomic<u32>;
@compute @workgroup_size(1)
fn clearStatus() {
  atomicStore(&status, 0u);
}
`;

function isShared(buffer: ArrayBufferLike): boolean {
  if (!sharedBufferByteLength) return false;
  try {
    sharedBufferByteLength.call(buffer);
    return true;
  } catch {
    return false;
  }
}

function snapshot(values: unknown, label: string, expectedLength?: number): Float32Array {
  if (!(values instanceof Float32Array) || !typedArrayLength || !typedArrayBuffer) {
    throw new GltfMorphTangentError(label + ' must be a Float32Array');
  }
  let length: number;
  let buffer: ArrayBufferLike;
  try {
    length = typedArrayLength.call(values) as number;
    buffer = typedArrayBuffer.call(values) as ArrayBufferLike;
  } catch {
    throw new GltfMorphTangentError(label + ' must be an attached Float32Array');
  }
  if (isShared(buffer)) throw new GltfMorphTangentError(label + ' cannot use SharedArrayBuffer-backed data');
  if (expectedLength !== undefined && length !== expectedLength) {
    throw new GltfMorphTangentError(label + ' length must equal ' + expectedLength);
  }
  const result = new Float32Array(length);
  for (let index = 0; index < length; index += 1) {
    const value = values[index]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new GltfMorphTangentError(label + ' component ' + index + ' must be finite Float32');
    }
    result[index] = value;
  }
  return result;
}

function limit(value: unknown, fallback: number, label: string): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isSafeInteger(resolved) || resolved < 1) {
    throw new GltfMorphTangentError(label + ' must be a positive safe integer');
  }
  return resolved;
}

function weightsSnapshot(weights: ArrayLike<number>, targetCount: number): Float32Array {
  if (weights === null || typeof weights !== 'object' ||
      !Number.isSafeInteger(weights.length) || weights.length !== targetCount) {
    throw new GltfMorphTangentError('weights length must equal target count ' + targetCount);
  }
  const packed = new Float32Array(Math.max(4, targetCount));
  for (let index = 0; index < targetCount; index += 1) {
    const value = weights[index]!;
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new GltfMorphTangentError('weight ' + index + ' must be finite Float32');
    }
    packed[index] = rounded;
  }
  return packed;
}

function normalizedTangent(x: number, y: number, z: number, vertex: number): [number, number, number] {
  const scale = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  if (!Number.isFinite(scale) || !(scale > 0) || scale <= 1e-20 / 1.732051) {
    throw new GltfMorphTangentError('morphed tangent vertex ' + vertex + ' is zero, near-zero, or non-finite');
  }
  const sx = x / scale;
  const sy = y / scale;
  const sz = z / scale;
  const length = Math.hypot(sx, sy, sz);
  if (!Number.isFinite(length) || !(length > 0) || scale <= 1e-20 / length) {
    throw new GltfMorphTangentError('morphed tangent vertex ' + vertex + ' is zero, near-zero, or non-finite');
  }
  return [Math.fround(sx / length), Math.fround(sy / length), Math.fround(sz / length)];
}

function validateSource(source: GltfMorphTangentSource, options: GltfMorphTangentOptions = {}) {
  if (source === null || typeof source !== 'object') {
    throw new GltfMorphTangentError('source must be an object');
  }
  const rawTargets = source.targets;
  if (!Array.isArray(rawTargets)) throw new GltfMorphTangentError('source.targets must be an array');
  const rawTangents = source.tangents;
  if (!(rawTangents instanceof Float32Array) || !typedArrayLength || !typedArrayBuffer) {
    throw new GltfMorphTangentError('base TANGENT must be a Float32Array');
  }
  let rawLength: number;
  let rawBuffer: ArrayBufferLike;
  try {
    rawLength = typedArrayLength.call(rawTangents) as number;
    rawBuffer = typedArrayBuffer.call(rawTangents) as ArrayBufferLike;
  } catch {
    throw new GltfMorphTangentError('base TANGENT must be an attached Float32Array');
  }
  if (isShared(rawBuffer)) throw new GltfMorphTangentError('base TANGENT cannot use SharedArrayBuffer-backed data');
  if (rawLength < 4 || rawLength % 4 !== 0) {
    throw new GltfMorphTangentError('base TANGENT must contain packed VEC4 values');
  }
  const vertexCount = rawLength / 4;
  const targetCount = rawTargets.length;
  if (targetCount > 0xffffffff) throw new GltfMorphTangentError('target count exceeds u32');
  const maxVertices = limit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxTargets = limit(options.maxTargets, DEFAULT_MAX_TARGETS, 'maxTargets');
  if (vertexCount > maxVertices) throw new GltfMorphTangentError('vertex count exceeds maxVertices (' + maxVertices + ')');
  if (targetCount > maxTargets) throw new GltfMorphTangentError('target count exceeds maxTargets (' + maxTargets + ')');
  const gpuBufferBytes = estimateBytes(vertexCount, targetCount);
  const maxGpuBufferBytes = limit(options.maxGpuBufferBytes, DEFAULT_MAX_GPU_BYTES, 'maxGpuBufferBytes');
  if (gpuBufferBytes > maxGpuBufferBytes) {
    throw new GltfMorphTangentError('tangent morph buffers exceed maxGpuBufferBytes (' + maxGpuBufferBytes + ')');
  }

  const tangents = snapshot(rawTangents, 'base TANGENT');
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const handedness = tangents[vertex * 4 + 3]!;
    if (handedness !== -1 && handedness !== 1) {
      throw new GltfMorphTangentError('base TANGENT w must be exactly -1 or +1 at vertex ' + vertex);
    }
  }
  const targets: Array<Float32Array | undefined> = [];
  for (let target = 0; target < targetCount; target += 1) {
    const delta = rawTargets[target];
    targets.push(delta === undefined ? undefined : snapshot(delta, 'target ' + target + ' TANGENT delta', vertexCount * 3));
  }
  return { tangents, targets, vertexCount, targetCount, gpuBufferBytes };
}

export function estimateGltfMorphTangentGpuBufferBytes(vertexCount: number, targetCount: number): number {
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 ||
      !Number.isSafeInteger(targetCount) || targetCount < 0 || targetCount > 0xffffffff) {
    throw new GltfMorphTangentError('vertexCount and targetCount must be safe integers in range');
  }
  const bytes = vertexCount * 16 + Math.max(16, vertexCount * targetCount * 16) +
    Math.max(16, targetCount * 4) + vertexCount * 16 + 4 + 16;
  if (!Number.isSafeInteger(bytes) || bytes > 0xffffffff) {
    throw new GltfMorphTangentError('tangent morph GPU buffer size exceeds u32 allocation range');
  }
  return bytes;
}

function estimateBytes(vertexCount: number, targetCount: number): number {
  return estimateGltfMorphTangentGpuBufferBytes(vertexCount, targetCount);
}

/** CPU oracle: add weighted VEC3 tangent deltas, normalize xyz, preserve tangent.w. */
export function morphGltfTangentsCpu(source: GltfMorphTangentSource, weights: ArrayLike<number>): GltfMorphTangentCpuResult {
  const prepared = validateSource(source);
  const packedWeights = weightsSnapshot(weights, prepared.targetCount);
  const output = new Float32Array(prepared.tangents.length);
  for (let vertex = 0; vertex < prepared.vertexCount; vertex += 1) {
    const base = vertex * 4;
    let x = prepared.tangents[base]!;
    let y = prepared.tangents[base + 1]!;
    let z = prepared.tangents[base + 2]!;
    for (let target = 0; target < prepared.targetCount; target += 1) {
      const deltas = prepared.targets[target];
      if (!deltas) continue;
      const weight = packedWeights[target]!;
      const deltaBase = vertex * 3;
      x += deltas[deltaBase]! * weight;
      y += deltas[deltaBase + 1]! * weight;
      z += deltas[deltaBase + 2]! * weight;
      if (![x, y, z].every(Number.isFinite) || ![Math.fround(x), Math.fround(y), Math.fround(z)].every(Number.isFinite)) {
        throw new GltfMorphTangentError('morphed tangent vertex ' + vertex + ' exceeds finite Float32 range');
      }
    }
    const normalized = normalizedTangent(x, y, z, vertex);
    output[base] = normalized[0];
    output[base + 1] = normalized[1];
    output[base + 2] = normalized[2];
    output[base + 3] = prepared.tangents[base + 3]!;
  }
  return { tangents: output };
}

function packedVec4(values: Float32Array, vertexCount: number): Float32Array {
  const packed = new Float32Array(vertexCount * 4);
  packed.set(values);
  return packed;
}

function packedDeltaTargets(targets: readonly (Float32Array | undefined)[], vertexCount: number): Float32Array {
  const packed = new Float32Array(Math.max(4, targets.length * vertexCount * 4));
  for (let target = 0; target < targets.length; target += 1) {
    const delta = targets[target];
    if (!delta) continue;
    const targetBase = target * vertexCount * 4;
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const src = vertex * 3;
      const dst = targetBase + vertex * 4;
      packed[dst] = delta[src]!;
      packed[dst + 1] = delta[src + 1]!;
      packed[dst + 2] = delta[src + 2]!;
    }
  }
  return packed;
}

function asBytes(values: Float32Array | Uint32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(values.byteLength);
  bytes.set(new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength));
  return bytes;
}

function createMappedBuffer(device: GPUDevice, label: string, values: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(4, values.byteLength), usage, mappedAtCreation: true });
  try {
    new Uint8Array(buffer.getMappedRange()).set(asBytes(values));
    buffer.unmap();
    return buffer;
  } catch (error) {
    try { buffer.destroy(); } catch { /* Preserve the mapping error. */ }
    throw error;
  }
}

function scopedSync<T>(device: GPUDevice, operation: () => T): { readonly value: T; readonly errors: Promise<readonly (GPUError | null)[]> } {
  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const pending = device.popErrorScope();
    void pending.catch(() => {});
    throw error;
  }
  let value: T;
  try {
    value = operation();
  } catch (error) {
    const validation = device.popErrorScope();
    const oom = device.popErrorScope();
    void Promise.all([validation, oom]).catch(() => {});
    throw error;
  }
  const validation = device.popErrorScope();
  const oom = device.popErrorScope();
  return { value, errors: Promise.all([validation, oom]) };
}

function assertScopeErrors(errors: readonly (GPUError | null)[]): void {
  const error = errors.find((entry) => entry !== null);
  if (error) throw new GltfMorphTangentError('WebGPU tangent morph setup failed: ' + error.message);
}

/**
 * Snapshot and validate caller data once into a private, opaque handle. The
 * handle exposes counts only and can be passed to the GPU factory without
 * rereading caller arrays.
 */
export function prepareGltfMorphTangentSource(
  source: GltfMorphTangentSource,
  options: GltfMorphTangentOptions = {},
): GltfMorphTangentSourceSnapshot {
  const data = validateSource(source, options);
  const snapshot = Object.freeze({
    vertexCount: data.vertexCount,
    targetCount: data.targetCount,
    gpuBufferBytes: data.gpuBufferBytes,
  }) as GltfMorphTangentSourceSnapshot;
  preparedTangentSources.set(snapshot, data);
  return snapshot;
}

/** Bounded GPU compute deformer for POSITION-independent tangent data. */
export async function createGltfGpuMorphTangentDeformer(
  device: GPUDevice,
  source: GltfMorphTangentSource | GltfMorphTangentSourceSnapshot,
  options: GltfMorphTangentOptions = {},
): Promise<GltfGpuMorphTangentDeformer> {
  if (device === null || typeof device !== 'object') throw new GltfMorphTangentError('device must be a GPUDevice');
  const prepared = preparedTangentSources.get(source as object) ?? validateSource(source as GltfMorphTangentSource, options);
  const maxVertices = limit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxTargets = limit(options.maxTargets, DEFAULT_MAX_TARGETS, 'maxTargets');
  const maxGpuBufferBytes = limit(options.maxGpuBufferBytes, DEFAULT_MAX_GPU_BYTES, 'maxGpuBufferBytes');
  if (prepared.vertexCount > maxVertices) throw new GltfMorphTangentError('vertex count exceeds maxVertices (' + maxVertices + ')');
  if (prepared.targetCount > maxTargets) throw new GltfMorphTangentError('target count exceeds maxTargets (' + maxTargets + ')');
  if (prepared.gpuBufferBytes > maxGpuBufferBytes) {
    throw new GltfMorphTangentError('tangent morph buffers exceed maxGpuBufferBytes (' + maxGpuBufferBytes + ')');
  }
  const limits = device.limits;
  const baseBytes = prepared.vertexCount * 16;
  const deltaBytes = Math.max(16, prepared.targetCount * prepared.vertexCount * 16);
  const weightBytes = Math.max(16, prepared.targetCount * 4);
  if (baseBytes > limits.maxBufferSize || deltaBytes > limits.maxBufferSize ||
      weightBytes > limits.maxBufferSize || 4 > limits.maxBufferSize || 16 > limits.maxBufferSize ||
      16 > limits.maxUniformBufferBindingSize) {
    throw new GltfMorphTangentError('tangent morph buffers exceed device maxBufferSize or uniform binding size');
  }
  if (baseBytes > limits.maxStorageBufferBindingSize || deltaBytes > limits.maxStorageBufferBindingSize ||
      weightBytes > limits.maxStorageBufferBindingSize || 4 > limits.maxStorageBufferBindingSize) {
    throw new GltfMorphTangentError('tangent morph buffers exceed device maxStorageBufferBindingSize');
  }
  const groups = Math.ceil(prepared.vertexCount / WORKGROUP_SIZE);
  if (groups > limits.maxComputeWorkgroupsPerDimension || limits.maxStorageBuffersPerShaderStage < 5) {
    throw new GltfMorphTangentError('device lacks required tangent morph storage or workgroup limits');
  }

  const buffers: GPUBuffer[] = [];
  const loss = { lost: false };
  void device.lost.then(() => { loss.lost = true; }, () => { loss.lost = true; });
  try {
    const setup = scopedSync(device, () => {
      const base = createMappedBuffer(device, 'base TANGENT vec4', packedVec4(prepared.tangents, prepared.vertexCount), STORAGE);
      buffers.push(base);
      const deltas = createMappedBuffer(device, 'TANGENT deltas vec4', packedDeltaTargets(prepared.targets, prepared.vertexCount), STORAGE);
      buffers.push(deltas);
      const weightData = new Float32Array(Math.max(4, prepared.targetCount));
      const weights = createMappedBuffer(device, 'morph tangent weights', weightData, STORAGE | COPY_DST);
      buffers.push(weights);
      const output = device.createBuffer({
        label: 'morphed TANGENT STORAGE|VERTEX',
        size: prepared.vertexCount * 16,
        usage: STORAGE | VERTEX | COPY_SRC,
      });
      buffers.push(output);
      const status = device.createBuffer({ label: 'morph tangent status', size: 4, usage: STORAGE | COPY_SRC });
      buffers.push(status);
      const params = createMappedBuffer(
        device,
        'morph tangent parameters',
        new Uint32Array([prepared.vertexCount, prepared.targetCount, 0, 0]),
        UNIFORM,
      );
      buffers.push(params);
      const module = device.createShaderModule({ label: 'TANGENT morph shader', code: WGSL });
      const clearModule = device.createShaderModule({ label: 'TANGENT morph status clear shader', code: CLEAR_WGSL });
      return { base, deltas, weights, output, status, params, module, clearModule };
    });
    assertScopeErrors(await setup.errors);
    if (loss.lost) throw new GltfMorphTangentError('GPU device was lost during tangent morph setup');

    const [pipeline, clearPipeline, moduleInfo, clearInfo] = await Promise.all([
      device.createComputePipelineAsync({
        label: 'TANGENT morph pipeline',
        layout: 'auto',
        compute: { module: setup.value.module, entryPoint: 'morphTangents' },
      }),
      device.createComputePipelineAsync({
        label: 'TANGENT morph status clear pipeline',
        layout: 'auto',
        compute: { module: setup.value.clearModule, entryPoint: 'clearStatus' },
      }),
      setup.value.module.getCompilationInfo(),
      setup.value.clearModule.getCompilationInfo(),
    ]);
    for (const info of [moduleInfo, clearInfo]) {
      const errors = info.messages.filter((message) => message.type === 'error');
      if (errors.length) {
        throw new GltfMorphTangentError('TANGENT morph WGSL compilation failed: ' +
          errors.map((message) => message.message).join('; '));
      }
    }
    if (loss.lost) throw new GltfMorphTangentError('GPU device was lost during tangent morph setup');

    const bindSetup = scopedSync(device, () => {
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: setup.value.base } },
          { binding: 1, resource: { buffer: setup.value.deltas } },
          { binding: 2, resource: { buffer: setup.value.weights } },
          { binding: 3, resource: { buffer: setup.value.output } },
          { binding: 4, resource: { buffer: setup.value.status } },
          { binding: 5, resource: { buffer: setup.value.params } },
        ],
      });
      const clearBindGroup = device.createBindGroup({
        layout: clearPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: setup.value.status } }],
      });
      return { bindGroup, clearBindGroup };
    });
    const { bindGroup, clearBindGroup } = bindSetup.value;
    assertScopeErrors(await bindSetup.errors);
    if (loss.lost) throw new GltfMorphTangentError('GPU device was lost during tangent morph setup');

    let disposed = false;
    const api: GltfGpuMorphTangentDeformer = {
      vertexCount: prepared.vertexCount,
      targetCount: prepared.targetCount,
      tangentsBuffer: setup.value.output,
      statusBuffer: setup.value.status,
      updateWeights(nextWeights): void {
        if (disposed || loss.lost) throw new GltfMorphTangentError('tangent morph deformer is disposed or device-lost');
        const packed = weightsSnapshot(nextWeights, prepared.targetCount);
        device.queue.writeBuffer(setup.value.weights, 0, asBytes(packed));
      },
      encode(encoder): void {
        if (disposed || loss.lost) throw new GltfMorphTangentError('tangent morph deformer is disposed or device-lost');
        const clear = encoder.beginComputePass({ label: 'clear TANGENT morph status' });
        clear.setPipeline(clearPipeline);
        clear.setBindGroup(0, clearBindGroup);
        clear.dispatchWorkgroups(1);
        clear.end();
        const morph = encoder.beginComputePass({ label: 'morph TANGENT xyz and preserve w' });
        morph.setPipeline(pipeline);
        morph.setBindGroup(0, bindGroup);
        morph.dispatchWorkgroups(groups);
        morph.end();
      },
      copyStatus(encoder, destination, destinationOffset = 0): void {
        if (disposed || loss.lost) throw new GltfMorphTangentError('tangent morph deformer is disposed or device-lost');
        if (!Number.isSafeInteger(destinationOffset) || destinationOffset < 0 || destinationOffset % 4 !== 0) {
          throw new GltfMorphTangentError('status destination offset must be a non-negative multiple of 4');
        }
        encoder.copyBufferToBuffer(setup.value.status, 0, destination, destinationOffset, 4);
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of buffers) buffer.destroy();
      },
    };
    return Object.freeze(api);
  } catch (error) {
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* Preserve original failure. */ }
    }
    if (error instanceof GltfMorphTangentError) throw error;
    throw new GltfMorphTangentError(error instanceof Error ? error.message : String(error));
  }
}
