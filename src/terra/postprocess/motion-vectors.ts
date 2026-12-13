const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const MAX_F32 = 3.4028234663852886e38;
const DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024 * 1024;
const MIN_CLIP_W = 1e-7;

export class TerraMotionVectorError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraMotionVectorError';
  }
}

export interface TerraMotionVectorCpuResult {
  /** Per vertex: previousUV-currentUV in xy, historyValid as 0/1 in z, zero padding in w. */
  readonly values: Float32Array;
  readonly validCount: number;
}

/**
 * CPU reference for positions that have already been deformed by their skin/morph
 * path. Inputs are packed Float32 VEC4; xyz is position and w is ignored. Motion
 * is previousUV-currentUV in top-left-origin UV coordinates. A consumer reprojects
 * current UV by adding xy. Missing previous positions/matrix or an invalid clip
 * produces (0,0,0,0), meaning use the current sample with no temporal history.
 */
export function computeTerraMotionVectorsCpu(
  currentPositions: Float32Array,
  currentViewProjection: ArrayLike<number>,
  previousPositions?: Float32Array,
  previousViewProjection?: ArrayLike<number>,
): TerraMotionVectorCpuResult {
  validatePackedPositions(currentPositions, 'currentPositions');
  const count = currentPositions.length / 4;
  const currentMatrix = snapshotMatrix(currentViewProjection, 'currentViewProjection');
  const hasHistory = previousPositions !== undefined && previousViewProjection !== undefined;
  if (hasHistory) {
    validatePackedPositions(previousPositions, 'previousPositions');
    if (previousPositions.length !== currentPositions.length) {
      throw new TerraMotionVectorError('current and previous position counts must match');
    }
  }
  const previousMatrix = hasHistory
    ? snapshotMatrix(previousViewProjection, 'previousViewProjection')
    : undefined;
  const outputBytes = count * 16;
  if (!Number.isSafeInteger(outputBytes) || outputBytes > DEFAULT_MAX_OUTPUT_BYTES) {
    throw new TerraMotionVectorError('CPU motion-vector output exceeds default 64 MiB cap');
  }
  const values = new Float32Array(count * 4);
  if (!hasHistory) return { values, validCount: 0 };

  let validCount = 0;
  for (let vertex = 0; vertex < count; vertex += 1) {
    const offset = vertex * 4;
    const current = clipPosition(currentMatrix, currentPositions[offset]!, currentPositions[offset + 1]!, currentPositions[offset + 2]!);
    const previous = clipPosition(previousMatrix!, previousPositions![offset]!, previousPositions![offset + 1]!, previousPositions![offset + 2]!);
    const currentUv = clipToUv(current);
    const previousUv = clipToUv(previous);
    if (currentUv === undefined || previousUv === undefined) continue;
    const dx = Math.fround(previousUv[0] - currentUv[0]);
    const dy = Math.fround(previousUv[1] - currentUv[1]);
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) continue;
    values[offset] = dx;
    values[offset + 1] = dy;
    values[offset + 2] = 1;
    validCount += 1;
  }
  return { values, validCount };
}

function validatePackedPositions(value: unknown, label: string): asserts value is Float32Array {
  if (!(value instanceof Float32Array) || value.length === 0 || value.length % 4 !== 0) {
    throw new TerraMotionVectorError(label + ' must be nonempty packed Float32 VEC4 positions');
  }
  for (let index = 0; index < value.length; index += 1) {
    if (!Number.isFinite(value[index]) || !Number.isFinite(Math.fround(value[index]!))) {
      throw new TerraMotionVectorError(label + ' contains a non-finite Float32 value');
    }
  }
}
function snapshotMatrix(values: ArrayLike<number>, label: string): Float32Array {
  if (!values || values.length !== 16) throw new TerraMotionVectorError(label + ' must contain 16 matrix values');
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = values[index]!;
    const f32 = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(f32)) {
      throw new TerraMotionVectorError(label + ' must contain finite Float32 values');
    }
    result[index] = f32;
  }
  return result;
}
function clipPosition(
  matrix: Float32Array,
  x: number,
  y: number,
  z: number,
): readonly [number, number, number, number] {
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
    matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]!,
  ];
}
function clipToUv(clip: readonly [number, number, number, number]): readonly [number, number] | undefined {
  if (clip.some((value) => !Number.isFinite(value) || Math.abs(value) > MAX_F32) || !(clip[3] > MIN_CLIP_W)) {
    return undefined;
  }
  const ndcX = clip[0] / clip[3];
  const ndcY = clip[1] / clip[3];
  const ndcZ = clip[2] / clip[3];
  if (![ndcX, ndcY, ndcZ].every(Number.isFinite) ||
      ndcX < -1 || ndcX > 1 || ndcY < -1 || ndcY > 1 || ndcZ < 0 || ndcZ > 1) {
    return undefined;
  }
  return [ndcX * 0.5 + 0.5, 0.5 - ndcY * 0.5];
}

const MOTION_VECTOR_WGSL = `
struct Params {
  currentViewProjection: mat4x4<f32>,
  previousViewProjection: mat4x4<f32>,
  vertexCount: u32,
  historyValid: u32,
  padding: vec2<u32>,
};
@group(0) @binding(0) var<storage, read> currentPositions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> previousPositions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> motionOutput: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;

fn finite4(value: vec4<f32>) -> bool {
  return all(value == value) && all(abs(value) <= vec4<f32>(3.402823466e38));
}
fn clipValid(clip: vec4<f32>) -> bool {
  if (!finite4(clip) || clip.w <= 1e-7) { return false; }
  let ndc = clip.xyz / clip.w;
  return all(ndc == ndc) && all(abs(ndc.xy) <= vec2<f32>(1.0)) && ndc.z >= 0.0 && ndc.z <= 1.0;
}
fn clipToUv(clip: vec4<f32>) -> vec2<f32> {
  let ndc = clip.xyz / clip.w;
  return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let vertex = invocation.x;
  if (vertex >= params.vertexCount) { return; }
  if (params.historyValid == 0u) {
    motionOutput[vertex] = vec4<f32>(0.0);
    return;
  }
  let currentClip = params.currentViewProjection * vec4<f32>(currentPositions[vertex].xyz, 1.0);
  let previousClip = params.previousViewProjection * vec4<f32>(previousPositions[vertex].xyz, 1.0);
  if (!clipValid(currentClip) || !clipValid(previousClip)) {
    motionOutput[vertex] = vec4<f32>(0.0);
    return;
  }
  let currentUv = clipToUv(currentClip);
  let previousUv = clipToUv(previousClip);
  let motion = previousUv - currentUv;
  if (!all(motion == motion) || any(abs(motion) > vec2<f32>(3.402823466e38))) {
    motionOutput[vertex] = vec4<f32>(0.0);
    return;
  }
  motionOutput[vertex] = vec4<f32>(motion, 1.0, 0.0);
}
`;

interface DeviceLossState { lost: boolean; }

function observeDeviceLoss(device: GPUDevice): DeviceLossState {
  const state: DeviceLossState = { lost: false };
  const weakState = new WeakRef(state);
  void device.lost.then(
    () => { const live = weakState.deref(); if (live) live.lost = true; },
    () => { const live = weakState.deref(); if (live) live.lost = true; },
  );
  return state;
}

export interface TerraMotionVectorGpuPass {
  readonly vertexCount: number;
  readonly outputBuffer: GPUBuffer;
  readonly outputBytes: number;
  /** Writes matrices, dispatches once and submits. Source position buffers remain caller-owned. */
  submitFrame(currentViewProjection: ArrayLike<number>, previousViewProjection?: ArrayLike<number>): void;
  /** Caller must dispose after stopping submissions, including after device loss. */
  dispose(): void;
}

/**
 * GPU counterpart for already-deformed GPU position buffers. Source buffers must
 * be vec4-stride STORAGE buffers on this same device and remain alive until this
 * pass is disposed. Queue ordering is explicit: submit producer work before
 * submitFrame(); submitFrame() queues its compute and subsequent consumers on the
 * same queue. The helper owns only parameters/output/dummy source storage.
 * It checks source sizes and STORAGE usage, but cannot identify cross-device or
 * destroyed GPUBuffer objects before WebGPU validation. It never reads back data.
 * One instance owns one output buffer and has a fixed
 * vertex count; output is overwritten on every submission.
 */
export async function createTerraMotionVectorGpuPass(
  device: GPUDevice,
  currentPositions: GPUBuffer,
  previousPositions: GPUBuffer | undefined,
  vertexCount: number,
  maxOutputBytes = DEFAULT_MAX_OUTPUT_BYTES,
): Promise<TerraMotionVectorGpuPass> {
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1) {
    throw new TerraMotionVectorError('vertexCount must be a positive safe integer');
  }
  if (!Number.isSafeInteger(maxOutputBytes) || maxOutputBytes < 16) {
    throw new TerraMotionVectorError('maxOutputBytes must be a positive aligned safe integer');
  }
  const inputBytes = vertexCount * 16;
  const outputBytes = inputBytes;
  const paramsBytes = 144;
  if (!currentPositions || currentPositions.size < inputBytes || (currentPositions.usage & STORAGE) === 0) {
    throw new TerraMotionVectorError('currentPositions must be a sufficiently large STORAGE buffer');
  }
  if (previousPositions && (previousPositions.size < inputBytes || (previousPositions.usage & STORAGE) === 0)) {
    throw new TerraMotionVectorError('previousPositions must be a sufficiently large STORAGE buffer');
  }
  if (!Number.isSafeInteger(inputBytes) || outputBytes > maxOutputBytes ||
      inputBytes > device.limits.maxStorageBufferBindingSize ||
      outputBytes > device.limits.maxStorageBufferBindingSize ||
      inputBytes > device.limits.maxBufferSize || outputBytes > device.limits.maxBufferSize ||
      paramsBytes > device.limits.maxUniformBufferBindingSize ||
      Math.ceil(vertexCount / WORKGROUP_SIZE) > device.limits.maxComputeWorkgroupsPerDimension ||
      device.limits.maxStorageBuffersPerShaderStage < 3) {
    throw new TerraMotionVectorError('motion-vector buffers or dispatch exceed device limits');
  }

  const lossState = observeDeviceLoss(device);
  const owned: GPUBuffer[] = [];
  let paramsBuffer: GPUBuffer | undefined;
  let dummyPrevious: GPUBuffer | undefined;
  let outputBuffer: GPUBuffer | undefined;
  let pipeline: GPUComputePipeline | undefined;
  let bindGroup: GPUBindGroup | undefined;
  let disposed = false;

  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const popped = device.popErrorScope();
    void popped.catch(() => {});
    throw new TerraMotionVectorError('could not open validation error scope: ' + (error instanceof Error ? error.message : String(error)));
  }
  let setupError: unknown;
  try {
    paramsBuffer = device.createBuffer({
      label: 'motion-vector projection parameters',
      size: paramsBytes,
      usage: UNIFORM | COPY_DST,
    });
    owned.push(paramsBuffer);
    if (!previousPositions) {
      dummyPrevious = device.createBuffer({
        label: 'motion-vector absent history dummy',
        size: 16,
        usage: STORAGE | COPY_DST,
        mappedAtCreation: true,
      });
      owned.push(dummyPrevious);
      new Uint32Array(dummyPrevious.getMappedRange()).fill(0);
      dummyPrevious.unmap();
    }
    outputBuffer = device.createBuffer({
      label: 'current-to-previous motion vectors',
      size: outputBytes,
      usage: STORAGE | COPY_SRC,
    });
    owned.push(outputBuffer);
    const module = device.createShaderModule({ label: 'motion-vector compute WGSL', code: MOTION_VECTOR_WGSL });
    pipeline = device.createComputePipeline({
      label: 'motion-vector projection pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    bindGroup = device.createBindGroup({
      label: 'motion-vector fixed source bindings',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: currentPositions, offset: 0, size: inputBytes } },
        { binding: 1, resource: { buffer: previousPositions ?? dummyPrevious!, offset: 0, size: previousPositions ? inputBytes : 16 } },
        { binding: 2, resource: { buffer: outputBuffer, offset: 0, size: outputBytes } },
        { binding: 3, resource: { buffer: paramsBuffer } },
      ],
    });
  } catch (error) {
    setupError = error;
  }
  const validationPromise = device.popErrorScope();
  const oomPromise = device.popErrorScope();
  try {
    const errors = await Promise.all([validationPromise, oomPromise]);
    if (setupError) throw setupError;
    if (errors[0]) throw new TerraMotionVectorError('GPU validation rejected motion-vector setup: ' + errors[0].message);
    if (errors[1]) throw new TerraMotionVectorError('GPU ran out of memory during motion-vector setup');
  } catch (error) {
    bindGroup = undefined;
    pipeline = undefined;
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* rollback */ } }
    throw error instanceof TerraMotionVectorError
      ? error
      : new TerraMotionVectorError(error instanceof Error ? error.message : String(error));
  }

  if (lossState.lost) {
    bindGroup = undefined;
    pipeline = undefined;
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* rollback */ } }
    throw new TerraMotionVectorError('GPU device was lost during motion-vector setup');
  }

  const liveOutput = outputBuffer!;
  const liveParams = paramsBuffer!;
  const livePipeline = pipeline!;
  const liveBindGroup = bindGroup!;
  const workgroups = Math.ceil(vertexCount / WORKGROUP_SIZE);
  return Object.freeze({
    vertexCount,
    outputBuffer: liveOutput,
    outputBytes,
    submitFrame(currentViewProjection: ArrayLike<number>, previousViewProjection?: ArrayLike<number>): void {
      if (disposed) throw new TerraMotionVectorError('motion-vector pass is disposed');
      if (lossState.lost) throw new TerraMotionVectorError('GPU device is lost');
      const current = snapshotMatrix(currentViewProjection, 'currentViewProjection');
      const hasHistory = previousPositions !== undefined && previousViewProjection !== undefined;
      const previous = hasHistory
        ? snapshotMatrix(previousViewProjection, 'previousViewProjection')
        : new Float32Array(current);
      const uniformBytes = new ArrayBuffer(paramsBytes);
      new Float32Array(uniformBytes, 0, 32).set([...current, ...previous]);
      const uniform = new Uint32Array(uniformBytes);
      uniform[32] = vertexCount;
      uniform[33] = hasHistory ? 1 : 0;
      device.queue.writeBuffer(liveParams, 0, uniformBytes);
      const encoder = device.createCommandEncoder({ label: 'motion-vector pass frame' });
      const pass = encoder.beginComputePass({ label: 'motion-vector projection' });
      pass.setPipeline(livePipeline);
      pass.setBindGroup(0, liveBindGroup);
      pass.dispatchWorkgroups(workgroups);
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      bindGroup = undefined;
      pipeline = undefined;
      for (const buffer of owned) { try { buffer.destroy(); } catch { /* best effort */ } }
      owned.length = 0;
    },
  });
}
