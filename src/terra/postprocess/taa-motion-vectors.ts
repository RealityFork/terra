/**
 * Standalone bounded motion-vector projection for static geometry samples.
 *
 * Matrices are column-major Float32 4x4 and multiply column vectors:
 * currentClip = currentViewProjection * currentModel * localPosition.
 * The result stores backward motion in previous-frame pixel units
 * (previous pixel center minus current pixel center), matching
 * taa-resolve.ts. WebGPU NDC y is converted to top-left pixel coordinates.
 *
 * This projects points/vertices only; it does not rasterize or interpolate
 * triangle motion, handle camera jitter, clipping transitions, skinning, or
 * morph targets. Callers must reset temporal history on viewport/camera cuts.
 */
import { TERRA_TAA_MAX_PIXELS, TerraTaaResolveError } from './taa-resolve.ts';

export const TERRA_TAA_MOTION_MAX_SAMPLES = TERRA_TAA_MAX_PIXELS;
export const TERRA_TAA_MOTION_PARAMS_BYTES = 272;
export const TERRA_TAA_MOTION_WORKGROUP_SIZE = 64;
export const TERRA_TAA_MOTION_INVALID_SENTINEL = TERRA_TAA_MAX_PIXELS + 1;
const MAX_F32 = 3.4028234663852886e38;
const MIN_CLIP_W = 1e-7;
const STORAGE = 0x80;
const UNIFORM = 0x40;

export interface TerraTaaMotionInput {
  readonly positions: Float32Array;
  readonly currentModel: Float32Array;
  readonly previousModel: Float32Array;
  readonly currentViewProjection: Float32Array;
  readonly previousViewProjection: Float32Array;
  readonly width: number;
  readonly height: number;
}
export interface TerraTaaMotionLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
}
export interface TerraTaaMotionBufferSet {
  readonly positions: GPUBuffer;
  readonly output: GPUBuffer;
}
export interface TerraTaaMotionGpuConfig {
  readonly width: number;
  readonly height: number;
  readonly sampleCount: number;
  readonly buffers: TerraTaaMotionBufferSet;
}
export interface TerraTaaMotionValidated {
  readonly sampleCount: number;
  readonly inputBytes: number;
  readonly outputBytes: number;
  readonly workgroups: number;
}
export interface TerraTaaMotionSample {
  /** Backward motion, previous pixel center minus current pixel center. */
  readonly motionX: number;
  readonly motionY: number;
  readonly valid: boolean;
}

function assertMatrix(value: Float32Array, name: string): void {
  if (!(value instanceof Float32Array) || value.length !== 16) {
    throw new TerraTaaResolveError(name + ' must be a 16-value Float32Array');
  }
  for (const component of value) {
    if (!Number.isFinite(component) || Math.abs(component) > MAX_F32) {
      throw new TerraTaaResolveError(name + ' must contain finite float32 values');
    }
  }
}

function validateProjectionInput(input: TerraTaaMotionInput): void {
  if (input === null || typeof input !== 'object') throw new TerraTaaResolveError('motion input must be an object');
  const { width, height } = input;
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1 ||
      !Number.isSafeInteger(width * height) || width * height > TERRA_TAA_MAX_PIXELS) {
    throw new TerraTaaResolveError('motion viewport must have positive dimensions within the TAA pixel bound');
  }
  assertMatrix(input.currentModel, 'currentModel');
  assertMatrix(input.previousModel, 'previousModel');
  assertMatrix(input.currentViewProjection, 'currentViewProjection');
  assertMatrix(input.previousViewProjection, 'previousViewProjection');
}

function validateInput(input: TerraTaaMotionInput): number {
  validateProjectionInput(input);
  const { positions } = input;
  if (!(positions instanceof Float32Array) || positions.length === 0 || positions.length % 4 !== 0) {
    throw new TerraTaaResolveError('positions must be a non-empty Float32Array of homogeneous vec4 values');
  }
  const count = positions.length / 4;
  if (!Number.isSafeInteger(count) || count > TERRA_TAA_MOTION_MAX_SAMPLES) {
    throw new TerraTaaResolveError('motion sample count exceeds the bounded limit');
  }
  return count;
}

function f32(value: number): number {
  return Math.fround(value);
}

/** Column-major matrix times column vector, rounded at each f32 operation. */
function multiplyMatrixVector(matrix: Float32Array, vector: readonly number[]): [number, number, number, number] {
  const out: number[] = [0, 0, 0, 0];
  for (let row = 0; row < 4; row += 1) {
    let sum = f32(matrix[row]! * vector[0]!);
    sum = f32(sum + f32(matrix[4 + row]! * vector[1]!));
    sum = f32(sum + f32(matrix[8 + row]! * vector[2]!));
    sum = f32(sum + f32(matrix[12 + row]! * vector[3]!));
    out[row] = sum;
  }
  return out as [number, number, number, number];
}

function transformPoint(model: Float32Array, viewProjection: Float32Array, point: readonly number[]) {
  return multiplyMatrixVector(viewProjection, multiplyMatrixVector(model, point));
}

function invalidSample(): TerraTaaMotionSample {
  return Object.freeze({
    motionX: TERRA_TAA_MOTION_INVALID_SENTINEL,
    motionY: TERRA_TAA_MOTION_INVALID_SENTINEL,
    valid: false,
  });
}

function validClip(clip: readonly number[]): boolean {
  return clip.every(value => Number.isFinite(value) && Math.abs(value) <= MAX_F32) &&
    clip[3]! > MIN_CLIP_W && clip[2]! >= 0 && clip[2]! <= clip[3]!;
}

/** Project one static local-space point. Invalid/behind samples emit a TAA-rejected finite sentinel. */
export function projectTerraTaaMotionSample(
  input: TerraTaaMotionInput,
  localPosition: readonly [number, number, number, number],
): TerraTaaMotionSample {
  validateProjectionInput(input);
  if (localPosition.length !== 4 || !localPosition.every(Number.isFinite)) return invalidSample();
  const point = localPosition.map(f32);
  const current = transformPoint(input.currentModel, input.currentViewProjection, point);
  const previous = transformPoint(input.previousModel, input.previousViewProjection, point);
  if (!validClip(current) || !validClip(previous)) return invalidSample();

  const currentX = f32(f32(f32(current[0] / current[3]) * 0.5 + 0.5) * input.width);
  const currentY = f32(f32(0.5 - f32(current[1] / current[3]) * 0.5) * input.height);
  const previousX = f32(f32(f32(previous[0] / previous[3]) * 0.5 + 0.5) * input.width);
  const previousY = f32(f32(0.5 - f32(previous[1] / previous[3]) * 0.5) * input.height);
  const motionX = f32(previousX - currentX);
  const motionY = f32(previousY - currentY);
  if (!Number.isFinite(motionX) || !Number.isFinite(motionY) ||
      Math.abs(motionX) > TERRA_TAA_MAX_PIXELS || Math.abs(motionY) > TERRA_TAA_MAX_PIXELS) {
    return invalidSample();
  }
  return Object.freeze({ motionX, motionY, valid: true });
}

/** CPU oracle for a bounded set of local-space homogeneous points. Output vec4 is motion.xy, valid flag, reserved zero. */
export function computeTerraTaaMotionVectors(input: TerraTaaMotionInput): Float32Array {
  const count = validateInput(input);
  const output = new Float32Array(count * 4);
  for (let i = 0; i < count; i += 1) {
    const offset = i * 4;
    const sample = projectTerraTaaMotionSample(input, [
      input.positions[offset]!, input.positions[offset + 1]!,
      input.positions[offset + 2]!, input.positions[offset + 3]!,
    ]);
    output[offset] = sample.motionX;
    output[offset + 1] = sample.motionY;
    output[offset + 2] = sample.valid ? 1 : 0;
  }
  return output;
}

/** Pack the 272-byte uniform block shared by the standalone WGSL compute pass. */
export function packTerraTaaMotionParams(input: TerraTaaMotionInput): Uint8Array {
  validateInput(input);
  const buffer = new ArrayBuffer(TERRA_TAA_MOTION_PARAMS_BYTES);
  const floats = new Float32Array(buffer);
  floats.set(input.currentModel, 0);
  floats.set(input.previousModel, 16);
  floats.set(input.currentViewProjection, 32);
  floats.set(input.previousViewProjection, 48);
  const view = new DataView(buffer);
  view.setUint32(256, input.width, true);
  view.setUint32(260, input.height, true);
  view.setUint32(264, input.positions.length / 4, true);
  view.setUint32(268, 0, true);
  return new Uint8Array(buffer);
}

export function validateTerraTaaMotionGpuConfig(
  config: TerraTaaMotionGpuConfig,
  limits: TerraTaaMotionLimits,
): TerraTaaMotionValidated {
  if (config === null || typeof config !== 'object' || config.buffers === null || typeof config.buffers !== 'object') {
    throw new TerraTaaResolveError('motion GPU config and buffers are required');
  }
  const { width, height, sampleCount } = config;
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1 ||
      !Number.isSafeInteger(width * height) || width * height > TERRA_TAA_MAX_PIXELS) {
    throw new TerraTaaResolveError('motion viewport must be positive and within the TAA pixel bound');
  }
  if (!Number.isSafeInteger(sampleCount) || sampleCount < 1 || sampleCount > TERRA_TAA_MOTION_MAX_SAMPLES) {
    throw new TerraTaaResolveError('motion sampleCount is outside the supported bound');
  }
  const requirements: readonly [keyof TerraTaaMotionBufferSet, number][] = [
    ['positions', sampleCount * 16],
    ['output', sampleCount * 16],
  ];
  const positiveLimits: readonly (keyof TerraTaaMotionLimits)[] = [
    'maxBufferSize', 'maxStorageBufferBindingSize', 'maxUniformBufferBindingSize',
    'maxComputeWorkgroupsPerDimension', 'maxStorageBuffersPerShaderStage',
  ];
  for (const name of positiveLimits) {
    const value = limits[name];
    if (!Number.isSafeInteger(value) || value < 1) throw new TerraTaaResolveError(name + ' must be a positive safe integer');
  }
  if (limits.maxStorageBuffersPerShaderStage < 2) throw new TerraTaaResolveError('motion pass requires two storage buffers');
  if (limits.maxUniformBufferBindingSize < TERRA_TAA_MOTION_PARAMS_BYTES) {
    throw new TerraTaaResolveError('motion parameters exceed maxUniformBufferBindingSize');
  }
  const workgroups = Math.ceil(sampleCount / TERRA_TAA_MOTION_WORKGROUP_SIZE);
  if (workgroups > limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraTaaResolveError('motion dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  for (const [name, bytes] of requirements) {
    const buffer = config.buffers[name];
    if (!buffer || !Number.isSafeInteger(buffer.size) || buffer.size < bytes) {
      throw new TerraTaaResolveError(name + ' buffer is too small');
    }
    if ((buffer.usage & STORAGE) === 0) throw new TerraTaaResolveError(name + ' buffer requires STORAGE usage');
    if (bytes > limits.maxBufferSize || bytes > limits.maxStorageBufferBindingSize) {
      throw new TerraTaaResolveError(name + ' exceeds buffer/storage binding limits');
    }
  }
  if (config.buffers.positions === config.buffers.output) {
    throw new TerraTaaResolveError('positions and motion output buffers must be distinct');
  }
  return Object.freeze({
    sampleCount,
    inputBytes: sampleCount * 16,
    outputBytes: sampleCount * 16,
    workgroups,
  });
}

/** Compute helper. Bind 0 local vec4 positions, 1 output vec4 (motion.xy, valid, 0), 2 params uniform. */
export const TERRA_TAA_MOTION_WGSL = String.raw`
struct Params {
  currentModel: mat4x4<f32>,
  previousModel: mat4x4<f32>,
  currentViewProjection: mat4x4<f32>,
  previousViewProjection: mat4x4<f32>,
  viewport: vec2<u32>,
  sampleCount: u32,
  _padding: u32,
};
@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> motionOutput: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;

fn finite1(v: f32) -> bool { return v == v && abs(v) <= 3.402823e38; }
fn validClip(v: vec4<f32>) -> bool {
  return all(v == v) && all(abs(v) <= vec4<f32>(3.402823e38)) &&
    v.w > 1.0e-7 && v.z >= 0.0 && v.z <= v.w;
}
fn invalidResult() -> vec4<f32> {
  return vec4<f32>(1048577.0, 1048577.0, 0.0, 0.0);
}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.sampleCount) { return; }
  let localPosition = positions[index];
  if (!all(localPosition == localPosition) || any(abs(localPosition) > vec4<f32>(3.402823e38))) {
    motionOutput[index] = invalidResult();
    return;
  }
  let currentClip = params.currentViewProjection * (params.currentModel * localPosition);
  let previousClip = params.previousViewProjection * (params.previousModel * localPosition);
  if (!validClip(currentClip) || !validClip(previousClip)) {
    motionOutput[index] = invalidResult();
    return;
  }
  let currentNdc = currentClip.xy / currentClip.w;
  let previousNdc = previousClip.xy / previousClip.w;
  let viewport = vec2<f32>(params.viewport);
  let currentPixel = vec2<f32>(
    (currentNdc.x * 0.5 + 0.5) * viewport.x,
    (0.5 - currentNdc.y * 0.5) * viewport.y
  );
  let previousPixel = vec2<f32>(
    (previousNdc.x * 0.5 + 0.5) * viewport.x,
    (0.5 - previousNdc.y * 0.5) * viewport.y
  );
  let delta = previousPixel - currentPixel;
  if (!all(delta == delta) || any(abs(delta) > vec2<f32>(1048576.0))) {
    motionOutput[index] = invalidResult();
    return;
  }
  motionOutput[index] = vec4<f32>(delta, 1.0, 0.0);
}
`;
