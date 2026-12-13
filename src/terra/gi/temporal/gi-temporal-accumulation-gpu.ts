import type { TerraTemporalAccumulationOptions } from './gi-temporal-accumulation.ts';

export const TERRA_TEMPORAL_GPU_MAX_PIXELS = 4_194_304;
export const TERRA_TEMPORAL_GPU_PARAMS_BYTES = 48;
const STORAGE = 0x80;
const COPY_SRC = 0x04;
const UNIFORM = 0x40;
const COPY_DST = 0x08;
const WORKGROUP_SIZE = 8;

export interface TerraTemporalGpuBuffers {
  readonly currentRadiance: GPUBuffer;
  readonly currentDepth: GPUBuffer;
  /** Padded vec4<f32> per pixel (16-byte stride); xyz are the normal. */
  readonly currentNormals: GPUBuffer;
  readonly historyRadiance: GPUBuffer;
  readonly historyDepth: GPUBuffer;
  /** Padded vec4<f32> per history pixel (16-byte stride); xyz are the normal. */
  readonly historyNormals: GPUBuffer;
  /** Normalized history UV vec2<f32> for each current pixel. */
  readonly historyUv: GPUBuffer;
}
export interface TerraTemporalGpuConfig {
  readonly width: number;
  readonly height: number;
  readonly historyWidth: number;
  readonly historyHeight: number;
  readonly buffers: TerraTemporalGpuBuffers;
  readonly options?: TerraTemporalAccumulationOptions;
  readonly historyValid?: boolean;
}
export interface TerraTemporalGpuLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
}
export interface TerraTemporalGpuValidatedConfig {
  readonly pixelCount: number;
  readonly historyPixelCount: number;
  readonly currentRadianceBytes: number;
  readonly historyRadianceBytes: number;
  readonly workgroupsX: number;
  readonly workgroupsY: number;
}
export class TerraTemporalGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) { super(message, options); this.name = 'TerraTemporalGpuError'; }
}

export function validateTerraTemporalGpuConfig(
  config: TerraTemporalGpuConfig,
  limits: TerraTemporalGpuLimits,
): TerraTemporalGpuValidatedConfig {
  if (!config || typeof config !== 'object') throw new TerraTemporalGpuError('config must be an object');
  const dimensions = [config.width, config.height, config.historyWidth, config.historyHeight];
  if (!dimensions.every((value) => Number.isSafeInteger(value) && value > 0)) {
    throw new TerraTemporalGpuError('current and history dimensions must be positive safe integers');
  }
  const pixelCount = config.width * config.height;
  const historyPixelCount = config.historyWidth * config.historyHeight;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_TEMPORAL_GPU_MAX_PIXELS ||
      !Number.isSafeInteger(historyPixelCount) || historyPixelCount > TERRA_TEMPORAL_GPU_MAX_PIXELS) {
    throw new TerraTemporalGpuError('current and history pixel counts must not exceed ' + TERRA_TEMPORAL_GPU_MAX_PIXELS);
  }
  for (const [name, value] of Object.entries(limits)) {
    if (!Number.isSafeInteger(value) || value < 1) throw new TerraTemporalGpuError(name + ' must be a positive safe integer');
  }
  const workgroupsX = Math.ceil(config.width / WORKGROUP_SIZE);
  const workgroupsY = Math.ceil(config.height / WORKGROUP_SIZE);
  if (limits.maxUniformBufferBindingSize < TERRA_TEMPORAL_GPU_PARAMS_BYTES) throw new TerraTemporalGpuError('temporal parameters exceed maxUniformBufferBindingSize');
  if (Math.max(workgroupsX, workgroupsY) > limits.maxComputeWorkgroupsPerDimension) throw new TerraTemporalGpuError('dispatch exceeds maxComputeWorkgroupsPerDimension');
  if (limits.maxStorageBuffersPerShaderStage < 8) throw new TerraTemporalGpuError('temporal accumulation requires eight storage buffers per compute stage');
  const requirements: readonly [keyof TerraTemporalGpuBuffers, number][] = [
    ['currentRadiance', pixelCount * 16],
    ['currentDepth', pixelCount * 4],
    ['currentNormals', pixelCount * 16],
    ['historyRadiance', historyPixelCount * 16],
    ['historyDepth', historyPixelCount * 4],
    ['historyNormals', historyPixelCount * 16],
    ['historyUv', pixelCount * 8],
  ];
  for (const [name, requiredBytes] of requirements) {
    const buffer = config.buffers?.[name];
    if (!buffer || !Number.isSafeInteger(buffer.size) || buffer.size < requiredBytes) {
      throw new TerraTemporalGpuError(name + ' buffer must contain at least ' + requiredBytes + ' bytes');
    }
    if ((buffer.usage & STORAGE) === 0) throw new TerraTemporalGpuError(name + ' buffer must have STORAGE usage');
    if (requiredBytes > limits.maxBufferSize || requiredBytes > limits.maxStorageBufferBindingSize) {
      throw new TerraTemporalGpuError(name + ' buffer requirement exceeds device buffer/storage binding limits');
    }
  }
  const options = config.options ?? {};
  const historyWeight = options.historyWeight ?? 0.9;
  const depthThreshold = options.depthThreshold ?? 0.02;
  const normalDotThreshold = options.normalDotThreshold ?? 0.8;
  const neighborhoodClampExpansion = options.neighborhoodClampExpansion ?? 0.1;
  if (!Number.isFinite(historyWeight) || historyWeight < 0 || historyWeight > 0.98) throw new TerraTemporalGpuError('historyWeight must be finite and in [0, 0.98]');
  if (!Number.isFinite(depthThreshold) || depthThreshold < 0 || depthThreshold > 1) throw new TerraTemporalGpuError('depthThreshold must be finite and in [0, 1]');
  if (!Number.isFinite(normalDotThreshold) || normalDotThreshold < -1 || normalDotThreshold > 1) throw new TerraTemporalGpuError('normalDotThreshold must be finite and in [-1, 1]');
  if (!Number.isFinite(neighborhoodClampExpansion) || neighborhoodClampExpansion < 0 ||
      !Number.isFinite(Math.fround(historyWeight)) || !Number.isFinite(Math.fround(depthThreshold)) ||
      !Number.isFinite(Math.fround(normalDotThreshold)) || !Number.isFinite(Math.fround(neighborhoodClampExpansion))) {
    throw new TerraTemporalGpuError('temporal options must be finite Float32 values; neighborhoodClampExpansion must be non-negative');
  }
  if (config.historyValid !== undefined && typeof config.historyValid !== 'boolean') throw new TerraTemporalGpuError('historyValid must be boolean');
  return {
    pixelCount,
    historyPixelCount,
    currentRadianceBytes: pixelCount * 16,
    historyRadianceBytes: historyPixelCount * 16,
    workgroupsX,
    workgroupsY,
  };
}

const WGSL = /* wgsl */ `
struct Params {
  width: u32, height: u32, historyWidth: u32, historyHeight: u32,
  options: vec4<f32>,
  flags: vec4<u32>,
}
@group(0) @binding(0) var<storage, read> currentRadiance: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> currentDepth: array<f32>;
@group(0) @binding(2) var<storage, read> currentNormals: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> historyRadiance: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> historyDepth: array<f32>;
@group(0) @binding(5) var<storage, read> historyNormals: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> historyUv: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> outputRadiance: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> params: Params;

fn finiteNormal(n: vec3<f32>) -> bool {
  // Inspect exponent bits directly; float arithmetic is not a reliable NaN/Inf test.
  let exponent = bitcast<vec3<u32>>(n) & vec3<u32>(0x7f800000u);
  return all(exponent != vec3<u32>(0x7f800000u));
}
fn normalizedNormal(n: vec3<f32>) -> vec4<f32> {
  if (!finiteNormal(n)) { return vec4<f32>(0.0); }
  let scale = max(max(abs(n.x), abs(n.y)), abs(n.z));
  if (scale <= 0.0) { return vec4<f32>(0.0); }
  if (scale > 1e19) {
    // Avoid a subnormal reciprocal for very large finite normals.
    let scaled = n * 1e-20;
    let magnitude = length(scaled);
    return vec4<f32>(scaled / magnitude, 1.0);
  }
  if (scale < 1e-12) {
    // Scale tiny inputs up before measuring length; preserve CPU's 1e-12 cutoff.
    let scaled = n * 1e12;
    let magnitude = length(scaled);
    if (magnitude <= 1.0) { return vec4<f32>(0.0); }
    return vec4<f32>(scaled / magnitude, 1.0);
  }
  let scaled = n / scale;
  let magnitude = length(scaled);
  if (scale <= 1e-12 / magnitude) { return vec4<f32>(0.0); }
  return vec4<f32>(scaled / magnitude, 1.0);
}
fn neighborhoodBounds(x: i32, y: i32, channel: u32) -> vec2<f32> {
  let centerValue = currentRadiance[u32(y) * params.width + u32(x)][channel];
  var minimum = centerValue;
  var maximum = centerValue;
  for (var oy = -1; oy <= 1; oy += 1) {
    let py = y + oy;
    if (py < 0 || py >= i32(params.height)) { continue; }
    for (var ox = -1; ox <= 1; ox += 1) {
      let px = x + ox;
      if (px < 0 || px >= i32(params.width)) { continue; }
      let index = u32(py) * params.width + u32(px);
      let value = currentRadiance[index][channel];
      minimum = min(minimum, value);
      maximum = max(maximum, value);
    }
  }
  return vec2<f32>(max(0.0, minimum - params.options.w), maximum + params.options.w);
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let pixel = gid.y * params.width + gid.x;
  let current = currentRadiance[pixel];
  if (params.flags.x == 0u) {
    outputRadiance[pixel] = current;
    return;
  }
  let uv = historyUv[pixel];
  if (!all(uv == uv) || any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
    outputRadiance[pixel] = current;
    return;
  }
  let hx = u32(floor(uv.x * f32(params.historyWidth)));
  let hy = u32(floor(uv.y * f32(params.historyHeight)));
  if (hx >= params.historyWidth || hy >= params.historyHeight) {
    outputRadiance[pixel] = current;
    return;
  }
  let historyPixel = hy * params.historyWidth + hx;
  if (abs(currentDepth[pixel] - historyDepth[historyPixel]) > params.options.y) {
    outputRadiance[pixel] = current;
    return;
  }
  let currentUnit4 = normalizedNormal(currentNormals[pixel].xyz);
  let historyUnit4 = normalizedNormal(historyNormals[historyPixel].xyz);
  if (currentUnit4.w == 0.0 || historyUnit4.w == 0.0) {
    outputRadiance[pixel] = current;
    return;
  }
  let currentUnit = currentUnit4.xyz;
  let historyUnit = historyUnit4.xyz;
  let normalXY = currentUnit.x * historyUnit.x + currentUnit.y * historyUnit.y;
  let normalDot = normalXY + currentUnit.z * historyUnit.z;
  if (normalDot < params.options.z) {
    outputRadiance[pixel] = current;
    return;
  }
  let previous = historyRadiance[historyPixel];
  var accumulated = current;
  for (var channel = 0u; channel < 3u; channel += 1u) {
    let bounds = neighborhoodBounds(i32(gid.x), i32(gid.y), channel);
    let clampedHistory = clamp(previous[channel], bounds.x, bounds.y);
    accumulated[channel] = current[channel] * (1.0 - params.options.x) + clampedHistory * params.options.x;
  }
  accumulated.a = current.a;
  outputRadiance[pixel] = accumulated;
}
`;

/**
 * GPU temporal filtering pass. All buffers in config.buffers are caller-owned
 * STORAGE inputs that must remain alive through every encoded submission;
 * outputBuffer is helper-owned. Caller validates radiance, depth, and finite
 * normals against the CPU frame contract. Depth values are compared directly, so callers must
 * provide comparable depth values across frames. Current/history normals must
 * use the same coordinate space (world space is suitable across camera motion).
 * Submit encoded work before changing/reusing inputs, updating options, or disposal.
 * The helper never submits commands or maps output.
 */
export interface TerraTemporalGpuPass {
  readonly width: number;
  readonly height: number;
  readonly outputBuffer: GPUBuffer;
  readonly disposed: boolean;
  /** Records one compute pass only; caller submits it with other frame work. No readback. */
  encode(encoder: GPUCommandEncoder): void;
  /** Queue-writes settings. Submit earlier commands using this pass before changing them. */
  update(options: TerraTemporalAccumulationOptions, historyValid: boolean): void;
  /** Call after submitting the last command buffer that references outputBuffer. */
  dispose(): void;
}

async function withScopes<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
  let validation = false, memory = false, value!: T;
  let operationFailed = false;
  let operationError: unknown;
  const failures: unknown[] = [];
  try {
    device.pushErrorScope('out-of-memory'); memory = true;
    device.pushErrorScope('validation'); validation = true;
    value = operation();
  } catch (error) { operationFailed = true; operationError = error; }
  const pending: Promise<GPUError | null>[] = [];
  if (validation) { try { pending.push(device.popErrorScope()); } catch (error) { failures.push(error); } }
  if (memory) { try { pending.push(device.popErrorScope()); } catch (error) { failures.push(error); } }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') failures.push(result.reason);
    else if (result.value) failures.push(result.value);
  }
  if (operationFailed || failures.length) {
    const cause = operationFailed ? operationError : failures[0];
    const detail = failures.map((error) => error instanceof Error ? error.message : String(error)).join('; ');
    throw new TerraTemporalGpuError(label + ' failed' + (detail ? ': ' + detail : ''), { cause });
  }
  return value;
}

function makeParams(config: TerraTemporalGpuConfig, options: TerraTemporalAccumulationOptions, historyValid: boolean): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(TERRA_TEMPORAL_GPU_PARAMS_BYTES));
  const view = new DataView(bytes.buffer);
  view.setUint32(0, config.width, true);
  view.setUint32(4, config.height, true);
  view.setUint32(8, config.historyWidth, true);
  view.setUint32(12, config.historyHeight, true);
  view.setFloat32(16, options.historyWeight ?? 0.9, true);
  view.setFloat32(20, options.depthThreshold ?? 0.02, true);
  view.setFloat32(24, options.normalDotThreshold ?? 0.8, true);
  view.setFloat32(28, options.neighborhoodClampExpansion ?? 0.1, true);
  view.setUint32(32, historyValid ? 1 : 0, true);
  return bytes;
}

export async function createTerraTemporalGpuPass(
  device: GPUDevice,
  config: TerraTemporalGpuConfig,
): Promise<TerraTemporalGpuPass> {
  const limits: TerraTemporalGpuLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  };
  const validated = validateTerraTemporalGpuConfig(config, limits);
  const inputBindingSizes = {
    currentRadiance: validated.pixelCount * 16,
    currentDepth: validated.pixelCount * 4,
    currentNormals: validated.pixelCount * 16,
    historyRadiance: validated.historyPixelCount * 16,
    historyDepth: validated.historyPixelCount * 4,
    historyNormals: validated.historyPixelCount * 16,
    historyUv: validated.pixelCount * 8,
  } as const;
  const owned: GPUBuffer[] = [];
  let disposed = false;
  let outputBuffer: GPUBuffer | undefined;
  let paramsBuffer: GPUBuffer | undefined;
  try {
    const module = device.createShaderModule({ label: 'Terra temporal radiance accumulation WGSL', code: WGSL });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) throw new TerraTemporalGpuError('temporal WGSL compilation failed: ' + shaderErrors.map((item) => item.message).join('\n'));
    const setup = await withScopes(device, 'temporal output, parameters, pipeline and bind group creation', () => {
      outputBuffer = device.createBuffer({
        label: 'Terra temporal accumulated RGBA32F output',
        size: validated.currentRadianceBytes,
        usage: STORAGE | COPY_SRC,
      });
      owned.push(outputBuffer);
      paramsBuffer = device.createBuffer({
        label: 'Terra temporal accumulation parameters',
        size: TERRA_TEMPORAL_GPU_PARAMS_BYTES,
        usage: UNIFORM | COPY_DST,
      });
      owned.push(paramsBuffer);
      device.queue.writeBuffer(paramsBuffer, 0, makeParams(config, config.options ?? {}, config.historyValid ?? true));
      const pipeline = device.createComputePipeline({
        label: 'Terra temporal radiance accumulation',
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'Terra temporal current/history input bindings',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: config.buffers.currentRadiance, size: inputBindingSizes.currentRadiance } },
          { binding: 1, resource: { buffer: config.buffers.currentDepth, size: inputBindingSizes.currentDepth } },
          { binding: 2, resource: { buffer: config.buffers.currentNormals, size: inputBindingSizes.currentNormals } },
          { binding: 3, resource: { buffer: config.buffers.historyRadiance, size: inputBindingSizes.historyRadiance } },
          { binding: 4, resource: { buffer: config.buffers.historyDepth, size: inputBindingSizes.historyDepth } },
          { binding: 5, resource: { buffer: config.buffers.historyNormals, size: inputBindingSizes.historyNormals } },
          { binding: 6, resource: { buffer: config.buffers.historyUv, size: inputBindingSizes.historyUv } },
          { binding: 7, resource: { buffer: outputBuffer! } },
          { binding: 8, resource: { buffer: paramsBuffer!, size: TERRA_TEMPORAL_GPU_PARAMS_BYTES } },
        ],
      });
      return { pipeline, bindGroup };
    });
    return {
      width: config.width,
      height: config.height,
      outputBuffer: outputBuffer!,
      get disposed() { return disposed; },
      encode(encoder): void {
        if (disposed) throw new TerraTemporalGpuError('temporal GPU pass is disposed');
        if (!encoder || typeof encoder.beginComputePass !== 'function') throw new TerraTemporalGpuError('encoder must be a GPUCommandEncoder');
        const pass = encoder.beginComputePass({ label: 'Terra temporal radiance accumulation' });
        pass.setPipeline(setup.pipeline);
        pass.setBindGroup(0, setup.bindGroup);
        pass.dispatchWorkgroups(validated.workgroupsX, validated.workgroupsY);
        pass.end();
      },
      update(options, historyValid): void {
        if (disposed) throw new TerraTemporalGpuError('temporal GPU pass is disposed');
        if (typeof historyValid !== 'boolean') throw new TerraTemporalGpuError('historyValid must be boolean');
        validateTerraTemporalGpuConfig({ ...config, options, historyValid }, limits);
        device.queue.writeBuffer(paramsBuffer!, 0, makeParams(config, options, historyValid));
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        const failures: string[] = [];
        for (const buffer of owned) {
          try { buffer.destroy(); } catch (error) { failures.push(error instanceof Error ? error.message : String(error)); }
        }
        if (failures.length) throw new TerraTemporalGpuError('temporal GPU cleanup failed: ' + failures.join('; '));
      },
    };
  } catch (error) {
    for (const buffer of owned) { try { buffer.destroy(); } catch { /* preserve setup failure */ } }
    if (error instanceof TerraTemporalGpuError) throw error;
    throw new TerraTemporalGpuError('could not create temporal GPU pass: ' + (error instanceof Error ? error.message : String(error)), { cause: error });
  }
}
