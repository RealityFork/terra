/**
 * Standalone bounded temporal resolve reference and WGSL compute shader.
 *
 * This is a small TAA-like experiment: it reprojects one prior HDR/LDR color
 * using backward pixel motion, rejects out-of-frame/depth-disoccluded history,
 * clamps history to the current 3x3 RGB neighborhood, then blends. It does not
 * estimate motion, use normals/material IDs, solve transparency, or provide a
 * production TAA pipeline. It makes no quality or performance claim.
 *
 * Inputs are linear Float32 RGBA and positive view-depth (zero means background).
 * Motion is in previous-frame pixel units, from current pixel center to the
 * previous sample center. History is valid only when the caller has not reset
 * it and dimensions match. On resize, allocate matching images and pass
 * historyValid=false for the first frame.
 */
export const TERRA_TAA_MAX_PIXELS = 1_048_576;
export const TERRA_TAA_MAX_COLOR = 65_504;
export const TERRA_TAA_PARAMS_BYTES = 32;
const STORAGE = 0x80;
const WORKGROUP = 8;

export class TerraTaaResolveError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraTaaResolveError';
  }
}

export interface TerraTaaResolveOptions {
  readonly width: number;
  readonly height: number;
  readonly historyWidth: number;
  readonly historyHeight: number;
  readonly historyValid: boolean;
  readonly historyWeight?: number;
  readonly relativeDepthThreshold?: number;
  readonly neighborhoodExpansion?: number;
}

export interface TerraTaaResolveInput extends TerraTaaResolveOptions {
  /** Linear float32 RGBA, 4 values per current pixel. */
  readonly currentColor: Float32Array;
  /** Positive view depth, 1 value per current pixel; zero denotes background. */
  readonly currentDepth: Float32Array;
  /** Backward motion in previous-frame pixel units, 2 values per current pixel. */
  readonly motion: Float32Array;
  /** Linear float32 RGBA, 4 values per history pixel. Optional when historyValid=false. */
  readonly historyColor?: Float32Array;
  /** Positive view depth or zero background, 1 per history pixel. Optional when invalid. */
  readonly historyDepth?: Float32Array;
}

export interface TerraTaaValidatedOptions {
  readonly pixelCount: number;
  readonly historyPixelCount: number;
  readonly historyWeight: number;
  readonly relativeDepthThreshold: number;
  readonly neighborhoodExpansion: number;
  readonly workgroupsX: number;
  readonly workgroupsY: number;
}

export function validateTerraTaaResolveOptions(options: TerraTaaResolveOptions): TerraTaaValidatedOptions {
  if (options === null || typeof options !== 'object') throw new TerraTaaResolveError('options must be an object');
  const dimensions = [options.width, options.height, options.historyWidth, options.historyHeight];
  if (!dimensions.every(value => Number.isSafeInteger(value) && value > 0)) {
    throw new TerraTaaResolveError('current/history dimensions must be positive safe integers');
  }
  const pixelCount = options.width * options.height;
  const historyPixelCount = options.historyWidth * options.historyHeight;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_TAA_MAX_PIXELS ||
      !Number.isSafeInteger(historyPixelCount) || historyPixelCount > TERRA_TAA_MAX_PIXELS) {
    throw new TerraTaaResolveError('current/history pixels must not exceed ' + TERRA_TAA_MAX_PIXELS);
  }
  if (typeof options.historyValid !== 'boolean') {
    throw new TerraTaaResolveError('historyValid must be boolean; set false after reset or resize');
  }
  if (options.historyValid && (options.width !== options.historyWidth || options.height !== options.historyHeight)) {
    throw new TerraTaaResolveError('valid history must match current dimensions; reset history after resize');
  }
  const historyWeight = options.historyWeight ?? 0.9;
  const relativeDepthThreshold = options.relativeDepthThreshold ?? 0.01;
  const neighborhoodExpansion = options.neighborhoodExpansion ?? 0.1;
  if (!Number.isFinite(historyWeight) || historyWeight < 0 || historyWeight > 0.95) {
    throw new TerraTaaResolveError('historyWeight must be finite and in [0, 0.95]');
  }
  if (!Number.isFinite(relativeDepthThreshold) || relativeDepthThreshold < 0 || relativeDepthThreshold > 1) {
    throw new TerraTaaResolveError('relativeDepthThreshold must be finite and in [0, 1]');
  }
  if (!Number.isFinite(neighborhoodExpansion) || neighborhoodExpansion < 0 || neighborhoodExpansion > 1) {
    throw new TerraTaaResolveError('neighborhoodExpansion must be finite and in [0, 1]');
  }
  return Object.freeze({
    pixelCount,
    historyPixelCount,
    historyWeight: Math.fround(historyWeight),
    relativeDepthThreshold: Math.fround(relativeDepthThreshold),
    neighborhoodExpansion: Math.fround(neighborhoodExpansion),
    workgroupsX: Math.ceil(options.width / WORKGROUP),
    workgroupsY: Math.ceil(options.height / WORKGROUP),
  });
}

function finiteColor(color: Float32Array, index: number): boolean {
  const offset = index * 4;
  for (let c = 0; c < 3; c += 1) {
    const value = color[offset + c]!;
    if (!Number.isFinite(value) || value < 0 || value > TERRA_TAA_MAX_COLOR) return false;
  }
  const alpha = color[offset + 3]!;
  return Number.isFinite(alpha) && alpha >= 0 && alpha <= 1;
}

function copyCurrent(current: Float32Array, index: number, output: Float32Array, outIndex: number): void {
  const src = index * 4;
  const dst = outIndex * 4;
  if (!finiteColor(current, index)) {
    output[dst] = 0; output[dst + 1] = 0; output[dst + 2] = 0; output[dst + 3] = 0;
    return;
  }
  output[dst] = current[src]!;
  output[dst + 1] = current[src + 1]!;
  output[dst + 2] = current[src + 2]!;
  output[dst + 3] = current[src + 3]!;
}

function validDepth(depth: Float32Array, index: number): boolean {
  const value = depth[index]!;
  return Number.isFinite(value) && value >= 0 && value <= TERRA_TAA_MAX_COLOR;
}

/** Resolve a full frame. Invalid samples fail closed to the current pixel or transparent black. */
export function resolveTerraTaaImage(input: TerraTaaResolveInput): Float32Array {
  const validated = validateTerraTaaResolveOptions(input);
  const { width, height, historyWidth, historyHeight } = input;
  const currentColor = input.currentColor;
  const currentDepth = input.currentDepth;
  const motion = input.motion;
  if (!(currentColor instanceof Float32Array) || currentColor.length !== validated.pixelCount * 4) {
    throw new TerraTaaResolveError('currentColor must be Float32 RGBA for every current pixel');
  }
  if (!(currentDepth instanceof Float32Array) || currentDepth.length !== validated.pixelCount) {
    throw new TerraTaaResolveError('currentDepth must have one Float32 value per current pixel');
  }
  if (!(motion instanceof Float32Array) || motion.length !== validated.pixelCount * 2) {
    throw new TerraTaaResolveError('motion must have two Float32 values per current pixel');
  }
  const historyColor = input.historyColor;
  const historyDepth = input.historyDepth;
  if (input.historyValid) {
    if (!(historyColor instanceof Float32Array) || historyColor.length !== validated.historyPixelCount * 4) {
      throw new TerraTaaResolveError('valid historyColor must be Float32 RGBA for every history pixel');
    }
    if (!(historyDepth instanceof Float32Array) || historyDepth.length !== validated.historyPixelCount) {
      throw new TerraTaaResolveError('valid historyDepth must have one Float32 value per history pixel');
    }
  }
  const output = new Float32Array(validated.pixelCount * 4);

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = y * width + x;
      copyCurrent(currentColor, index, output, index);
      if (!input.historyValid || !finiteColor(currentColor, index)) continue;
      const currentZ = currentDepth[index]!;
      if (!validDepth(currentDepth, index) || currentZ <= 0) continue;
      const motionOffset = index * 2;
      const mx = motion[motionOffset]!;
      const my = motion[motionOffset + 1]!;
      if (!Number.isFinite(mx) || !Number.isFinite(my) ||
          Math.abs(mx) > TERRA_TAA_MAX_PIXELS || Math.abs(my) > TERRA_TAA_MAX_PIXELS) continue;
      const previousCenterX = x + 0.5 + mx;
      const previousCenterY = y + 0.5 + my;
      if (previousCenterX < 0.5 || previousCenterY < 0.5 ||
          previousCenterX > historyWidth - 0.5 || previousCenterY > historyHeight - 0.5) continue;
      const oldX = Math.floor(previousCenterX);
      const oldY = Math.floor(previousCenterY);
      const historyIndex = oldY * historyWidth + oldX;
      const oldZ = historyDepth![historyIndex]!;
      if (!validDepth(historyDepth!, historyIndex) || oldZ <= 0) continue;
      const depthLimit = validated.relativeDepthThreshold * Math.max(1, currentZ);
      if (Math.abs(currentZ - oldZ) > depthLimit || !finiteColor(historyColor!, historyIndex)) continue;

      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (let oy = -1; oy <= 1; oy += 1) {
        const sy = Math.max(0, Math.min(height - 1, y + oy));
        for (let ox = -1; ox <= 1; ox += 1) {
          const sx = Math.max(0, Math.min(width - 1, x + ox));
          const neighbor = sy * width + sx;
          if (!finiteColor(currentColor, neighbor)) continue;
          const offset = neighbor * 4;
          for (let c = 0; c < 3; c += 1) {
            const v = currentColor[offset + c]!;
            lo[c] = Math.min(lo[c]!, v);
            hi[c] = Math.max(hi[c]!, v);
          }
        }
      }
      const out = index * 4;
      const old = historyIndex * 4;
      const weight = validated.historyWeight;
      for (let c = 0; c < 3; c += 1) {
        const range = hi[c]! - lo[c]!;
        const pad = Math.max(range, 1e-4) * validated.neighborhoodExpansion;
        const clampedHistory = Math.max(lo[c]! - pad, Math.min(hi[c]! + pad, historyColor![old + c]!));
        output[out + c] = currentColor[index * 4 + c]! * (1 - weight) + clampedHistory * weight;
      }
    }
  }
  return output;
}

/**
 * Standalone WGSL compute path. Bind storage arrays in the order documented
 * below; the caller owns buffers, pipeline setup, dispatch, history ping-pong,
 * and readback. All inputs are linear float32 data.
 *
 * Bindings: current rgba, current depth, motion vec2, history rgba,
 * history depth, output rgba, then Params uniform (32 bytes).
 */
export const TERRA_TAA_RESOLVE_WGSL = String.raw`
struct Params {
  width: u32,
  height: u32,
  historyWidth: u32,
  historyHeight: u32,
  historyValid: u32,
  historyWeight: f32,
  relativeDepthThreshold: f32,
  neighborhoodExpansion: f32,
};
@group(0) @binding(0) var<storage, read> currentColor: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> currentDepth: array<f32>;
@group(0) @binding(2) var<storage, read> motion: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> historyColor: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> historyDepth: array<f32>;
@group(0) @binding(5) var<storage, read_write> outputColor: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> params: Params;

fn finite1(x: f32) -> bool { return x == x && abs(x) <= 3.0e38; }
fn validColor(c: vec4<f32>) -> bool {
  return all(c.rgb == c.rgb) && all(abs(c.rgb) <= vec3<f32>(65504.0)) &&
    all(c.rgb >= vec3<f32>(0.0)) && finite1(c.a) && c.a >= 0.0 && c.a <= 1.0;
}
fn validDepth(z: f32) -> bool { return finite1(z) && z >= 0.0 && z <= 65504.0; }

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let x = gid.x;
  let y = gid.y;
  let index = y * params.width + x;
  let current = currentColor[index];
  if (!validColor(current)) {
    outputColor[index] = vec4<f32>(0.0);
    return;
  }
  var result = current;
  if (params.historyValid == 0u || params.historyWidth != params.width ||
      params.historyHeight != params.height) {
    outputColor[index] = result;
    return;
  }
  let z = currentDepth[index];
  if (!validDepth(z) || z <= 0.0) { outputColor[index] = result; return; }
  let mv = motion[index];
  if (!all(mv == mv) || any(abs(mv) > vec2<f32>(1048576.0))) {
    outputColor[index] = result;
    return;
  }
  let previousCenter = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5) + mv;
  if (any(previousCenter < vec2<f32>(0.5)) ||
      previousCenter.x > f32(params.historyWidth) - 0.5 ||
      previousCenter.y > f32(params.historyHeight) - 0.5) {
    outputColor[index] = result;
    return;
  }
  let oldCoord = vec2<u32>(floor(previousCenter));
  let oldIndex = oldCoord.y * params.historyWidth + oldCoord.x;
  let oldZ = historyDepth[oldIndex];
  let oldColor = historyColor[oldIndex];
  if (!validDepth(oldZ) || oldZ <= 0.0 || !validColor(oldColor) ||
      abs(z - oldZ) > params.relativeDepthThreshold * max(1.0, z)) {
    outputColor[index] = result;
    return;
  }

  var lo = vec3<f32>(3.402823e38);
  var hi = vec3<f32>(0.0);
  for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
      let sx = u32(clamp(i32(x) + ox, 0, i32(params.width) - 1));
      let sy = u32(clamp(i32(y) + oy, 0, i32(params.height) - 1));
      let neighbor = currentColor[sy * params.width + sx];
      if (validColor(neighbor)) {
        lo = min(lo, neighbor.rgb);
        hi = max(hi, neighbor.rgb);
      }
    }
  }
  let span = hi - lo;
  let padding = max(span, vec3<f32>(1.0e-4)) * params.neighborhoodExpansion;
  let clampedHistory = clamp(oldColor.rgb, lo - padding, hi + padding);
  result = vec4<f32>(mix(current.rgb, clampedHistory, params.historyWeight), current.a);
  outputColor[index] = result;
}
`;

export interface TerraTaaGpuLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
}

export interface TerraTaaGpuBufferSet {
  readonly currentColor: GPUBuffer;
  readonly currentDepth: GPUBuffer;
  readonly motion: GPUBuffer;
  readonly historyColor: GPUBuffer;
  readonly historyDepth: GPUBuffer;
  readonly outputColor: GPUBuffer;
}

export interface TerraTaaGpuConfig extends TerraTaaResolveOptions {
  readonly buffers: TerraTaaGpuBufferSet;
}

/** Validate borrowed buffers before building a bind group/dispatch. No GPU resource ownership is transferred. */
export function validateTerraTaaGpuConfig(
  config: TerraTaaGpuConfig,
  limits: TerraTaaGpuLimits,
): TerraTaaValidatedOptions {
  const validated = validateTerraTaaResolveOptions(config);
  if (limits.maxStorageBuffersPerShaderStage < 6) {
    throw new TerraTaaResolveError('device maxStorageBuffersPerShaderStage must allow six storage buffers');
  }
  if (limits.maxUniformBufferBindingSize < TERRA_TAA_PARAMS_BYTES) {
    throw new TerraTaaResolveError('TAA params exceed maxUniformBufferBindingSize');
  }
  if (Math.max(validated.workgroupsX, validated.workgroupsY) > limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraTaaResolveError('dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  const requirements: readonly [keyof TerraTaaGpuBufferSet, number][] = [
    ['currentColor', validated.pixelCount * 16],
    ['currentDepth', validated.pixelCount * 4],
    ['motion', validated.pixelCount * 8],
    ['historyColor', validated.historyPixelCount * 16],
    ['historyDepth', validated.historyPixelCount * 4],
    ['outputColor', validated.pixelCount * 16],
  ];
  const output = config.buffers?.outputColor;
  for (const [name, bytes] of requirements) {
    const buffer = config.buffers?.[name];
    if (!buffer || !Number.isSafeInteger(buffer.size) || buffer.size < bytes) {
      throw new TerraTaaResolveError(name + ' buffer must contain at least ' + bytes + ' bytes');
    }
    if ((buffer.usage & STORAGE) === 0) throw new TerraTaaResolveError(name + ' buffer must have STORAGE usage');
    if (name !== 'outputColor' && buffer === output) {
      throw new TerraTaaResolveError('outputColor must not alias a temporal input buffer');
    }
    if (bytes > limits.maxBufferSize || bytes > limits.maxStorageBufferBindingSize) {
      throw new TerraTaaResolveError(name + ' requirement exceeds GPU buffer/storage binding limits');
    }
  }
  return validated;
}
