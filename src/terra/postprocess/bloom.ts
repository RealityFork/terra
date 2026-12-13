/**
 * Standalone linear-HDR bloom reference and WGSL implementation.
 * This is an experiment with even-sized RGBA32F inputs and bounded kernels.
 * RGB is treated as straight linear radiance and bloom is added independently
 * of alpha. The composite copies source alpha unchanged, so RGB may be nonzero
 * where alpha is zero; premultiplied-alpha inputs/outputs are not supported.
 */
export interface TerraBloomOptions {
  threshold: number;
  knee: number;
  radius: number;
  intensity: number;
}
export interface TerraBloomLimits {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxComputeWorkgroupsPerDimension: number;
}
export interface TerraBloomResult {
  readonly width: number;
  readonly height: number;
  readonly halfWidth: number;
  readonly halfHeight: number;
  readonly glow: Float32Array;
  readonly composite: Float32Array;
}
export class TerraBloomError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraBloomError'; }
}
const MAX_DIMENSION = 4096;
const MAX_RADIUS = 8;
const WORKGROUP_SIZE = 8;
const DEFAULT_LIMITS: TerraBloomLimits = {
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxComputeWorkgroupsPerDimension: 65535,
};

export function validateTerraBloom(
  rgba: ArrayLike<number>, width: number, height: number, options: TerraBloomOptions,
  limits: TerraBloomLimits = DEFAULT_LIMITS,
): void {
  if (rgba === null || typeof rgba !== 'object' ||
      !Number.isSafeInteger(rgba.length) || rgba.length < 0) {
    throw new TerraBloomError('rgba must be a non-null array-like object with a safe integer length');
  }
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new TerraBloomError('options must be a non-null object');
  }
  if (limits === null || typeof limits !== 'object' || Array.isArray(limits)) {
    throw new TerraBloomError('limits must be a non-null object');
  }
  const limitValues = [
    limits.maxBufferSize,
    limits.maxStorageBufferBindingSize,
    limits.maxComputeWorkgroupsPerDimension,
  ];
  if (!limitValues.every((value) => Number.isSafeInteger(value) && value > 0)) {
    throw new TerraBloomError('GPU limits must be positive safe integers');
  }
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 2 || height < 2 ||
      width > MAX_DIMENSION || height > MAX_DIMENSION || width % 2 !== 0 || height % 2 !== 0) {
    throw new TerraBloomError(`dimensions must be even integers in [2,${MAX_DIMENSION}]`);
  }
  if (rgba.length !== width * height * 4) throw new TerraBloomError('RGBA input length must equal width * height * 4');
  for (let i = 0; i < rgba.length; i++) {
    const v = rgba[i]!;
    if (!Number.isFinite(v) || Math.abs(v) > 3.4028234e38) throw new TerraBloomError(`input component ${i} must be finite Float32`);
  }
  const { threshold, knee, radius, intensity } = options;
  if (![threshold, knee, intensity].every(Number.isFinite) || threshold < 0 || knee < 0 || intensity < 0 ||
      !Number.isFinite(Math.fround(threshold)) || !Number.isFinite(Math.fround(knee)) ||
      !Number.isFinite(Math.fround(intensity))) throw new TerraBloomError('threshold, knee and intensity must be finite non-negative Float32 values');
  if (!Number.isInteger(radius) || radius < 0 || radius > MAX_RADIUS) throw new TerraBloomError(`radius must be an integer in [0,${MAX_RADIUS}]`);
  const bytes = width * height * 16;
  const halfBytes = (width / 2) * (height / 2) * 16;
  if (bytes > limits.maxBufferSize || bytes > limits.maxStorageBufferBindingSize ||
      halfBytes > limits.maxBufferSize || halfBytes > limits.maxStorageBufferBindingSize) {
    throw new TerraBloomError('RGBA32F storage allocation exceeds the supplied GPU buffer limits');
  }
  if (Math.ceil(width / 2 / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension ||
      Math.ceil(height / 2 / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension ||
      Math.ceil(width / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension ||
      Math.ceil(height / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraBloomError('dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
}

function extracted(r: number, g: number, b: number, threshold: number, knee: number): [number, number, number] {
  const brightness = Math.max(r, g, b);
  const soft = knee > 0 ? Math.max(0, Math.min(1, (brightness - threshold + knee) / (2 * knee))) : 0;
  const softContribution = knee * soft * soft;
  const contribution = Math.max(brightness - threshold, softContribution);
  const scale = brightness > 1e-8 ? contribution / brightness : 0;
  return [r * scale, g * scale, b * scale];
}
function kernel(radius: number): number[] {
  if (radius === 0) return [1];
  const sigma = Math.max(radius * 0.5, 0.5);
  const weights: number[] = [];
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-(i * i) / (2 * sigma * sigma));
    weights.push(w); sum += w;
  }
  return weights.map((w) => w / sum);
}

export function terraBloomCpu(rgba: ArrayLike<number>, width: number, height: number, options: TerraBloomOptions): TerraBloomResult {
  validateTerraBloom(rgba, width, height, options);
  const halfWidth = width / 2, halfHeight = height / 2;
  const low = new Float32Array(halfWidth * halfHeight * 4);
  for (let y = 0; y < halfHeight; y++) for (let x = 0; x < halfWidth; x++) {
    const out = (y * halfWidth + x) * 4;
    for (let oy = 0; oy < 2; oy++) for (let ox = 0; ox < 2; ox++) {
      const src = ((y * 2 + oy) * width + x * 2 + ox) * 4;
      const e = extracted(rgba[src]!, rgba[src + 1]!, rgba[src + 2]!, options.threshold, options.knee);
      low[out] += e[0] * 0.25; low[out + 1] += e[1] * 0.25; low[out + 2] += e[2] * 0.25;
    }
    low[out + 3] = 1;
  }
  const weights = kernel(options.radius);
  const horizontal = new Float32Array(low.length), blurred = new Float32Array(low.length);
  const blurAxis = (input: Float32Array, output: Float32Array, horizontalAxis: boolean) => {
    for (let y = 0; y < halfHeight; y++) for (let x = 0; x < halfWidth; x++) {
      const base = (y * halfWidth + x) * 4;
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = -options.radius; k <= options.radius; k++) {
          const sx = horizontalAxis ? Math.max(0, Math.min(halfWidth - 1, x + k)) : x;
          const sy = horizontalAxis ? y : Math.max(0, Math.min(halfHeight - 1, y + k));
          sum += input[(sy * halfWidth + sx) * 4 + c]! * weights[k + options.radius]!;
        }
        output[base + c] = sum;
      }
      output[base + 3] = 1;
    }
  };
  blurAxis(low, horizontal, true); blurAxis(horizontal, blurred, false);
  // Preserve alpha verbatim. Bloom RGB is independent of alpha, so this
  // straight-alpha contract intentionally permits nonzero RGB at alpha zero.
  const composite = new Float32Array(rgba.length);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4, glow = ((y >> 1) * halfWidth + (x >> 1)) * 4;
    composite[i] = rgba[i]! + options.intensity * blurred[glow]!;
    composite[i + 1] = rgba[i + 1]! + options.intensity * blurred[glow + 1]!;
    composite[i + 2] = rgba[i + 2]! + options.intensity * blurred[glow + 2]!;
    composite[i + 3] = rgba[i + 3]!;
  }
  return { width, height, halfWidth, halfHeight, glow: blurred, composite };
}

/** Three dispatches over half-resolution data: threshold+2x2 downsample, X blur, Y blur. */
export const TERRA_BLOOM_WGSL = `
struct Params { width: u32, height: u32, halfWidth: u32, halfHeight: u32, threshold: f32, knee: f32, radius: u32, intensity: f32 }
@group(0) @binding(0) var<storage, read> inputImage: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> outputImage: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> glowImage: array<vec4<f32>>;
fn extract(c: vec3<f32>) -> vec3<f32> {
  let brightness = max(c.r, max(c.g, c.b));
  var soft = 0.0;
  if (params.knee > 0.0) { soft = clamp((brightness - params.threshold + params.knee) / (2.0 * params.knee), 0.0, 1.0); }
  let contribution = max(brightness - params.threshold, params.knee * soft * soft);
  var scale = 0.0;
  if (brightness > 1e-8) { scale = contribution / brightness; }
  return c * scale;
}
fn weight(offset: i32) -> f32 {
  if (params.radius == 0u) { return 1.0; }
  let sigma = max(f32(params.radius) * 0.5, 0.5);
  return exp(-f32(offset * offset) / (2.0 * sigma * sigma));
}
@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.halfWidth || gid.y >= params.halfHeight) { return; }
  let base = (gid.y * 2u) * params.width + gid.x * 2u;
  let a = extract(inputImage[base].rgb);
  let b = extract(inputImage[base + 1u].rgb);
  let c = extract(inputImage[base + params.width].rgb);
  let d = extract(inputImage[base + params.width + 1u].rgb);
  outputImage[gid.y * params.halfWidth + gid.x] = vec4<f32>((a+b+c+d)*0.25, 1.0);
}
fn blur(gid: vec3<u32>, horizontalAxis: bool) {
  if (gid.x >= params.halfWidth || gid.y >= params.halfHeight) { return; }
  var total = vec3<f32>(0.0); var norm = 0.0;
  for (var k = -i32(params.radius); k <= i32(params.radius); k += 1) {
    let w = weight(k); norm += w;
    let xx = select(gid.x, u32(clamp(i32(gid.x)+k, 0, i32(params.halfWidth)-1)), horizontalAxis);
    let yy = select(u32(clamp(i32(gid.y)+k, 0, i32(params.halfHeight)-1)), gid.y, horizontalAxis);
    total += inputImage[yy * params.halfWidth + xx].rgb * w;
  }
  outputImage[gid.y * params.halfWidth + gid.x] = vec4<f32>(total / norm, 1.0);
}
@compute @workgroup_size(8, 8)
fn blurX(@builtin(global_invocation_id) gid: vec3<u32>) { blur(gid, true); }
@compute @workgroup_size(8, 8)
fn blurY(@builtin(global_invocation_id) gid: vec3<u32>) { blur(gid, false); }
@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let i = gid.y * params.width + gid.x;
  let b = (gid.y / 2u) * params.halfWidth + gid.x / 2u;
  let base = inputImage[i];
  let glow = glowImage[b];
  outputImage[i] = vec4<f32>(base.rgb + glow.rgb * params.intensity, base.a);
}
`;
