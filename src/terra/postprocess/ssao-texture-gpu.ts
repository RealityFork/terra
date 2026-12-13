/**
 * Texture-backed experimental SSAO compute pass.
 *
 * The caller owns same-size, single-sample depth32float and rgba16float view-space
 * normal textures with TEXTURE_BINDING usage. Depth must use the standard finite-far
 * forward-Z WebGPU mapping (near=0, far=1); the producer must clear depth to 1.0
 * and use a forward-Z depth test. Reverse-Z and custom depth subranges are unsupported.
 * Depth exactly 1.0 is treated as the clear background, so geometry
 * exactly on the far plane is indistinguishable from clear; representable values below
 * 1.0 remain geometry. Geometry normals must be finite;
 * a zero vector safely returns visibility 1. Normal alpha is ignored. This helper
 * has no alpha-coverage input, so the caller's depth prepass must apply MASK
 * coverage and decide whether transparent geometry should occlude.
 *
 * Each frame only queue-writes projection/options uniforms; scene images stay on
 * the GPU. Submit the depth/normal producer work before encode: encode immediately
 * submits its dispatch on the same queue. The pass owns an rgba8unorm grayscale
 * visibility texture (alpha always 1) and its uniform buffer, and does no readback.
 * The output texture is shared across encodes; submit every consumer before the
 * next encode overwrites it. Dimensions are fixed; recreate the pass after resize.
 */
export const TERRA_TEXTURE_SSAO_MAX_PIXELS = 4_194_304;
export const TERRA_TEXTURE_SSAO_OUTPUT_FORMAT: GPUTextureFormat = 'rgba8unorm';
export const TERRA_TEXTURE_SSAO_UNIFORM_BYTES = 160;
const WORKGROUP_SIZE = 8;
const DEPTH_BACKGROUND = 1.0;
const FLOAT_BYTES = 4;

export interface TerraTextureSsaoOptions {
  /** View-space radius used to reject distant depth samples. */
  readonly radius: number;
  /** Minimum view-space separation along the receiver normal before occlusion. */
  readonly bias: number;
  /** Integer scale of the fixed pixel-space sample pattern. */
  readonly sampleRadiusPixels: number;
  /** AO strength, in [0,1]. */
  readonly intensity: number;
}

export interface TerraTextureSsaoProjection {
  /**
   * Column-major finite-far forward-Z WebGPU perspective or orthographic projection.
   * Must map near depth to 0 and far depth to 1; reverse-Z and custom depth ranges
   * are rejected because depth 1.0 is reserved for the clear-background sentinel.
   */
  readonly projection: ArrayLike<number>;
  /** Column-major inverse projection. */
  readonly inverseProjection: ArrayLike<number>;
}

export interface TerraTextureSsaoGpuLimits {
  readonly maxTextureDimension2D: number;
  readonly maxBufferSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxStorageTexturesPerShaderStage: number;
}

export interface TerraTextureSsaoGpuCapacity {
  readonly width: number;
  readonly height: number;
  readonly pixelCount: number;
  readonly workgroupsX: number;
  readonly workgroupsY: number;
  readonly uniformBytes: number;
}

export interface TerraTextureSsaoCpuInput extends TerraTextureSsaoProjection {
  readonly width: number;
  readonly height: number;
  /** One normalized WebGPU depth value per pixel. */
  readonly depth: Float32Array;
  /** View-space normal xyz, tightly packed three floats per pixel. */
  readonly normals: Float32Array;
}

export class TerraTextureSsaoGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraTextureSsaoGpuError';
  }
}

const SAMPLE_PATTERN: readonly (readonly [number, number])[] = [
  [1, 0], [-1, 0], [0, 1], [0, -1],
  [1, 1], [-1, 1], [1, -1], [-1, -1],
  [2, 1], [-2, 1], [2, -1], [-2, -1],
];

function fail(message: string): never {
  throw new TerraTextureSsaoGpuError(message);
}

function supportProjectionValue(matrix: ArrayLike<number>, label: string): void {
  if (!matrix || !Number.isSafeInteger(matrix.length) || matrix.length !== 16) {
    fail(label + ' must contain exactly 16 components');
  }
  for (let index = 0; index < 16; index += 1) {
    const source = matrix[index]!;
    const rounded = Math.fround(source);
    if (!Number.isFinite(source) || !Number.isFinite(rounded) || (source !== 0 && rounded === 0)) {
      fail(label + '[' + index + '] must be finite and representable as Float32 without underflow to zero');
    }
  }
}

function validateProjection(
  projectionInput: ArrayLike<number>,
  inverseProjectionInput: ArrayLike<number>,
): { readonly projection: Float32Array; readonly inverseProjection: Float32Array } {
  supportProjectionValue(projectionInput, 'projection');
  supportProjectionValue(inverseProjectionInput, 'inverseProjection');
  const projection = Float32Array.from({ length: 16 }, (_, index) => Math.fround(projectionInput[index]!));
  const inverseProjection = Float32Array.from({ length: 16 }, (_, index) => Math.fround(inverseProjectionInput[index]!));
  for (let direction = 0; direction < 2; direction += 1) {
    const left = direction === 0 ? projection : inverseProjection;
    const right = direction === 0 ? inverseProjection : projection;
    for (let column = 0; column < 4; column += 1) {
      for (let row = 0; row < 4; row += 1) {
        let value = 0;
        for (let k = 0; k < 4; k += 1) value += left[k * 4 + row]! * right[column * 4 + k]!;
        const expected = row === column ? 1 : 0;
        if (!Number.isFinite(value) || Math.abs(value - expected) > 2e-3) {
          fail('projection and inverseProjection must be inverse column-major matrices');
        }
      }
    }
  }

  const depthAt = (viewZ: number): number => {
    const z = projection[10]! * viewZ + projection[14]!;
    const w = projection[11]! * viewZ + projection[15]!;
    if (!Number.isFinite(z) || !Number.isFinite(w) || w <= 1e-12) {
      fail('projection must use forward-Z clip coordinates for view-space -Z');
    }
    return z / w;
  };
  if (!(depthAt(-2) > depthAt(-1))) fail('reverse-Z projection is unsupported');

  const perspective =
    Math.abs(projection[11]! + 1) <= 2e-3 &&
    Math.abs(projection[15]!) <= 2e-3 &&
    projection[10]! < 0 &&
    projection[14]! < 0;
  const orthographic =
    Math.abs(projection[11]!) <= 2e-3 &&
    Math.abs(projection[15]! - 1) <= 2e-3 &&
    projection[10]! < 0;
  if (!perspective && !orthographic) {
    fail('only finite-far perspective or orthographic matrices with standard forward-Z WebGPU depth are supported');
  }

  const near = projection[14]! / projection[10]!;
  const far = perspective
    ? projection[14]! / (projection[10]! + 1)
    : (projection[14]! - 1) / projection[10]!;
  if (!Number.isFinite(near) || !Number.isFinite(far) || near <= 0 || far <= near ||
      Math.abs(depthAt(-near)) > 2e-3 || Math.abs(depthAt(-far) - 1) > 2e-3) {
    fail('projection must map a positive finite near/far range to WebGPU depth [0,1]');
  }
  return { projection, inverseProjection };
}

export function validateTerraTextureSsaoOptions(options: TerraTextureSsaoOptions): void {
  if (!options || typeof options !== 'object') fail('options must be an object');
  const radius = Math.fround(options.radius);
  const bias = Math.fround(options.bias);
  if (!Number.isFinite(options.radius) || options.radius <= 0 || !Number.isFinite(radius) || radius <= 0) {
    fail('radius must be a positive finite Float32 view-space distance');
  }
  if (!Number.isFinite(options.bias) || options.bias < 0 || !Number.isFinite(bias) || bias < 0 || bias >= radius) {
    fail('bias must be finite, non-negative and smaller than radius after Float32 rounding');
  }
  if (!Number.isSafeInteger(options.sampleRadiusPixels) || options.sampleRadiusPixels < 1 ||
      options.sampleRadiusPixels > 64) {
    fail('sampleRadiusPixels must be an integer in [1,64]');
  }
  if (!Number.isFinite(options.intensity) || options.intensity < 0 || options.intensity > 1) {
    fail('intensity must be in [0,1]');
  }
}

export function validateTerraTextureSsaoGpuCapacity(
  width: number,
  height: number,
  limits: TerraTextureSsaoGpuLimits,
): TerraTextureSsaoGpuCapacity {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    fail('width and height must be positive safe integers');
  }
  const pixelCount = width * height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_TEXTURE_SSAO_MAX_PIXELS) {
    fail('pixel count exceeds hard limit ' + TERRA_TEXTURE_SSAO_MAX_PIXELS);
  }
  if (!limits || typeof limits !== 'object') fail('device limits are required');
  for (const [name, value] of Object.entries(limits)) {
    if (!Number.isSafeInteger(value) || value < 1) fail(name + ' must be a positive safe integer');
  }
  if (width > limits.maxTextureDimension2D || height > limits.maxTextureDimension2D) {
    fail('dimensions exceed maxTextureDimension2D');
  }
  if (TERRA_TEXTURE_SSAO_UNIFORM_BYTES > limits.maxBufferSize) fail('uniform buffer exceeds maxBufferSize');
  if (TERRA_TEXTURE_SSAO_UNIFORM_BYTES > limits.maxUniformBufferBindingSize) {
    fail('uniform buffer exceeds maxUniformBufferBindingSize');
  }
  const workgroupsX = Math.ceil(width / WORKGROUP_SIZE);
  const workgroupsY = Math.ceil(height / WORKGROUP_SIZE);
  if (Math.max(workgroupsX, workgroupsY) > limits.maxComputeWorkgroupsPerDimension) {
    fail('dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  if (limits.maxSampledTexturesPerShaderStage < 2) fail('SSAO requires two sampled textures per compute stage');
  if (limits.maxStorageTexturesPerShaderStage < 1) fail('SSAO requires one storage texture per compute stage');
  return { width, height, pixelCount, workgroupsX, workgroupsY, uniformBytes: TERRA_TEXTURE_SSAO_UNIFORM_BYTES };
}

function validateTexture(
  texture: GPUTexture,
  label: string,
  width: number,
  height: number,
  allowedFormats: readonly GPUTextureFormat[],
): void {
  if (!texture || typeof texture !== 'object') fail(label + ' must be a GPUTexture');
  if (!allowedFormats.includes(texture.format)) fail(label + ' has an unsupported format');
  if (texture.dimension !== '2d' || texture.width !== width || texture.height !== height ||
      texture.depthOrArrayLayers !== 1 || texture.sampleCount !== 1 || texture.mipLevelCount < 1) {
    fail(label + ' must be a matching single-sample 2D texture with one layer');
  }
  if ((texture.usage & GPUTextureUsage.TEXTURE_BINDING) === 0) {
    fail(label + ' must have TEXTURE_BINDING usage');
  }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function withGpuScopes<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
  let validation = false;
  let oom = false;
  let failed = false;
  let cause: unknown;
  let result!: T;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); validation = true;
    device.pushErrorScope('out-of-memory'); oom = true;
    result = operation();
  } catch (error) {
    failed = true;
    cause = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  if (oom) {
    try { pops.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  if (validation) {
    try { pops.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  for (const item of await Promise.allSettled(pops)) {
    if (item.status === 'rejected') errors.push(item.reason);
    else if (item.value) errors.push(item.value);
  }
  if (failed || errors.length > 0) {
    const detail = errors.map(errorMessage).join('; ');
    throw new TerraTextureSsaoGpuError(label + ' failed' + (detail ? ': ' + detail : ''), {
      cause: failed ? cause : errors[0],
    });
  }
  return result;
}

const WGSL = /* wgsl */ `
struct Params {
  projection: mat4x4<f32>,
  inverseProjection: mat4x4<f32>,
  extent: vec2<u32>,
  radius: f32,
  bias: f32,
  sampleRadiusPixels: u32,
  intensity: f32,
}
@group(0) @binding(0) var depthInput: texture_depth_2d;
@group(0) @binding(1) var normalInput: texture_2d<f32>;
@group(0) @binding(2) var outputVisibility: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> params: Params;

const SAMPLE_COUNT: u32 = 12u;
const SAMPLE_PATTERN: array<vec2<f32>, 12> = array<vec2<f32>, 12>(
  vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0),
  vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
  vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
  vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, -1.0),
  vec2<f32>(2.0, 1.0), vec2<f32>(-2.0, 1.0),
  vec2<f32>(2.0, -1.0), vec2<f32>(-2.0, -1.0)
);
const BACKGROUND_DEPTH: f32 = 1.0;

fn reconstructView(pixel: vec2<u32>, depth: f32) -> vec3<f32> {
  let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(params.extent);
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let view = params.inverseProjection * ndc;
  return view.xyz / view.w;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.extent.x || gid.y >= params.extent.y) { return; }
  let pixel = gid.xy;
  let centerDepth = textureLoad(depthInput, vec2<i32>(pixel), 0);
  if (centerDepth >= BACKGROUND_DEPTH) {
    textureStore(outputVisibility, vec2<i32>(pixel), vec4<f32>(1.0, 1.0, 1.0, 1.0));
    return;
  }
  let rawNormal = textureLoad(normalInput, vec2<i32>(pixel), 0).xyz;
  let normalLength = length(rawNormal);
  if (normalLength <= 1e-8) {
    textureStore(outputVisibility, vec2<i32>(pixel), vec4<f32>(1.0, 1.0, 1.0, 1.0));
    return;
  }
  let normal = rawNormal / normalLength;
  let center = reconstructView(pixel, centerDepth);
  var validSamples = 0.0;
  var occlusion = 0.0;
  for (var index = 0u; index < SAMPLE_COUNT; index += 1u) {
    let deltaPixel = vec2<i32>(SAMPLE_PATTERN[index] * f32(params.sampleRadiusPixels));
    let q = vec2<i32>(pixel) + deltaPixel;
    if (q.x < 0 || q.y < 0 || q.x >= i32(params.extent.x) || q.y >= i32(params.extent.y)) { continue; }
    let sampleDepth = textureLoad(depthInput, q, 0);
    if (sampleDepth >= BACKGROUND_DEPTH) { continue; }
    let sampleView = reconstructView(vec2<u32>(q), sampleDepth);
    let delta = sampleView - center;
    let distance = length(delta);
    if (distance <= 1e-8 || distance > params.radius) { continue; }
    validSamples += 1.0;
    if (delta.z > params.bias && dot(normal, delta) > params.bias) {
      occlusion += clamp(1.0 - distance / params.radius, 0.0, 1.0);
    }
  }
  var visibility = 1.0;
  if (validSamples > 0.0) {
    visibility = clamp(1.0 - params.intensity * occlusion / validSamples, 0.0, 1.0);
  }
  textureStore(outputVisibility, vec2<i32>(pixel), vec4<f32>(visibility, visibility, visibility, 1.0));
}
`;

function projectDepth(matrix: ArrayLike<number>, viewZ: number): number {
  const clipZ = matrix[10]! * viewZ + matrix[14]!;
  const clipW = matrix[11]! * viewZ + matrix[15]!;
  return clipZ / clipW;
}

function unproject(
  inverse: ArrayLike<number>,
  width: number,
  height: number,
  x: number,
  y: number,
  depth: number,
): [number, number, number] {
  const clipX = ((x + 0.5) / width) * 2 - 1;
  const clipY = 1 - ((y + 0.5) / height) * 2;
  const vx = inverse[0]! * clipX + inverse[4]! * clipY + inverse[8]! * depth + inverse[12]!;
  const vy = inverse[1]! * clipX + inverse[5]! * clipY + inverse[9]! * depth + inverse[13]!;
  const vz = inverse[2]! * clipX + inverse[6]! * clipY + inverse[10]! * depth + inverse[14]!;
  const vw = inverse[3]! * clipX + inverse[7]! * clipY + inverse[11]! * depth + inverse[15]!;
  if (!Number.isFinite(vw) || Math.abs(vw) < 1e-8) fail('inverse projection cannot reconstruct this depth sample');
  const result: [number, number, number] = [vx / vw, vy / vw, vz / vw];
  if (!result.every(Number.isFinite)) fail('inverse projection produced a non-finite view position');
  return result;
}

/** Deterministic CPU oracle for the matching texture-load kernel. */
export function computeTerraTextureSsaoReference(
  input: TerraTextureSsaoCpuInput,
  options: TerraTextureSsaoOptions,
): Float32Array {
  validateTerraTextureSsaoOptions(options);
  if (!input || !Number.isSafeInteger(input.width) || input.width < 1 ||
      !Number.isSafeInteger(input.height) || input.height < 1 ||
      !Number.isSafeInteger(input.width * input.height) ||
      input.width * input.height > TERRA_TEXTURE_SSAO_MAX_PIXELS) {
    fail('CPU input dimensions must be positive safe integers within the pixel limit');
  }
  const pixels = input.width * input.height;
  if (!(input.depth instanceof Float32Array) || input.depth.length !== pixels) {
    fail('CPU input depth must be one Float32 value per pixel');
  }
  if (!(input.normals instanceof Float32Array) || input.normals.length !== pixels * 3) {
    fail('CPU input normals must contain tightly packed xyz values');
  }
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    const depth = input.depth[pixel]!;
    if (!Number.isFinite(depth) || depth < 0 || depth > 1) fail('CPU depth must be finite and in [0,1]');
    const offset = pixel * 3;
    const x = input.normals[offset]!, y = input.normals[offset + 1]!, z = input.normals[offset + 2]!;
    if (![x, y, z].every(Number.isFinite)) fail('CPU normals must be finite');
    if (depth < DEPTH_BACKGROUND && Math.hypot(x, y, z) <= 1e-8) {
      fail('geometry pixels require a non-zero view-space normal');
    }
  }
  const matrices = validateProjection(input.projection, input.inverseProjection);
  const radius = Math.fround(options.radius);
  const bias = Math.fround(options.bias);
  const intensity = Math.fround(options.intensity);
  const output = new Float32Array(pixels);
  for (let y = 0; y < input.height; y += 1) {
    for (let x = 0; x < input.width; x += 1) {
      const pixel = y * input.width + x;
      const centerDepth = input.depth[pixel]!;
      if (centerDepth >= DEPTH_BACKGROUND) {
        output[pixel] = 1;
        continue;
      }
      const normalOffset = pixel * 3;
      const nx0 = input.normals[normalOffset]!;
      const ny0 = input.normals[normalOffset + 1]!;
      const nz0 = input.normals[normalOffset + 2]!;
      const normalLength = Math.hypot(nx0, ny0, nz0);
      if (normalLength <= 1e-8) {
        output[pixel] = 1;
        continue;
      }
      const normal = [nx0 / normalLength, ny0 / normalLength, nz0 / normalLength];
      const center = unproject(matrices.inverseProjection, input.width, input.height, x, y, centerDepth);
      let valid = 0;
      let occlusion = 0;
      for (const [offsetX, offsetY] of SAMPLE_PATTERN) {
        const sampleX = x + Math.round(offsetX * options.sampleRadiusPixels);
        const sampleY = y + Math.round(offsetY * options.sampleRadiusPixels);
        if (sampleX < 0 || sampleY < 0 || sampleX >= input.width || sampleY >= input.height) continue;
        const sampleDepth = input.depth[sampleY * input.width + sampleX]!;
        if (sampleDepth >= DEPTH_BACKGROUND) continue;
        const sampleView = unproject(matrices.inverseProjection, input.width, input.height, sampleX, sampleY, sampleDepth);
        const dx = sampleView[0] - center[0];
        const dy = sampleView[1] - center[1];
        const dz = sampleView[2] - center[2];
        const distance = Math.hypot(dx, dy, dz);
        if (distance <= 1e-8 || distance > radius) continue;
        valid += 1;
        if (dz > bias && normal[0]! * dx + normal[1]! * dy + normal[2]! * dz > bias) {
          occlusion += Math.max(0, Math.min(1, 1 - distance / radius));
        }
      }
      output[pixel] = valid === 0 ? 1 : Math.max(0, Math.min(1, 1 - intensity * occlusion / valid));
    }
  }
  return output;
}

export interface TerraTextureSsaoGpuPass {
  readonly width: number;
  readonly height: number;
  readonly outputTexture: GPUTexture;
  readonly capacity: TerraTextureSsaoGpuCapacity;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  /**
   * Queue uniforms and submit one dispatch. Submit the matching depth/normal producer
   * work before this call. The returned outputTexture is shared across calls; enqueue
   * and submit each consumer before the next encode overwrites that texture. Output is
   * grayscale rgba8unorm visibility with alpha 1; dimensions are fixed for this pass.
   */
  encode(projection: TerraTextureSsaoProjection, options: TerraTextureSsaoOptions): GPUTexture;
  dispose(): void;
}

export async function createTerraTextureSsaoGpuPass(
  device: GPUDevice,
  config: {
    readonly width: number;
    readonly height: number;
    readonly depthTexture: GPUTexture;
    readonly normalTexture: GPUTexture;
  },
): Promise<TerraTextureSsaoGpuPass> {
  if (!config || typeof config !== 'object') fail('config must be an object');
  const limits: TerraTextureSsaoGpuLimits = {
    maxTextureDimension2D: device.limits.maxTextureDimension2D,
    maxBufferSize: device.limits.maxBufferSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxSampledTexturesPerShaderStage: device.limits.maxSampledTexturesPerShaderStage,
    maxStorageTexturesPerShaderStage: device.limits.maxStorageTexturesPerShaderStage,
  };
  const capacity = validateTerraTextureSsaoGpuCapacity(config.width, config.height, limits);
  validateTexture(config.depthTexture, 'depthTexture', config.width, config.height, ['depth32float']);
  // rgba16float is a guaranteed filterable float texture format under the auto layout.
  validateTexture(config.normalTexture, 'normalTexture', config.width, config.height, ['rgba16float']);

  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let lost = false;
  let lossReason = '';
  void device.lost.then((info) => {
    lost = true;
    lossReason = info.message || 'device lost';
    for (const buffer of buffers) { try { buffer.destroy(); } catch {} }
    for (const texture of textures) { try { texture.destroy(); } catch {} }
  });

  try {
    const initial = await withGpuScopes(device, 'SSAO texture output and shader allocation', () => {
      const uniformBuffer = device.createBuffer({
        label: 'Terra texture SSAO parameters',
        size: capacity.uniformBytes,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(uniformBuffer);
      const outputTexture = device.createTexture({
        label: 'Terra texture SSAO visibility',
        size: [config.width, config.height],
        format: TERRA_TEXTURE_SSAO_OUTPUT_FORMAT,
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      textures.push(outputTexture);
      const module = device.createShaderModule({ label: 'Terra texture SSAO WGSL', code: WGSL });
      return { uniformBuffer, outputTexture, module };
    });
    const compilation = await initial.module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) {
      fail('WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('; '));
    }
    if (lost) fail('device was lost during initialization: ' + lossReason);
    const setup = await withGpuScopes(device, 'SSAO texture pipeline and bind group creation', () => {
      const pipeline = device.createComputePipeline({
        label: 'Terra texture SSAO compute pipeline',
        layout: 'auto',
        compute: { module: initial.module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'Terra texture SSAO depth/normal/output bindings',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: config.depthTexture.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 }) },
          { binding: 1, resource: config.normalTexture.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1 }) },
          { binding: 2, resource: initial.outputTexture.createView() },
          { binding: 3, resource: { buffer: initial.uniformBuffer } },
        ],
      });
      return { pipeline, bindGroup };
    });
    if (lost) fail('device was lost during initialization: ' + lossReason);

    let disposed = false;
    const pass: TerraTextureSsaoGpuPass = {
      width: config.width,
      height: config.height,
      outputTexture: initial.outputTexture,
      capacity,
      get disposed() { return disposed; },
      get deviceLost() { return lost; },
      encode(projection, options): GPUTexture {
        // Queue order pairs this dispatch with its writes, but the output texture is
        // reused; callers must submit consumers before the next encode.
        if (disposed) fail('SSAO texture pass is disposed');
        if (lost) fail('SSAO texture device is lost: ' + lossReason);
        if (!projection || typeof projection !== 'object') fail('projection parameters must be an object');
        const matrices = validateProjection(projection.projection, projection.inverseProjection);
        validateTerraTextureSsaoOptions(options);
        const data = new DataView(new ArrayBuffer(capacity.uniformBytes));
        for (let index = 0; index < 16; index += 1) {
          data.setFloat32(index * 4, matrices.projection[index]!, true);
          data.setFloat32((16 + index) * 4, matrices.inverseProjection[index]!, true);
        }
        data.setUint32(128, config.width, true);
        data.setUint32(132, config.height, true);
        data.setFloat32(136, Math.fround(options.radius), true);
        data.setFloat32(140, Math.fround(options.bias), true);
        data.setUint32(144, options.sampleRadiusPixels, true);
        data.setFloat32(148, Math.fround(options.intensity), true);
        try {
          device.queue.writeBuffer(initial.uniformBuffer, 0, new Uint8Array(data.buffer));
          const encoder = device.createCommandEncoder({ label: 'Terra texture SSAO dispatch' });
          const compute = encoder.beginComputePass({ label: 'Terra texture SSAO' });
          compute.setPipeline(setup.pipeline);
          compute.setBindGroup(0, setup.bindGroup);
          compute.dispatchWorkgroups(capacity.workgroupsX, capacity.workgroupsY);
          compute.end();
          device.queue.submit([encoder.finish()]);
          return initial.outputTexture;
        } catch (error) {
          pass.dispose();
          throw new TerraTextureSsaoGpuError('SSAO texture upload or dispatch failed; owned resources released', { cause: error });
        }
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of buffers) { try { buffer.destroy(); } catch {} }
        for (const texture of textures) { try { texture.destroy(); } catch {} }
      },
    };
    return pass;
  } catch (error) {
    for (const buffer of buffers) { try { buffer.destroy(); } catch {} }
    for (const texture of textures) { try { texture.destroy(); } catch {} }
    if (error instanceof TerraTextureSsaoGpuError) throw error;
    throw new TerraTextureSsaoGpuError('Could not initialize texture SSAO: ' + errorMessage(error), { cause: error });
  }
}
