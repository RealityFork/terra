/**
 * Bounded screen-space reflection hit layer for static opaque HDR scenes.
 *
 * Inputs are current-frame, same-device view-space data: finite-far forward-Z
 * right-handed perspective depth32float (near maps to 0, clear depth is 1),
 * normalized view-space normals in rgba16float, and finite linear HDR rgba16float.
 * Orthographic/reverse-Z/custom-subrange projections are unsupported. Output is
 * not composited: RGB is sampled hit radiance, alpha is confidence in [0, strength];
 * input alpha is ignored. Misses/backgrounds are zero.
 *
 * This is a short fixed-step screen-space ray marcher, not a complete reflection
 * model. It cannot see off-screen/occluded geometry and has no environment fallback,
 * spatial roughness blur, temporal accumulation, or material Fresnel. Roughness only
 * attenuates hit confidence with a bounded scalar fade; this is an approximation, not
 * a physically based rough reflection. The caller decides how to composite the hit
 * layer. The caller owns all three input textures.
 */
export const TERRA_SSR_ROUGHNESS_FADE_START = 0.05;
export const TERRA_SSR_ROUGHNESS_FADE_END = 0.4;
export const TERRA_SSR_MAX_PIXELS = 2_097_152;
export const TERRA_SSR_MAX_STEPS = 128;
export const TERRA_SSR_PARAMS_BYTES = 176;
const WORKGROUP_SIZE = 8;
const TEXTURE_BINDING = 0x04;
const STORAGE_BINDING = 0x08;
const STORAGE = 0x80;
const COPY_SRC = 0x01;

export interface TerraSsrOptions {
  /** Ray-march step count, bounded to 1..128. */
  readonly maxSteps: number;
  /** Maximum view-space ray distance. */
  readonly maxDistance: number;
  /** View-space distance per march step. */
  readonly stepLength: number;
  /** View-space depth intersection tolerance. */
  readonly thickness: number;
  /** Minimum travel before sampling to reduce self-hits; must exceed thickness. */
  readonly selfBias: number;
  /** Confidence scale in [0,1]. Does not alter hit radiance. */
  readonly strength: number;
  /** Screen-edge confidence fade in pixels; 0 disables the fade. */
  readonly edgeFadePixels: number;
  /**
   * Constant material roughness for this invocation, in [0,1]. Confidence fades
   * smoothly to zero over the fixed 0.05..0.4 interval; hit RGB is unchanged.
   * This does not blur the hit or model a rough BRDF. Partition mixed materials
   * by roughness if they need distinct attenuation.
   */
  readonly roughness: number;
}

export interface TerraSsrProjection {
  /** Column-major finite-far right-handed perspective projection, forward-Z WebGPU [0,1], and its inverse. */
  readonly projection: ArrayLike<number>;
  readonly inverseProjection: ArrayLike<number>;
}

export interface TerraSsrCpuInput extends TerraSsrProjection {
  readonly width: number;
  readonly height: number;
  /** Forward-Z depth32float values; 1 is clear/background. */
  readonly depth: Float32Array;
  /** Normalized view-space xyz, tightly packed. */
  readonly normals: Float32Array;
  /** Linear HDR rgba, tightly packed. */
  readonly hdr: Float32Array;
}

export interface TerraSsrGpuLimits {
  readonly maxTextureDimension2D: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxStorageTexturesPerShaderStage: number;
}

export class TerraSsrError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraSsrError';
  }
}

function fail(message: string): never {
  throw new TerraSsrError(message);
}

export function validateTerraSsrOptions(options: TerraSsrOptions): void {
  if (!options || !Number.isSafeInteger(options.maxSteps) ||
      options.maxSteps < 1 || options.maxSteps > TERRA_SSR_MAX_STEPS) {
    fail('SSR maxSteps must be an integer in [1, 128]');
  }
  for (const [name, value] of [
    ['maxDistance', options.maxDistance],
    ['stepLength', options.stepLength],
    ['thickness', options.thickness],
    ['selfBias', options.selfBias],
  ] as const) {
    if (!Number.isFinite(value) || value <= 0 || value > 100_000 ||
        !Number.isFinite(Math.fround(value)) || Math.fround(value) <= 0) {
      fail('SSR ' + name + ' must be a positive finite Float32 value no greater than 100000 view units');
    }
  }
  if (options.stepLength > options.maxDistance || options.thickness >= options.maxDistance ||
      options.selfBias <= options.thickness || options.selfBias + options.stepLength > options.maxDistance) {
    fail('SSR requires selfBias > thickness and at least one post-bias ray step within maxDistance');
  }
  if (!Number.isFinite(options.strength) || options.strength < 0 || options.strength > 1) {
    fail('SSR strength must be in [0, 1]');
  }
  if (!Number.isSafeInteger(options.edgeFadePixels) || options.edgeFadePixels < 0 || options.edgeFadePixels > 4096) {
    fail('SSR edgeFadePixels must be a bounded non-negative integer');
  }
  if (!Number.isFinite(options.roughness) || options.roughness < 0 || options.roughness > 1 ||
      !Number.isFinite(Math.fround(options.roughness))) {
    fail('SSR roughness must be a finite Float32 value in [0, 1]');
  }
}

export function validateTerraSsrCapacity(
  width: number,
  height: number,
  limits: TerraSsrGpuLimits,
): { readonly pixelCount: number; readonly workgroupsX: number; readonly workgroupsY: number } {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    fail('SSR dimensions must be positive safe integers');
  }
  const pixelCount = width * height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_SSR_MAX_PIXELS) {
    fail('SSR pixel count exceeds ' + TERRA_SSR_MAX_PIXELS);
  }
  if (!limits || !Number.isSafeInteger(limits.maxTextureDimension2D) ||
      width > limits.maxTextureDimension2D || height > limits.maxTextureDimension2D ||
      !Number.isSafeInteger(limits.maxUniformBufferBindingSize) ||
      limits.maxUniformBufferBindingSize < TERRA_SSR_PARAMS_BYTES ||
      !Number.isSafeInteger(limits.maxComputeWorkgroupsPerDimension) ||
      Math.ceil(width / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension ||
      Math.ceil(height / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension ||
      !Number.isSafeInteger(limits.maxSampledTexturesPerShaderStage) ||
      limits.maxSampledTexturesPerShaderStage < 3 ||
      !Number.isSafeInteger(limits.maxStorageTexturesPerShaderStage) ||
      limits.maxStorageTexturesPerShaderStage < 1) {
    fail('WebGPU limits do not support the bounded SSR pass');
  }
  return {
    pixelCount,
    workgroupsX: Math.ceil(width / WORKGROUP_SIZE),
    workgroupsY: Math.ceil(height / WORKGROUP_SIZE),
  };
}

function matrixValues(matrix: ArrayLike<number>, label: string): number[] {
  if (!matrix || matrix.length !== 16) fail(label + ' must contain 16 values');
  const values = Array.from(matrix);
  if (values.some((value) => !Number.isFinite(value) || !Number.isFinite(Math.fround(value)))) {
    fail(label + ' must contain finite Float32 values');
  }
  return values;
}

function validatePerspectiveProjection(projectionInput: ArrayLike<number>, inverseInput: ArrayLike<number>): {
  readonly projection: number[];
  readonly inverse: number[];
} {
  const projection = matrixValues(projectionInput, 'projection');
  const inverse = matrixValues(inverseInput, 'inverseProjection');
  const close = (a: number, b: number): boolean => Math.abs(a - b) <= 1e-4;
  if (projection.some((value) => Math.abs(value) > 1_000_000) ||
      inverse.some((value) => Math.abs(value) > 1_000_000)) {
    fail('SSR projection matrices exceed the bounded view-space range');
  }
  if (!close(projection[11]!, -1) || !close(projection[15]!, 0) ||
      projection[10]! >= -1 || projection[14]! >= 0) {
    fail('SSR requires a finite-far right-handed perspective projection with forward WebGPU [0,1] depth');
  }
  const near = projection[14]! / projection[10]!;
  const far = projection[14]! / (projection[10]! + 1);
  if (!Number.isFinite(near) || !Number.isFinite(far) || near <= 0 || far <= near || far > 1_000_000) {
    fail('SSR projection does not describe bounded finite forward-Z near/far planes');
  }
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let product = 0;
      for (let k = 0; k < 4; k += 1) product += projection[k * 4 + row]! * inverse[column * 4 + k]!;
      if (!close(product, row === column ? 1 : 0)) {
        fail('SSR projection and inverseProjection do not form an inverse pair');
      }
    }
  }
  return { projection, inverse };
}

function multiply4(matrix: readonly number[], value: readonly number[]): [number, number, number, number] {
  return [
    matrix[0]! * value[0]! + matrix[4]! * value[1]! + matrix[8]! * value[2]! + matrix[12]! * value[3]!,
    matrix[1]! * value[0]! + matrix[5]! * value[1]! + matrix[9]! * value[2]! + matrix[13]! * value[3]!,
    matrix[2]! * value[0]! + matrix[6]! * value[1]! + matrix[10]! * value[2]! + matrix[14]! * value[3]!,
    matrix[3]! * value[0]! + matrix[7]! * value[1]! + matrix[11]! * value[2]! + matrix[15]! * value[3]!,
  ];
}

function normalize3(x: number, y: number, z: number): [number, number, number] | undefined {
  const scale = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  if (!Number.isFinite(scale) || scale <= 1e-20) return undefined;
  const sx = x / scale, sy = y / scale, sz = z / scale;
  const length = Math.hypot(sx, sy, sz);
  if (!Number.isFinite(length) || length <= 1e-20) return undefined;
  return [sx / length, sy / length, sz / length];
}

function reconstructViewPosition(
  x: number,
  y: number,
  depth: number,
  width: number,
  height: number,
  inverseProjection: readonly number[],
): [number, number, number] | undefined {
  const ndcX = ((x + 0.5) / width) * 2 - 1;
  const ndcY = 1 - ((y + 0.5) / height) * 2;
  const view = multiply4(inverseProjection, [ndcX, ndcY, depth, 1]);
  if (!Number.isFinite(view[3]) || Math.abs(view[3]) <= 1e-20) return undefined;
  const result: [number, number, number] = [view[0] / view[3], view[1] / view[3], view[2] / view[3]];
  return result.every(Number.isFinite) ? result : undefined;
}

/** CPU oracle for the fixed-step view-space screen-space ray march. */
export function terraSsrCpu(input: TerraSsrCpuInput, options: TerraSsrOptions): Float32Array {
  validateTerraSsrOptions(options);
  const { width, height } = input;
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    fail('SSR CPU dimensions must be positive safe integers');
  }
  const pixelCount = width * height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount < 1 || pixelCount > TERRA_SSR_MAX_PIXELS ||
      input.depth.length !== pixelCount || input.normals.length !== pixelCount * 3 ||
      input.hdr.length !== pixelCount * 4) {
    fail('SSR CPU input arrays must match the bounded dimensions');
  }
  const { projection, inverse: inverseProjection } = validatePerspectiveProjection(input.projection, input.inverseProjection);
  for (let i = 0; i < input.depth.length; i += 1) {
    const value = input.depth[i]!;
    if (!Number.isFinite(value) || value < 0 || value > 1) fail('SSR depth values must be finite WebGPU [0,1]');
  }
  for (let i = 0; i < input.normals.length; i += 1) {
    if (!Number.isFinite(input.normals[i]!) || Math.abs(input.normals[i]!) > 1.01) {
      fail('SSR view-space normal components must be finite and within [-1.01, 1.01]');
    }
  }
  for (let i = 0; i < input.hdr.length; i += 1) {
    const value = input.hdr[i]!;
    if (!Number.isFinite(value) || Math.abs(value) > 65_504 ||
        (i % 4 !== 3 && value < 0) ||
        (i % 4 === 3 && (value < 0 || value > 1))) {
      fail('SSR HDR rgba16float must be finite, RGB non-negative, and alpha in [0,1]');
    }
  }

  const output = new Float32Array(pixelCount * 4);
  const maxDistance = Math.fround(options.maxDistance);
  const stepLength = Math.fround(options.stepLength);
  const thickness = Math.fround(options.thickness);
  const selfBias = Math.fround(options.selfBias);
  const strength = Math.fround(options.strength);
  const roughness = Math.fround(options.roughness);
  const fadeStart = Math.fround(TERRA_SSR_ROUGHNESS_FADE_START);
  const fadeEnd = Math.fround(TERRA_SSR_ROUGHNESS_FADE_END);
  const roughnessT = Math.max(0, Math.min(1, (roughness - fadeStart) / (fadeEnd - fadeStart)));
  const roughnessSmooth = roughnessT * roughnessT * (3 - 2 * roughnessT);
  const roughnessConfidence = 1 - roughnessSmooth;
  const maxSteps = options.maxSteps;
  const edgeFadePixels = options.edgeFadePixels;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = y * width + x;
      const depth = input.depth[index]!;
      if (depth >= 1) continue;
      const position = reconstructViewPosition(x, y, depth, width, height, inverseProjection);
      if (!position) continue;
      const nx = input.normals[index * 3]!, ny = input.normals[index * 3 + 1]!, nz = input.normals[index * 3 + 2]!;
      if (nx * nx + ny * ny + nz * nz <= 1e-12) continue;
      const normal = normalize3(nx, ny, nz);
      if (!normal) continue;
      if (position[0] * position[0] + position[1] * position[1] + position[2] * position[2] <= 1e-12) continue;
      const view = normalize3(-position[0], -position[1], -position[2]);
      if (!view) continue;
      const facing = normal[0] * view[0] + normal[1] * view[1] + normal[2] * view[2];
      if (facing <= 0) continue;
      const incident: [number, number, number] = [-view[0], -view[1], -view[2]];
      const ndoti = incident[0] * normal[0] + incident[1] * normal[1] + incident[2] * normal[2];
      const ray = normalize3(
        incident[0] - 2 * ndoti * normal[0],
        incident[1] - 2 * ndoti * normal[1],
        incident[2] - 2 * ndoti * normal[2],
      );
      if (!ray) continue;

      let hitIndex = -1;
      let traveled = 0;
      for (let step = 0; step < maxSteps; step += 1) {
        traveled = selfBias + stepLength * step;
        if (traveled > maxDistance) break;
        const qx = position[0] + ray[0] * traveled;
        const qy = position[1] + ray[1] * traveled;
        const qz = position[2] + ray[2] * traveled;
        const clip = multiply4(projection, [qx, qy, qz, 1]);
        if (!Number.isFinite(clip[3]) || clip[3] <= 1e-20) break;
        const ndcX = clip[0] / clip[3], ndcY = clip[1] / clip[3], ndcZ = clip[2] / clip[3];
        if (!Number.isFinite(ndcX) || !Number.isFinite(ndcY) || ndcZ < 0 || ndcZ >= 1) break;
        const sx = Math.floor((ndcX * 0.5 + 0.5) * width);
        const sy = Math.floor((0.5 - ndcY * 0.5) * height);
        if (sx < 0 || sx >= width || sy < 0 || sy >= height) break;
        const sampleDepth = input.depth[sy * width + sx]!;
        if (sampleDepth >= 1) continue;
        const scene = reconstructViewPosition(sx, sy, sampleDepth, width, height, inverseProjection);
        if (!scene) continue;
        const rayDepth = -qz;
        const sceneDepth = -scene[2];
        if (sceneDepth > -1e-5 && rayDepth >= sceneDepth - thickness &&
            rayDepth <= sceneDepth + thickness && traveled > selfBias) {
          hitIndex = sy * width + sx;
          break;
        }
      }
      if (hitIndex < 0) continue;
      const edgeDistance = Math.min(x, y, width - 1 - x, height - 1 - y) + 1;
      const edgeConfidence = edgeFadePixels > 0 ? Math.min(1, edgeDistance / edgeFadePixels) : 1;
      const distanceConfidence = Math.max(0, 1 - traveled / maxDistance);
      const confidence = strength * edgeConfidence * distanceConfidence * roughnessConfidence;
      if (confidence <= 0) continue;
      output.set(input.hdr.subarray(hitIndex * 4, hitIndex * 4 + 3), index * 4);
      output[index * 4 + 3] = confidence;
    }
  }
  return output;
}

const SSR_WGSL = `
struct Params {
  projection: mat4x4<f32>,
  inverseProjection: mat4x4<f32>,
  dims: vec4<u32>,
  march: vec4<f32>,
  control: vec4<f32>,
}
@group(0) @binding(0) var depthTexture: texture_depth_2d;
@group(0) @binding(1) var normalTexture: texture_2d<f32>;
@group(0) @binding(2) var hdrTexture: texture_2d<f32>;
@group(0) @binding(3) var outputTexture: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> params: Params;

fn reconstruct(pixel: vec2<i32>, depth: f32) -> vec3<f32> {
  let size = vec2<f32>(params.dims.xy);
  let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / size;
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let viewH = params.inverseProjection * ndc;
  if (abs(viewH.w) <= 1e-20) { return vec3<f32>(0.0); }
  return viewH.xyz / viewH.w;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dims.x || gid.y >= params.dims.y) { return; }
  let pixel = vec2<i32>(gid.xy);
  let depth = textureLoad(depthTexture, pixel, 0);
  if (depth >= 1.0) {
    textureStore(outputTexture, pixel, vec4<f32>(0.0));
    return;
  }
  let origin = reconstruct(pixel, depth);
  let normalRaw = textureLoad(normalTexture, pixel, 0).xyz;
  if (dot(normalRaw, normalRaw) <= 1e-12) {
    textureStore(outputTexture, pixel, vec4<f32>(0.0));
    return;
  }
  let normal = normalize(normalRaw);
  let viewRaw = -origin;
  if (dot(viewRaw, viewRaw) <= 1e-12) {
    textureStore(outputTexture, pixel, vec4<f32>(0.0));
    return;
  }
  let view = normalize(viewRaw);
  if (dot(normal, view) <= 0.0) {
    textureStore(outputTexture, pixel, vec4<f32>(0.0));
    return;
  }
  let ray = normalize(reflect(-view, normal));
  let size = vec2<i32>(params.dims.xy);
  var hitPixel = vec2<i32>(-1, -1);
  var hitDistance = 0.0;
  for (var step = 0u; step < params.dims.z; step += 1u) {
    let distance = params.march.w + f32(step) * params.march.y;
    if (distance > params.march.x) { break; }
    let point = origin + ray * distance;
    let clip = params.projection * vec4<f32>(point, 1.0);
    if (clip.w <= 1e-20) { break; }
    let ndc = clip.xyz / clip.w;
    if (ndc.z < 0.0 || ndc.z >= 1.0) { break; }
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { break; }
    let samplePixel = vec2<i32>(floor(uv * vec2<f32>(size)));
    let sampleDepth = textureLoad(depthTexture, samplePixel, 0);
    if (sampleDepth >= 1.0) { continue; }
    let scenePoint = reconstruct(samplePixel, sampleDepth);
    let rayDepth = -point.z;
    let sceneDepth = -scenePoint.z;
    if (sceneDepth > -1e-5 &&
        rayDepth >= sceneDepth - params.march.z &&
        rayDepth <= sceneDepth + params.march.z &&
        distance > params.march.w) {
      hitPixel = samplePixel;
      hitDistance = distance;
      break;
    }
  }
  if (hitPixel.x < 0) {
    textureStore(outputTexture, pixel, vec4<f32>(0.0));
    return;
  }
  let edge = min(min(gid.x, gid.y), min(params.dims.x - 1u - gid.x, params.dims.y - 1u - gid.y)) + 1u;
  var edgeConfidence = 1.0;
  if (params.dims.w > 0u) {
    edgeConfidence = min(1.0, f32(edge) / f32(params.dims.w));
  }
  let distanceConfidence = max(0.0, 1.0 - hitDistance / params.march.x);
  let roughnessT = clamp((params.control.y - 0.05) / 0.35, 0.0, 1.0);
  let roughnessSmooth = roughnessT * roughnessT * (3.0 - 2.0 * roughnessT);
  let roughnessConfidence = 1.0 - roughnessSmooth;
  let confidence = params.control.x * edgeConfidence * distanceConfidence * roughnessConfidence;
  let hitColor = textureLoad(hdrTexture, hitPixel, 0).rgb;
  textureStore(outputTexture, pixel, vec4<f32>(hitColor, confidence));
}
`;

function validateInputTexture(
  texture: GPUTexture,
  width: number,
  height: number,
  format: GPUTextureFormat,
  label: string,
  requiredUsage: number,
): void {
  if (!texture || texture.dimension !== '2d' || texture.depthOrArrayLayers !== 1 ||
      texture.width !== width || texture.height !== height ||
      texture.format !== format || texture.sampleCount !== 1 || (texture.usage & requiredUsage) !== requiredUsage) {
    fail(label + ' must be a same-size single-sample ' + format + ' texture with required usages on this device');
  }
}

export interface TerraSsrGpuPass {
  readonly width: number;
  readonly height: number;
  readonly outputTexture: GPUTexture;
  readonly outputView: GPUTextureView;
  readonly disposed: boolean;
  /**
   * Record one compute dispatch into a caller-owned command encoder; no submission/readback.
   * Submit this encoder before calling encode again, because the pass reuses its parameter
   * buffer and output texture. The caller must also order current-frame G-buffer production
   * before this pass on the same queue.
   */
  encode(
    encoder: GPUCommandEncoder,
    inputs: { readonly depth: GPUTexture; readonly normals: GPUTexture; readonly hdr: GPUTexture },
    projection: TerraSsrProjection,
    options: TerraSsrOptions,
  ): void;
  /** Dispose after the caller submits its final encoder referencing outputTexture. */
  dispose(): void;
}

async function withTerraSsrSetupScopes<T>(
  device: GPUDevice,
  label: string,
  operation: () => T,
): Promise<T> {
  let memoryOpen = false;
  let validationOpen = false;
  let operationFailed = false;
  let operationError: unknown;
  let value: T | undefined;
  const diagnostics: string[] = [];
  try {
    device.pushErrorScope('out-of-memory');
    memoryOpen = true;
    device.pushErrorScope('validation');
    validationOpen = true;
    value = operation();
  } catch (error) {
    operationFailed = true;
    operationError = error;
  }
  const pending: Array<{ name: string; promise: Promise<GPUError | null> }> = [];
  if (validationOpen) {
    validationOpen = false;
    try { pending.push({ name: 'validation', promise: device.popErrorScope() }); }
    catch (error) { diagnostics.push('validation scope pop failed: ' + String(error)); }
  }
  if (memoryOpen) {
    memoryOpen = false;
    try { pending.push({ name: 'out-of-memory', promise: device.popErrorScope() }); }
    catch (error) { diagnostics.push('out-of-memory scope pop failed: ' + String(error)); }
  }
  const settled = await Promise.allSettled(pending.map((entry) => entry.promise));
  for (let index = 0; index < settled.length; index += 1) {
    const result = settled[index]!;
    if (result.status === 'rejected') diagnostics.push(pending[index]!.name + ' scope rejected: ' + String(result.reason));
    else if (result.value) diagnostics.push(pending[index]!.name + ': ' + result.value.message);
  }
  if (operationFailed || diagnostics.length) {
    const primary = operationFailed
      ? operationError instanceof Error ? operationError.message : String(operationError)
      : undefined;
    const message = label + ' failed' + (primary ? ': ' + primary : '') +
      (diagnostics.length ? (primary ? '; GPU diagnostics: ' : ': ') + diagnostics.join('; ') : '');
    throw new TerraSsrError(message, { cause: operationFailed ? operationError : undefined });
  }
  return value as T;
}

export async function createTerraSsrGpuPass(
  device: GPUDevice,
  width: number,
  height: number,
): Promise<TerraSsrGpuPass> {
  const capacity = validateTerraSsrCapacity(width, height, {
    maxTextureDimension2D: device.limits.maxTextureDimension2D,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxSampledTexturesPerShaderStage: device.limits.maxSampledTexturesPerShaderStage,
    maxStorageTexturesPerShaderStage: device.limits.maxStorageTexturesPerShaderStage,
  });
  let outputTexture: GPUTexture | undefined;
  let outputView: GPUTextureView | undefined;
  let params: GPUBuffer | undefined;
  let pipeline: GPUComputePipeline | undefined;
  let layout: GPUBindGroupLayout | undefined;
  let disposed = false;
  let lostReason = '';
  void device.lost.then((info) => { lostReason = info.message || 'device lost'; });
  const assertDeviceActive = (): void => {
    if (lostReason) fail('SSR device is lost: ' + lostReason);
  };
  try {
    assertDeviceActive();
    await withTerraSsrSetupScopes(device, 'SSR texture and uniform allocation', () => {
      outputTexture = device.createTexture({
        label: 'Terra SSR hit radiance and confidence',
        size: [width, height],
        format: 'rgba16float',
        usage: STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC,
      });
      params = device.createBuffer({
        label: 'Terra SSR projection and march parameters',
        size: TERRA_SSR_PARAMS_BYTES,
        usage: 0x40 | 0x08,
      });
    });
    const module = device.createShaderModule({ label: 'Terra bounded screen-space reflection WGSL', code: SSR_WGSL });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === 'error');
    if (errors.length) throw new TerraSsrError('SSR WGSL compilation failed: ' + errors.map((item) => item.message).join('; '));
    assertDeviceActive();
    await withTerraSsrSetupScopes(device, 'SSR pipeline and layout setup', () => {
      layout = device.createBindGroupLayout({
        label: 'Terra SSR input/output layout',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: TERRA_SSR_PARAMS_BYTES } },
        ],
      });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
      pipeline = device.createComputePipeline({
        label: 'Terra bounded screen-space reflection pipeline',
        layout: pipelineLayout,
        compute: { module, entryPoint: 'main' },
      });
      outputView = outputTexture!.createView();
    });
    assertDeviceActive();
    if (!outputTexture || !outputView || !params || !pipeline || !layout) fail('SSR GPU setup did not create all resources');
  } catch (error) {
    try { params?.destroy(); } catch { /* continue cleanup */ }
    try { outputTexture?.destroy(); } catch { /* continue cleanup */ }
    throw new TerraSsrError('Could not create SSR GPU pass: ' + (error instanceof Error ? error.message : String(error)), { cause: error });
  }

  const ownedOutput = outputTexture!;
  const ownedParams = params!;
  const ownedPipeline = pipeline!;
  const ownedLayout = layout!;
  const ownedView = outputView!;
  const usedEncoders = new WeakSet<object>();
  const encode = (
    encoder: GPUCommandEncoder,
    inputs: { readonly depth: GPUTexture; readonly normals: GPUTexture; readonly hdr: GPUTexture },
    camera: TerraSsrProjection,
    options: TerraSsrOptions,
  ): void => {
    if (disposed) fail('SSR pass is disposed');
    assertDeviceActive();
    if (!encoder || typeof encoder.beginComputePass !== 'function') fail('SSR requires a live GPUCommandEncoder');
    if (usedEncoders.has(encoder)) fail('SSR pass can encode only once per command encoder');
    validateTerraSsrOptions(options);
    if (!inputs || !inputs.depth || !inputs.normals || !inputs.hdr) {
      fail('SSR depth, normals, and HDR inputs are all required; missing G-buffer data is not substituted');
    }
    validateInputTexture(inputs.depth, width, height, 'depth32float', 'depth input', TEXTURE_BINDING);
    validateInputTexture(inputs.normals, width, height, 'rgba16float', 'view-space normal input', TEXTURE_BINDING);
    validateInputTexture(inputs.hdr, width, height, 'rgba16float', 'linear HDR input', TEXTURE_BINDING);
    if (!camera) fail('SSR projection and inverseProjection are required');
    const matrices = validatePerspectiveProjection(camera.projection, camera.inverseProjection);
    const projection = matrices.projection;
    const inverseProjection = matrices.inverse;
    const staging = new ArrayBuffer(TERRA_SSR_PARAMS_BYTES);
    const floats = new Float32Array(staging);
    floats.set(projection, 0);
    floats.set(inverseProjection, 16);
    const uints = new Uint32Array(staging);
    uints.set([width, height, options.maxSteps, options.edgeFadePixels], 32);
    floats.set([
      options.maxDistance, options.stepLength, options.thickness, options.selfBias,
      options.strength, options.roughness, 0, 0,
    ], 36);
    device.queue.writeBuffer(ownedParams, 0, new Uint8Array(staging));
    const bindGroup = device.createBindGroup({
      label: 'Terra SSR current-frame geometry/color bindings',
      layout: ownedLayout,
      entries: [
        { binding: 0, resource: inputs.depth.createView() },
        { binding: 1, resource: inputs.normals.createView() },
        { binding: 2, resource: inputs.hdr.createView() },
        { binding: 3, resource: ownedView },
        { binding: 4, resource: { buffer: ownedParams, size: TERRA_SSR_PARAMS_BYTES } },
      ],
    });
    const pass = encoder.beginComputePass({ label: 'Terra SSR view-space ray march' });
    pass.setPipeline(ownedPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(capacity.workgroupsX, capacity.workgroupsY);
    pass.end();
    usedEncoders.add(encoder);
  };
  return {
    width,
    height,
    outputTexture: ownedOutput,
    outputView: ownedView,
    get disposed() { return disposed; },
    encode,
    dispose() {
      if (disposed) return;
      disposed = true;
      try { ownedParams.destroy(); } finally { ownedOutput.destroy(); }
    },
  };
}
