/**
 * Standalone indexed-triangle raster motion pass for static meshes.
 * Produces TAA-compatible backward vec2 pixel motion. Previous clip coordinates
 * are perspective-interpolated, then divided by interpolated w in the fragment
 * stage. A depth attachment selects the nearest current surface.
 *
 * No viewer integration, skinned/morph support, camera jitter, alpha-tested
 * geometry, clipping-transition correspondence, or production TAA claim.
 * The CPU oracle accepts triangles fully inside current clip volume and treats
 * exact edge coverage as unspecified; use interior pixels for validation.
 */
import { TERRA_TAA_MAX_PIXELS, TerraTaaResolveError } from './taa-resolve.ts';
import { TERRA_TAA_MOTION_INVALID_SENTINEL } from './taa-motion-vectors.ts';

export const TERRA_TAA_RASTER_MOTION_MAX_VERTICES = 262_144;
export const TERRA_TAA_RASTER_MOTION_MAX_INDICES = 786_432;
export const TERRA_TAA_RASTER_MOTION_MAX_BYTES = 64 * 1024 * 1024;
export const TERRA_TAA_RASTER_MOTION_UNIFORM_BYTES = 272;
const MAX_MATRIX_VALUE = 1e4;
const MAX_POSITION_VALUE = 1e4;
const MIN_W = 1e-7;

export interface TerraTaaRasterMotionMatrices {
  readonly currentModel: Float32Array;
  readonly previousModel: Float32Array;
  readonly currentViewProjection: Float32Array;
  readonly previousViewProjection: Float32Array;
}
export interface TerraTaaRasterMotionInput extends TerraTaaRasterMotionMatrices {
  readonly width: number;
  readonly height: number;
  /** xyz local positions, three Float32 values per vertex. */
  readonly positions: Float32Array;
  readonly indices: Uint16Array | Uint32Array;
}
export interface TerraTaaRasterMotionLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxTextureDimension2D: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
  readonly maxColorAttachmentBytesPerSample?: number;
}
export interface TerraTaaRasterMotionValidated {
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly pixelCount: number;
  readonly bytes: number;
  readonly unpackWorkgroupsX: number;
}
interface ClipVertex {
  readonly current: readonly [number, number, number, number];
  readonly previous: readonly [number, number, number, number];
  readonly x: number;
  readonly y: number;
  readonly depth: number;
}

function finiteF32(value: number): boolean {
  return Number.isFinite(value) && Math.abs(value) <= 3.4028234663852886e38;
}
function f32(value: number): number { return Math.fround(value); }
function validateMatrices(matrices: TerraTaaRasterMotionMatrices): void {
  for (const [name, matrix] of [
    ['currentModel', matrices.currentModel],
    ['previousModel', matrices.previousModel],
    ['currentViewProjection', matrices.currentViewProjection],
    ['previousViewProjection', matrices.previousViewProjection],
  ] as const) {
    if (!(matrix instanceof Float32Array) || matrix.length !== 16 ||
        !matrix.every(value => Number.isFinite(value) && Math.abs(value) <= MAX_MATRIX_VALUE)) {
      throw new TerraTaaResolveError(name + ' must be a finite 16-value Float32Array bounded to 1e4');
    }
  }
}
function matrixVector(matrix: Float32Array, vector: readonly [number, number, number, number]) {
  const result = [0, 0, 0, 0];
  for (let row = 0; row < 4; row += 1) {
    let value = f32(matrix[row]! * vector[0]);
    value = f32(value + f32(matrix[row + 4]! * vector[1]));
    value = f32(value + f32(matrix[row + 8]! * vector[2]));
    value = f32(value + f32(matrix[row + 12]! * vector[3]));
    result[row] = value;
  }
  return result as [number, number, number, number];
}
function project(model: Float32Array, viewProjection: Float32Array, p: readonly [number, number, number]) {
  const world = matrixVector(model, [f32(p[0]), f32(p[1]), f32(p[2]), 1]);
  return matrixVector(viewProjection, world);
}
function clipFiniteDepthValid(clip: readonly number[]): boolean {
  return clip.length === 4 && clip.every(finiteF32) && clip[3]! > MIN_W &&
    clip[2]! >= 0 && clip[2]! <= clip[3]!;
}
function clipInsideCurrent(clip: readonly number[]): boolean {
  return clipFiniteDepthValid(clip) && clip[0]! >= -clip[3]! && clip[0]! <= clip[3]! &&
    clip[1]! >= -clip[3]! && clip[1]! <= clip[3]!;
}
function makeClipVertex(input: TerraTaaRasterMotionInput, vertex: number): ClipVertex | undefined {
  const base = vertex * 3;
  const point = [input.positions[base]!, input.positions[base + 1]!, input.positions[base + 2]!] as const;
  const current = project(input.currentModel, input.currentViewProjection, point);
  const previous = project(input.previousModel, input.previousViewProjection, point);
  if (!clipInsideCurrent(current)) return undefined;
  const x = f32(f32(f32(current[0] / current[3]) * 0.5 + 0.5) * input.width);
  const y = f32(f32(0.5 - f32(current[1] / current[3]) * 0.5) * input.height);
  return { current, previous, x, y, depth: f32(current[2] / current[3]) };
}
function validateGeometry(input: TerraTaaRasterMotionInput): { vertexCount: number; indexCount: number; pixelCount: number } {
  if (input === null || typeof input !== 'object') throw new TerraTaaResolveError('raster motion input must be an object');
  const { width, height, positions, indices } = input;
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1 ||
      !Number.isSafeInteger(width * height) || width * height > TERRA_TAA_MAX_PIXELS) {
    throw new TerraTaaResolveError('raster motion viewport exceeds the bounded TAA pixel range');
  }
  if (!(positions instanceof Float32Array) || positions.length === 0 || positions.length % 3 !== 0) {
    throw new TerraTaaResolveError('positions must be non-empty xyz Float32 vertex data');
  }
  const vertexCount = positions.length / 3;
  if (vertexCount > TERRA_TAA_RASTER_MOTION_MAX_VERTICES) {
    throw new TerraTaaResolveError('raster motion vertex count exceeds its bound');
  }
  if (!(indices instanceof Uint16Array || indices instanceof Uint32Array) ||
      indices.length === 0 || indices.length % 3 !== 0) {
    throw new TerraTaaResolveError('indices must be non-empty Uint16/Uint32 triangle-list data');
  }
  if (indices.length > TERRA_TAA_RASTER_MOTION_MAX_INDICES) {
    throw new TerraTaaResolveError('raster motion index count exceeds its bound');
  }
  for (const value of positions) {
    if (!Number.isFinite(value) || Math.abs(value) > MAX_POSITION_VALUE) {
      throw new TerraTaaResolveError('positions must contain finite coordinates bounded to 1e4');
    }
  }
  for (const index of indices) if (index >= vertexCount) {
    throw new TerraTaaResolveError('triangle index exceeds the vertex count');
  }
  validateMatrices(input);
  return { vertexCount, indexCount: indices.length, pixelCount: width * height };
}

export function validateTerraTaaRasterMotionInput(input: TerraTaaRasterMotionInput): TerraTaaRasterMotionValidated {
  const { vertexCount, indexCount, pixelCount } = validateGeometry(input);
  const vertexBytes = vertexCount * 12;
  const indexBytes = indexCount * 4;
  const motionBytes = pixelCount * 8;
  const depthBytes = pixelCount * 4;
  const outputBytes = pixelCount * 8;
  const unpackParamsBytes = 16;
  const bytes = vertexBytes + indexBytes + motionBytes + depthBytes + outputBytes +
    TERRA_TAA_RASTER_MOTION_UNIFORM_BYTES + unpackParamsBytes;
  if (!Number.isSafeInteger(bytes) || bytes > TERRA_TAA_RASTER_MOTION_MAX_BYTES) {
    throw new TerraTaaResolveError('raster motion resources exceed the 64 MiB aggregate cap');
  }
  return Object.freeze({
    vertexCount, indexCount, pixelCount, bytes,
    unpackWorkgroupsX: Math.ceil(input.width / 8),
  });
}

export function validateTerraTaaRasterMotionGpuLimits(
  input: TerraTaaRasterMotionInput,
  limits: TerraTaaRasterMotionLimits,
): TerraTaaRasterMotionValidated {
  const validated = validateTerraTaaRasterMotionInput(input);
  const values = [
    limits.maxBufferSize, limits.maxStorageBufferBindingSize, limits.maxUniformBufferBindingSize,
    limits.maxTextureDimension2D, limits.maxComputeWorkgroupsPerDimension, limits.maxStorageBuffersPerShaderStage,
  ];
  if (!values.every(value => Number.isSafeInteger(value) && value > 0)) {
    throw new TerraTaaResolveError('raster motion GPU limits must be positive safe integers');
  }
  if (input.width > limits.maxTextureDimension2D || input.height > limits.maxTextureDimension2D) {
    throw new TerraTaaResolveError('raster motion extent exceeds maxTextureDimension2D');
  }
  const maxBuffer = Math.max(validated.vertexCount * 12, validated.indexCount * 4,
    validated.pixelCount * 8, TERRA_TAA_RASTER_MOTION_UNIFORM_BYTES);
  if (maxBuffer > limits.maxBufferSize) throw new TerraTaaResolveError('raster motion buffer exceeds maxBufferSize');
  if (validated.pixelCount * 8 > limits.maxStorageBufferBindingSize) {
    throw new TerraTaaResolveError('raster motion output exceeds maxStorageBufferBindingSize');
  }
  if (TERRA_TAA_RASTER_MOTION_UNIFORM_BYTES > limits.maxUniformBufferBindingSize) {
    throw new TerraTaaResolveError('raster motion matrices exceed maxUniformBufferBindingSize');
  }
  if (limits.maxStorageBuffersPerShaderStage < 1) throw new TerraTaaResolveError('unpack pass requires one storage buffer');
  if (Math.max(validated.unpackWorkgroupsX, Math.ceil(input.height / 8)) > limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraTaaResolveError('raster motion unpack dispatch exceeds workgroup limits');
  }
  if (limits.maxColorAttachmentBytesPerSample !== undefined &&
      (!Number.isSafeInteger(limits.maxColorAttachmentBytesPerSample) ||
       limits.maxColorAttachmentBytesPerSample < 8)) {
    throw new TerraTaaResolveError('rg32float motion attachment exceeds maxColorAttachmentBytesPerSample');
  }
  return validated;
}

/** CPU raster oracle for fully in-frustum triangles; exact edge coverage is intentionally unspecified. */
export function rasterizeTerraTaaMotionReference(input: TerraTaaRasterMotionInput): Float32Array {
  validateGeometry(input);
  const pixelCount = input.width * input.height;
  const output = new Float32Array(pixelCount * 2);
  const depth = new Float32Array(pixelCount).fill(1);
  for (let i = 0; i < output.length; i += 2) {
    output[i] = TERRA_TAA_MOTION_INVALID_SENTINEL;
    output[i + 1] = TERRA_TAA_MOTION_INVALID_SENTINEL;
  }
  const vertexCache = new Map<number, ClipVertex | undefined>();
  const get = (index: number) => {
    if (!vertexCache.has(index)) vertexCache.set(index, makeClipVertex(input, index));
    return vertexCache.get(index);
  };

  for (let tri = 0; tri < input.indices.length; tri += 3) {
    const a = get(input.indices[tri]!)!;
    const b = get(input.indices[tri + 1]!)!;
    const c = get(input.indices[tri + 2]!)!;
    if (!a || !b || !c) continue;
    const area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (!Number.isFinite(area) || Math.abs(area) < 1e-8) continue;
    const minX = Math.max(0, Math.floor(Math.min(a.x, b.x, c.x)));
    const maxX = Math.min(input.width - 1, Math.ceil(Math.max(a.x, b.x, c.x)) - 1);
    const minY = Math.max(0, Math.floor(Math.min(a.y, b.y, c.y)));
    const maxY = Math.min(input.height - 1, Math.ceil(Math.max(a.y, b.y, c.y)) - 1);
    for (let y = minY; y <= maxY; y += 1) {
      for (let x = minX; x <= maxX; x += 1) {
        const px = x + 0.5; const py = y + 0.5;
        const wa = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
        const wb = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
        const wc = 1 - wa - wb;
        if (wa < -1e-7 || wb < -1e-7 || wc < -1e-7) continue;
        const z = wa * a.depth + wb * b.depth + wc * c.depth;
        const pixel = y * input.width + x;
        if (!(z < depth[pixel]!)) continue;

        const denominator = wa / a.current[3] + wb / b.current[3] + wc / c.current[3];
        if (!Number.isFinite(denominator) || Math.abs(denominator) < 1e-12) continue;
        const pa = (wa / a.current[3]) / denominator;
        const pb = (wb / b.current[3]) / denominator;
        const pc = (wc / c.current[3]) / denominator;
        const previousClip = [0, 0, 0, 0];
        for (let k = 0; k < 4; k += 1) {
          previousClip[k] = f32(pa * a.previous[k]! + pb * b.previous[k]! + pc * c.previous[k]!);
        }
        let mx = TERRA_TAA_MOTION_INVALID_SENTINEL;
        let my = TERRA_TAA_MOTION_INVALID_SENTINEL;
        if (clipFiniteDepthValid(previousClip)) {
          const oldX = f32(f32(f32(previousClip[0]! / previousClip[3]!) * 0.5 + 0.5) * input.width);
          const oldY = f32(f32(0.5 - f32(previousClip[1]! / previousClip[3]!) * 0.5) * input.height);
          mx = f32(oldX - px);
          my = f32(oldY - py);
          if (!Number.isFinite(mx) || !Number.isFinite(my) ||
              Math.abs(mx) > TERRA_TAA_MAX_PIXELS || Math.abs(my) > TERRA_TAA_MAX_PIXELS) {
            mx = TERRA_TAA_MOTION_INVALID_SENTINEL;
            my = TERRA_TAA_MOTION_INVALID_SENTINEL;
          }
        }
        output[pixel * 2] = mx;
        output[pixel * 2 + 1] = my;
        depth[pixel] = z;
      }
    }
  }
  return output;
}

export interface TerraTaaRasterGBufferInput extends TerraTaaRasterMotionInput {
  /** Linear float32 RGBA material color per vertex. */
  readonly vertexColors: Float32Array;
}
export interface TerraTaaRasterGBuffer {
  readonly color: Float32Array;
  /** Positive view depth; zero denotes untouched background pixels. */
  readonly viewDepth: Float32Array;
}

/** CPU color/depth oracle for fully in-frustum triangles and interior pixels. */
export function rasterizeTerraTaaGBufferReference(input: TerraTaaRasterGBufferInput): TerraTaaRasterGBuffer {
  const { vertexCount, pixelCount } = validateGeometry(input);
  if (!(input.vertexColors instanceof Float32Array) || input.vertexColors.length !== vertexCount * 4) {
    throw new TerraTaaResolveError('vertexColors must have four Float32 values per vertex');
  }
  for (let i = 0; i < input.vertexColors.length; i += 1) {
    const value = input.vertexColors[i]!;
    if (!Number.isFinite(value) || value < 0 || value > 65_504) {
      throw new TerraTaaResolveError('vertexColors must be finite non-negative linear float values');
    }
    if (i % 4 === 3 && value > 1) throw new TerraTaaResolveError('vertex color alpha must be in [0, 1]');
  }
  const color = new Float32Array(pixelCount * 4);
  const viewDepth = new Float32Array(pixelCount);
  const rasterDepth = new Float32Array(pixelCount).fill(1);
  const cache = new Map<number, ClipVertex | undefined>();
  const get = (index: number) => {
    if (!cache.has(index)) cache.set(index, makeClipVertex(input, index));
    return cache.get(index);
  };
  for (let tri = 0; tri < input.indices.length; tri += 3) {
    const ia = input.indices[tri]!;
    const ib = input.indices[tri + 1]!;
    const ic = input.indices[tri + 2]!;
    const a = get(ia);
    const b = get(ib);
    const c = get(ic);
    if (!a || !b || !c) continue;
    const area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (!Number.isFinite(area) || Math.abs(area) < 1e-8) continue;
    const minX = Math.max(0, Math.floor(Math.min(a.x, b.x, c.x)));
    const maxX = Math.min(input.width - 1, Math.ceil(Math.max(a.x, b.x, c.x)) - 1);
    const minY = Math.max(0, Math.floor(Math.min(a.y, b.y, c.y)));
    const maxY = Math.min(input.height - 1, Math.ceil(Math.max(a.y, b.y, c.y)) - 1);
    for (let y = minY; y <= maxY; y += 1) {
      for (let x = minX; x <= maxX; x += 1) {
        const px = x + 0.5; const py = y + 0.5;
        const wa = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
        const wb = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
        const wc = 1 - wa - wb;
        if (wa < -1e-7 || wb < -1e-7 || wc < -1e-7) continue;
        const z = wa * a.depth + wb * b.depth + wc * c.depth;
        const pixel = y * input.width + x;
        if (!(z < rasterDepth[pixel]!)) continue;
        const denominator = wa / a.current[3] + wb / b.current[3] + wc / c.current[3];
        if (!Number.isFinite(denominator) || denominator <= 1e-12) continue;
        const pa = (wa / a.current[3]) / denominator;
        const pb = (wb / b.current[3]) / denominator;
        const pc = (wc / c.current[3]) / denominator;
        const out = pixel * 4;
        for (let channel = 0; channel < 4; channel += 1) {
          color[out + channel] = f32(
            pa * input.vertexColors[ia * 4 + channel]! +
            pb * input.vertexColors[ib * 4 + channel]! +
            pc * input.vertexColors[ic * 4 + channel]!,
          );
        }
        viewDepth[pixel] = f32(1 / denominator);
        rasterDepth[pixel] = z;
      }
    }
  }
  return { color, viewDepth };
}

/** Four column-major matrices plus viewport packed into the 272-byte WGSL uniform block. */
export function packTerraTaaRasterMotionMatrices(
  matrices: TerraTaaRasterMotionMatrices,
  width: number,
  height: number,
): Uint8Array {
  validateMatrices(matrices);
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1 ||
      width * height > TERRA_TAA_MAX_PIXELS) {
    throw new TerraTaaResolveError('raster motion uniform viewport is invalid');
  }
  const buffer = new ArrayBuffer(TERRA_TAA_RASTER_MOTION_UNIFORM_BYTES);
  const view = new Float32Array(buffer);
  view.set(matrices.currentModel, 0);
  view.set(matrices.previousModel, 16);
  view.set(matrices.currentViewProjection, 32);
  view.set(matrices.previousViewProjection, 48);
  const dimensions = new DataView(buffer);
  dimensions.setUint32(256, width, true);
  dimensions.setUint32(260, height, true);
  dimensions.setUint32(264, 0, true);
  dimensions.setUint32(268, 0, true);
  return new Uint8Array(buffer);
}

/** Render vertex/fragment pass with perspective-interpolated previous clip coordinates. */
export const TERRA_TAA_RASTER_MOTION_WGSL = String.raw`
struct Params {
  currentModel: mat4x4<f32>,
  previousModel: mat4x4<f32>,
  currentViewProjection: mat4x4<f32>,
  previousViewProjection: mat4x4<f32>,
  viewport: vec2<u32>,
  _padding: vec2<u32>,
};
@group(0) @binding(0) var<uniform> params: Params;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) @interpolate(perspective) previousClip: vec4<f32>,
};
@vertex
fn vsMain(@location(0) localPosition: vec3<f32>) -> VertexOut {
  let point = vec4<f32>(localPosition, 1.0);
  let currentClip = params.currentViewProjection * (params.currentModel * point);
  let previousClip = params.previousViewProjection * (params.previousModel * point);
  var out: VertexOut;
  out.position = currentClip;
  out.previousClip = previousClip;
  return out;
}
fn validPreviousClip(value: vec4<f32>) -> bool {
  return all(value == value) && all(abs(value) <= vec4<f32>(3.402823e38)) &&
    value.w > 1e-7 && value.z >= 0.0 && value.z <= value.w;
}
fn invalidMotion() -> vec2<f32> { return vec2<f32>(1048577.0); }
@fragment
fn fsMain(input: VertexOut) -> @location(0) vec2<f32> {
  let previousClip = input.previousClip;
  if (!validPreviousClip(previousClip)) { return invalidMotion(); }
  let ndc = previousClip.xy / previousClip.w;
  let previousPixel = vec2<f32>(
    (ndc.x * 0.5 + 0.5) * f32(params.viewport.x),
    (0.5 - ndc.y * 0.5) * f32(params.viewport.y)
  );
  let delta = previousPixel - input.position.xy;
  if (!all(delta == delta) || any(abs(delta) > vec2<f32>(1048576.0))) { return invalidMotion(); }
  return delta;
}
`;

export const TERRA_TAA_RASTER_MOTION_UNPACK_WGSL = String.raw`
@group(0) @binding(0) var motionTexture: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> motionOutput: array<vec2<f32>>;
struct Params { width: u32, height: u32, _padding: vec2<u32>, };
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let index = gid.y * params.width + gid.x;
  let value = textureLoad(motionTexture, vec2<i32>(gid.xy), 0);
  motionOutput[index] = value.xy;
}
`;
