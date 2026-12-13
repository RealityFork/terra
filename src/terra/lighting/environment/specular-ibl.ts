/**
 * Experimental split-sum specular IBL reference implementation.
 *
 * This module is a CPU precompute prototype, not connected to the viewer. It
 * builds a positive-weight GGX radiance prefilter and an environment BRDF LUT.
 * The prefilter uses the n=v approximation and does not select source mips by
 * sample PDF; small bright sources can therefore alias.
 */
export const MAX_SPECULAR_ENVIRONMENT_PIXELS = 1_048_576;
export const MAX_SPECULAR_FACE_SIZE = 128;
export const MAX_SPECULAR_SAMPLES = 4096;
export const MAX_SPECULAR_OUTPUT_TEXELS = 1_000_000;
export const HALF_FLOAT_MAX = 65504;

export type Vec3 = readonly [number, number, number];
export type Rgb = readonly [number, number, number];

export interface LinearEnvironment {
  readonly width: number;
  readonly height: number;
  /** Interleaved, linear HDR RGB radiance; finite and non-negative. */
  readonly rgb: Float32Array;
}

export interface SpecularPrefilterLevel {
  readonly size: number;
  readonly roughness: number;
  /** Six faces in +X, -X, +Y, -Y, +Z, -Z order; RGB float32. */
  readonly faces: readonly Float32Array[];
}

export interface SpecularPrefilter {
  readonly faceSize: number;
  readonly levels: readonly SpecularPrefilterLevel[];
  readonly sampleCount: number;
  readonly texelCount: number;
  readonly byteLength: number;
}

export interface BrdfLut {
  readonly width: number;
  readonly height: number;
  /** Interleaved A, B float32 values; x = NoV, y = perceptual roughness. */
  readonly ab: Float32Array;
  readonly sampleCount: number;
  readonly byteLength: number;
}

const TAU = Math.PI * 2;
const PI = Math.PI;
const MIN_ALPHA = 1e-4;
const GOLDEN_RATIO = (1 + Math.sqrt(5)) / 2;

function assertInteger(value: number, label: string, min: number, max: number): void {
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    throw new RangeError(label + " must be a safe integer in [" + min + ", " + max + "].");
  }
}

function validateEnvironment(environment: LinearEnvironment): void {
  if (!environment || !Number.isSafeInteger(environment.width) || environment.width < 1 ||
      !Number.isSafeInteger(environment.height) || environment.height < 1) {
    throw new RangeError("Specular IBL environment dimensions must be positive safe integers.");
  }
  const pixelCount = environment.width * environment.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > MAX_SPECULAR_ENVIRONMENT_PIXELS) {
    throw new RangeError("Specular IBL environment exceeds the " + MAX_SPECULAR_ENVIRONMENT_PIXELS + "-pixel safety limit.");
  }
  if (!(environment.rgb instanceof Float32Array) || environment.rgb.length !== pixelCount * 3) {
    throw new TypeError("Specular IBL expects exactly width*height linear RGB Float32 radiance values.");
  }
  for (let i = 0; i < environment.rgb.length; i += 1) {
    const value = environment.rgb[i]!;
    if (!Number.isFinite(value) || value < 0) {
      throw new RangeError("Specular IBL radiance at float " + i + " must be finite and non-negative.");
    }
  }
}

function normalize(v: Vec3): [number, number, number] {
  const length = Math.hypot(v[0], v[1], v[2]);
  if (!Number.isFinite(length) || length <= 1e-20) throw new RangeError("Specular IBL direction must be finite and non-zero.");
  return [v[0] / length, v[1] / length, v[2] / length];
}

function radicalInverseVdc(bitsInput: number): number {
  let bits = bitsInput >>> 0;
  bits = ((bits << 16) | (bits >>> 16)) >>> 0;
  bits = (((bits & 0x55555555) << 1) | ((bits & 0xaaaaaaaa) >>> 1)) >>> 0;
  bits = (((bits & 0x33333333) << 2) | ((bits & 0xcccccccc) >>> 2)) >>> 0;
  bits = (((bits & 0x0f0f0f0f) << 4) | ((bits & 0xf0f0f0f0) >>> 4)) >>> 0;
  bits = (((bits & 0x00ff00ff) << 8) | ((bits & 0xff00ff00) >>> 8)) >>> 0;
  return bits * 2.3283064365386963e-10;
}

/** Deterministic low-discrepancy point used by the prototype's Hammersley set. */
export function specularHammersley(index: number, count: number): readonly [number, number] {
  assertInteger(count, "Hammersley sample count", 1, MAX_SPECULAR_SAMPLES);
  assertInteger(index, "Hammersley sample index", 0, count - 1);
  return [index / count, radicalInverseVdc(index)];
}

function importanceSampleGgx(xi: readonly [number, number], alpha: number): [number, number, number] {
  const phi = TAU * xi[0];
  const alpha2 = alpha * alpha;
  const cosTheta = Math.sqrt(Math.max(0, (1 - xi[1]) / (1 + (alpha2 - 1) * xi[1])));
  const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
  return [Math.cos(phi) * sinTheta, Math.sin(phi) * sinTheta, cosTheta];
}

function localToWorld(local: Vec3, normal: Vec3): [number, number, number] {
  const up: Vec3 = Math.abs(normal[2]) < 0.999 ? [0, 0, 1] : [1, 0, 0];
  const tangent = normalize([
    up[1] * normal[2] - up[2] * normal[1],
    up[2] * normal[0] - up[0] * normal[2],
    up[0] * normal[1] - up[1] * normal[0],
  ]);
  const bitangent: Vec3 = [
    normal[1] * tangent[2] - normal[2] * tangent[1],
    normal[2] * tangent[0] - normal[0] * tangent[2],
    normal[0] * tangent[1] - normal[1] * tangent[0],
  ];
  return normalize([
    tangent[0] * local[0] + bitangent[0] * local[1] + normal[0] * local[2],
    tangent[1] * local[0] + bitangent[1] * local[1] + normal[1] * local[2],
    tangent[2] * local[0] + bitangent[2] * local[1] + normal[2] * local[2],
  ]);
}

/** GGX NDF in the chosen roughness convention: alpha = roughness^2. */
export function ggxDistribution(noH: number, roughness: number): number {
  if (!Number.isFinite(noH) || noH < 0 || noH > 1 ||
      !Number.isFinite(roughness) || roughness < 0 || roughness > 1) {
    throw new RangeError("GGX requires NoH and roughness in [0, 1].");
  }
  const alpha = Math.max(roughness * roughness, MIN_ALPHA);
  const alpha2 = alpha * alpha;
  const denominator = noH * noH * (alpha2 - 1) + 1;
  return alpha2 / Math.max(PI * denominator * denominator, 1e-30);
}

function smithLambda(noX: number, alpha: number): number {
  if (noX <= 0) return Infinity;
  const noX2 = noX * noX;
  return 0.5 * (Math.sqrt(1 + alpha * alpha * (1 - noX2) / noX2) - 1);
}

function smithG2Correlated(noV: number, noL: number, alpha: number): number {
  if (noV <= 0 || noL <= 0) return 0;
  const lambda = smithLambda(noV, alpha) + smithLambda(noL, alpha);
  return 1 / (1 + lambda);
}

function reflectIncident(incident: Vec3, halfVector: Vec3): [number, number, number] {
  const dot = incident[0] * halfVector[0] + incident[1] * halfVector[1] + incident[2] * halfVector[2];
  return [
    2 * dot * halfVector[0] - incident[0],
    2 * dot * halfVector[1] - incident[1],
    2 * dot * halfVector[2] - incident[2],
  ];
}

/** Direction convention matches the Terra diffuse experiment: Y up, +X at phi=0. */
export function equirectangularDirection(u: number, v: number): [number, number, number] {
  if (!Number.isFinite(u) || !Number.isFinite(v)) {
    throw new RangeError("Equirectangular UV coordinates must be finite.");
  }
  const theta = Math.max(0, Math.min(1, v)) * PI;
  const phi = u * TAU - PI;
  const sinTheta = Math.sin(theta);
  return [sinTheta * Math.cos(phi), Math.cos(theta), sinTheta * Math.sin(phi)];
}

/** Direction of a texel center on a cube face in +X,-X,+Y,-Y,+Z,-Z order. */
export function cubeTexelDirection(face: number, x: number, y: number, size: number): [number, number, number] {
  assertInteger(face, "Cube face", 0, 5);
  assertInteger(size, "Cube face size", 1, MAX_SPECULAR_FACE_SIZE);
  assertInteger(x, "Cube x", 0, size - 1);
  assertInteger(y, "Cube y", 0, size - 1);
  const s = 2 * (x + 0.5) / size - 1;
  const t = 2 * (y + 0.5) / size - 1;
  switch (face) {
    case 0: return normalize([1, -t, -s]);
    case 1: return normalize([-1, -t, s]);
    case 2: return normalize([s, 1, t]);
    case 3: return normalize([s, -1, -t]);
    case 4: return normalize([s, -t, 1]);
    default: return normalize([-s, -t, -1]);
  }
}

function sampleEnvironmentLinear(environment: LinearEnvironment, directionInput: Vec3): [number, number, number] {
  const [x, y, z] = normalize(directionInput);
  const u = (Math.atan2(z, x) + PI) / TAU;
  const v = Math.acos(Math.max(-1, Math.min(1, y))) / PI;
  const px = u * environment.width - 0.5;
  const py = v * environment.height - 0.5;
  const x0 = Math.floor(px);
  const y0 = Math.floor(py);
  const tx = px - x0;
  const ty = py - y0;
  const wrapX = (column: number) => ((column % environment.width) + environment.width) % environment.width;
  const clampY = (row: number) => Math.max(0, Math.min(environment.height - 1, row));
  const samples = [
    [wrapX(x0), clampY(y0), (1 - tx) * (1 - ty)],
    [wrapX(x0 + 1), clampY(y0), tx * (1 - ty)],
    [wrapX(x0), clampY(y0 + 1), (1 - tx) * ty],
    [wrapX(x0 + 1), clampY(y0 + 1), tx * ty],
  ] as const;
  const rgb = [0, 0, 0];
  for (const [column, row, weight] of samples) {
    const offset = (row * environment.width + column) * 3;
    for (let channel = 0; channel < 3; channel += 1) rgb[channel]! += environment.rgb[offset + channel]! * weight;
  }
  return rgb as [number, number, number];
}

function prefilterTexel(environment: LinearEnvironment, normal: Vec3, roughness: number, sampleCount: number): [number, number, number] {
  if (roughness === 0) return sampleEnvironmentLinear(environment, normal);
  const alpha = Math.max(roughness * roughness, MIN_ALPHA);
  const sum = [0, 0, 0];
  let totalWeight = 0;
  for (let i = 0; i < sampleCount; i += 1) {
    const xi = specularHammersley(i, sampleCount);
    const halfLocal = importanceSampleGgx(xi, alpha);
    const halfWorld = localToWorld(halfLocal, normal);
    const light = normalize(reflectIncident(normal, halfWorld));
    const noL = Math.max(normal[0] * light[0] + normal[1] * light[1] + normal[2] * light[2], 0);
    if (noL <= 0) continue;
    const radiance = sampleEnvironmentLinear(environment, light);
    for (let channel = 0; channel < 3; channel += 1) sum[channel]! += radiance[channel]! * noL;
    totalWeight += noL;
  }
  if (!(totalWeight > 0) || !Number.isFinite(totalWeight)) throw new RangeError("GGX prefilter produced no finite positive sample weight.");
  const output = sum.map((value) => value / totalWeight) as [number, number, number];
  if (output.some((value) => !Number.isFinite(value) || value < 0 || value > 3.402823466e38)) {
    throw new RangeError("GGX prefilter output is non-finite, negative, or exceeds float32.");
  }
  return output;
}

/**
 * Build a positive weighted, roughness-indexed cubemap. Every mip is filtered
 * from the original environment. No PDF-based source mip is used in this
 * prototype, so narrow HDR emitters can alias; roughness=0 is a direct sample.
 */
export function prefilterSpecularEnvironment(
  environment: LinearEnvironment,
  options: { faceSize?: number; sampleCount?: number; mipCount?: number } = {},
): SpecularPrefilter {
  validateEnvironment(environment);
  const faceSize = options.faceSize ?? 32;
  const sampleCount = options.sampleCount ?? 64;
  assertInteger(faceSize, "Cube face size", 1, MAX_SPECULAR_FACE_SIZE);
  assertInteger(sampleCount, "GGX sample count", 1, MAX_SPECULAR_SAMPLES);
  const maxMipCount = Math.floor(Math.log2(faceSize)) + 1;
  const mipCount = options.mipCount ?? maxMipCount;
  assertInteger(mipCount, "Mip count", 1, maxMipCount);
  let texelCount = 0;
  const levels: SpecularPrefilterLevel[] = [];
  for (let mip = 0; mip < mipCount; mip += 1) {
    const size = Math.max(1, faceSize >> mip);
    const roughness = mipCount === 1 ? 0 : mip / (mipCount - 1);
    const faces: Float32Array[] = [];
    for (let face = 0; face < 6; face += 1) {
      const pixels = new Float32Array(size * size * 3);
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          const direction = cubeTexelDirection(face, x, y, size);
          const rgb = prefilterTexel(environment, direction, roughness, sampleCount);
          const offset = (y * size + x) * 3;
          pixels[offset] = rgb[0];
          pixels[offset + 1] = rgb[1];
          pixels[offset + 2] = rgb[2];
        }
      }
      faces.push(pixels);
      texelCount += size * size;
      if (texelCount > MAX_SPECULAR_OUTPUT_TEXELS) {
        throw new RangeError("Specular prefilter output exceeds its safety texel limit.");
      }
    }
    levels.push({ size, roughness, faces });
  }
  return { faceSize, levels, sampleCount, texelCount, byteLength: texelCount * 3 * 4 };
}

function sampleGGXHalf(noV: number, roughness: number, xi: readonly [number, number]): { h: [number, number, number]; v: [number, number, number] } {
  const alpha = Math.max(roughness * roughness, MIN_ALPHA);
  const v: [number, number, number] = [Math.sqrt(Math.max(0, 1 - noV * noV)), 0, noV];
  const h = localToWorld(importanceSampleGgx(xi, alpha), [0, 0, 1]);
  return { h, v };
}

function integrateBrdf(noV: number, roughness: number, sampleCount: number): readonly [number, number] {
  if (roughness === 0) return [1, 0];
  const alpha = Math.max(roughness * roughness, MIN_ALPHA);
  const aVector = [0, 0, 0];
  let A = 0;
  let B = 0;
  for (let i = 0; i < sampleCount; i += 1) {
    const { h, v } = sampleGGXHalf(noV, roughness, specularHammersley(i, sampleCount));
    const voH = Math.max(v[0] * h[0] + v[1] * h[1] + v[2] * h[2], 0);
    if (voH <= 0) continue;
    const l = normalize(reflectIncident(v, h));
    const noL = Math.max(l[2], 0);
    const noH = Math.max(h[2], 0);
    if (noL <= 0 || noH <= 0) continue;
    const g = smithG2Correlated(noV, noL, alpha);
    const visibility = g * voH / Math.max(noH * noV, 1e-12);
    const fc = Math.pow(1 - voH, 5);
    A += (1 - fc) * visibility;
    B += fc * visibility;
  }
  const result: [number, number] = [A / sampleCount, B / sampleCount];
  if (result.some((value) => !Number.isFinite(value) || value < -1e-7)) {
    throw new RangeError("BRDF integration produced invalid coefficients.");
  }
  return [Math.max(0, result[0]), Math.max(0, result[1])];
}

/** Integrate the split-sum A/B terms on a roughness × NoV grid. */
export function integrateSpecularBrdfLut(
  options: { width?: number; height?: number; sampleCount?: number } = {},
): BrdfLut {
  const width = options.width ?? 64;
  const height = options.height ?? 64;
  const sampleCount = options.sampleCount ?? 128;
  assertInteger(width, "BRDF LUT width", 2, 512);
  assertInteger(height, "BRDF LUT height", 2, 512);
  assertInteger(sampleCount, "BRDF integration sample count", 1, MAX_SPECULAR_SAMPLES);
  const ab = new Float32Array(width * height * 2);
  for (let y = 0; y < height; y += 1) {
    const roughness = y / (height - 1);
    for (let x = 0; x < width; x += 1) {
      const noV = Math.max((x + 0.5) / width, 1e-4);
      const [A, B] = integrateBrdf(noV, roughness, sampleCount);
      const offset = (y * width + x) * 2;
      ab[offset] = A;
      ab[offset + 1] = B;
    }
  }
  for (const value of ab) {
    if (!Number.isFinite(value) || value < 0 || value > 1.001) {
      throw new RangeError("BRDF LUT contains non-finite or out-of-range values.");
    }
  }
  return { width, height, ab, sampleCount, byteLength: ab.byteLength };
}

/** Bilinear read of the LUT; F0 is linear and is not tone-mapped here. */
export function evaluateSpecularSplitSum(lut: BrdfLut, noVInput: number, roughness: number, f0: Rgb): [number, number, number] {
  if (!lut || !Number.isSafeInteger(lut.width) || lut.width < 2 ||
      !Number.isSafeInteger(lut.height) || lut.height < 2 ||
      !(lut.ab instanceof Float32Array) || lut.ab.length !== lut.width * lut.height * 2) {
    throw new TypeError("Specular evaluation requires a valid A/B LUT.");
  }
  if (!Number.isFinite(noVInput) || noVInput < 0 || noVInput > 1 ||
      !Number.isFinite(roughness) || roughness < 0 || roughness > 1 ||
      !Array.isArray(f0) || f0.length !== 3 ||
      f0.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) {
    throw new RangeError("Specular evaluation requires NoV and roughness in [0,1], and F0 in [0,1].");
  }
  const px = Math.max(0, Math.min(lut.width - 1, noVInput * lut.width - 0.5));
  const py = Math.max(0, Math.min(lut.height - 1, roughness * (lut.height - 1)));
  const x0 = Math.floor(px), x1 = Math.min(lut.width - 1, x0 + 1);
  const y0 = Math.floor(py), y1 = Math.min(lut.height - 1, y0 + 1);
  const tx = px - x0, ty = py - y0;
  const sample = (x: number, y: number, component: number) => {
    const value = lut.ab[(y * lut.width + x) * 2 + component]!;
    if (!Number.isFinite(value) || value < 0 || value > 1.001) {
      throw new RangeError("BRDF LUT coefficient must be finite and in [0, 1.001].");
    }
    return value;
  };
  const result: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c += 1) {
    const a0 = sample(x0, y0, 0) * (1 - tx) + sample(x1, y0, 0) * tx;
    const a1 = sample(x0, y1, 0) * (1 - tx) + sample(x1, y1, 0) * tx;
    const b0 = sample(x0, y0, 1) * (1 - tx) + sample(x1, y0, 1) * tx;
    const b1 = sample(x0, y1, 1) * (1 - tx) + sample(x1, y1, 1) * tx;
    const A = a0 * (1 - ty) + a1 * ty;
    const B = b0 * (1 - ty) + b1 * ty;
    result[c] = Math.max(0, f0[c]! * A + B);
  }
  return result;
}

/** Approximate output footprint, not device allocation overhead. */
export function estimateSpecularGpuBytes(prefilter: SpecularPrefilter, lut: BrdfLut): number {
  return prefilter.byteLength + lut.byteLength;
}

/** Reject input that cannot safely be represented by the prototype's RGBA16F targets. */
export function assertHalfFloatRadianceRange(environment: LinearEnvironment): void {
  validateEnvironment(environment);
  let maximum = 0;
  for (const value of environment.rgb) maximum = Math.max(maximum, value);
  if (maximum > HALF_FLOAT_MAX) {
    throw new RangeError("Environment radiance exceeds rgba16float finite range (65504).");
  }
}

/** Used only for deterministic sample ordering in the prototype tests. */
export const SPECULAR_GOLDEN_RATIO = GOLDEN_RATIO;
