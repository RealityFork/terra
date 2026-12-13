/**
 * Bounded one-bounce diffuse transport prototype over caller-supplied surface patches.
 *
 * A patch is a centroid approximation with finite area, unit normal, diffuse
 * albedo, and outgoing linear RGB radiance. Triangles are visibility blockers
 * only. The solver estimates one exchange as L(receiver) += rho * L(source) *
 * min(1, A * cosS * cosR / (pi * distance^2)). This bounds each pairwise view
 * factor but does not guarantee energy conservation across many overlapping
 * patches. Coordinates and attributes are quantized to Float32 before either
 * CPU reference or GPU packing. Visibility ignores the first/last 1e-4 world
 * units of a segment; intersections near that boundary or triangle edges remain
 * numerically uncertain. It does not add ambient, recursive bounces, or
 * scene extraction.
 */
import { punctualRangeAttenuation } from '../../lighting/punctual-lighting.ts';

export const TERRA_PATCH_GI_MAX_PATCHES = 128;
export const TERRA_PATCH_GI_MAX_TRIANGLES = 256;
export const TERRA_PATCH_GI_MAX_RADIANCE = 1e4;
export const TERRA_PATCH_GI_PATCH_STRIDE_FLOATS = 16;
export const TERRA_PATCH_GI_TRIANGLE_STRIDE_FLOATS = 12;

export interface TerraDiffusePatch {
  readonly center: readonly [number, number, number];
  readonly area: number;
  readonly normal: readonly [number, number, number];
  readonly albedo: readonly [number, number, number];
  /** Outgoing diffuse radiance before this one-bounce solve, in linear RGB. */
  readonly radiance: readonly [number, number, number];
}

export interface TerraGiTriangle {
  readonly a: readonly [number, number, number];
  readonly b: readonly [number, number, number];
  readonly c: readonly [number, number, number];
}

export interface TerraDiffusePointLight {
  readonly position: readonly [number, number, number];
  /** Linear RGB radiant intensity in the prototype's consistent world units. */
  readonly intensity: readonly [number, number, number];
  /** Optional finite cutoff in (0.0001, 10000] after Float32 rounding. */
  readonly range?: number;
}

export class TerraPatchGiError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraPatchGiError';
  }
}

function readVector3(value: unknown, label: string, min: number, max: number): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraPatchGiError(label + ' must contain three numbers');
  }
  const result = value.map((component, index) => {
    if (typeof component !== 'number' || !Number.isFinite(component) || component < min || component > max) {
      throw new TerraPatchGiError(label + '[' + index + '] is outside the supported finite range');
    }
    return Math.fround(component);
  });
  return [result[0]!, result[1]!, result[2]!];
}

function normalized(vector: readonly [number, number, number], label: string): [number, number, number] {
  const length = Math.hypot(vector[0], vector[1], vector[2]);
  if (!Number.isFinite(length) || length < 1e-8) throw new TerraPatchGiError(label + ' must be nonzero');
  return [Math.fround(vector[0] / length), Math.fround(vector[1] / length), Math.fround(vector[2] / length)];
}

function assertDenseArray<T>(values: readonly T[], label: string): void {
  for (let index = 0; index < values.length; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(values, index)) {
      throw new TerraPatchGiError(label + '[' + index + '] must be present (sparse arrays are unsupported)');
    }
  }
}

/** Canonical range bound shared by direct rendering and patch-GI snapshots. */
export function validateTerraPointLightRange(value: number | undefined): number | undefined {
  if (value === undefined) return undefined;
  if (!Number.isFinite(value) || value <= 0 || value > 1e4 || Math.fround(value) <= Math.fround(1e-4)) {
    throw new TerraPatchGiError('point light range must be finite and in (0.0001, 10000] after Float32 rounding');
  }
  return Math.fround(value);
}

function validatePatch(patch: TerraDiffusePatch, index: number): TerraDiffusePatch {
  if (!patch || typeof patch !== 'object') throw new TerraPatchGiError('patches[' + index + '] must be an object');
  const center = readVector3(patch.center, 'patches[' + index + '].center', -1e4, 1e4);
  const normal = normalized(readVector3(patch.normal, 'patches[' + index + '].normal', -1, 1), 'patches[' + index + '].normal');
  const albedo = readVector3(patch.albedo, 'patches[' + index + '].albedo', 0, 1);
  const radiance = readVector3(patch.radiance, 'patches[' + index + '].radiance', 0, 1e4);
  const area = typeof patch.area === 'number' ? Math.fround(patch.area) : Number.NaN;
  if (!Number.isFinite(patch.area) || !Number.isFinite(area) || area <= 0 || patch.area > 1e4) {
    throw new TerraPatchGiError('patches[' + index + '].area must be finite and in (0, 10000] after Float32 rounding');
  }
  return { center, area, normal, albedo, radiance };
}

function validateTriangle(triangle: TerraGiTriangle, index: number): TerraGiTriangle {
  if (!triangle || typeof triangle !== 'object') throw new TerraPatchGiError('triangles[' + index + '] must be an object');
  const a = readVector3(triangle.a, 'triangles[' + index + '].a', -1e4, 1e4);
  const b = readVector3(triangle.b, 'triangles[' + index + '].b', -1e4, 1e4);
  const c = readVector3(triangle.c, 'triangles[' + index + '].c', -1e4, 1e4);
  const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const cross = [
    ab[1]! * ac[2]! - ab[2]! * ac[1]!,
    ab[2]! * ac[0]! - ab[0]! * ac[2]!,
    ab[0]! * ac[1]! - ab[1]! * ac[0]!,
  ];
  if (Math.hypot(cross[0]!, cross[1]!, cross[2]!) < 1e-10) {
    throw new TerraPatchGiError('triangles[' + index + '] must have nonzero area');
  }
  return { a, b, c };
}

export function validateTerraPatchGiInput(
  patches: readonly TerraDiffusePatch[],
  triangles: readonly TerraGiTriangle[],
): { readonly patches: readonly TerraDiffusePatch[]; readonly triangles: readonly TerraGiTriangle[] } {
  if (!Array.isArray(patches) || patches.length < 1 || patches.length > TERRA_PATCH_GI_MAX_PATCHES) {
    throw new TerraPatchGiError('patch count must be in [1, ' + TERRA_PATCH_GI_MAX_PATCHES + ']');
  }
  if (!Array.isArray(triangles) || triangles.length > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraPatchGiError('triangle count must be in [0, ' + TERRA_PATCH_GI_MAX_TRIANGLES + ']');
  }
  assertDenseArray(patches, 'patches');
  assertDenseArray(triangles, 'triangles');
  return {
    patches: patches.map(validatePatch),
    triangles: triangles.map(validateTriangle),
  };
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function subtract(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
}

function cross(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [
    a[1]! * b[2]! - a[2]! * b[1]!,
    a[2]! * b[0]! - a[0]! * b[2]!,
    a[0]! * b[1]! - a[1]! * b[0]!,
  ];
}

function blocksSegment(origin: readonly number[], endpoint: readonly number[], triangle: TerraGiTriangle): boolean {
  const direction = subtract(endpoint, origin);
  const edge1 = subtract(triangle.b, triangle.a);
  const edge2 = subtract(triangle.c, triangle.a);
  const p = cross(direction, edge2);
  const determinant = dot(edge1, p);
  if (Math.abs(determinant) < 1e-10) return false;
  const inverse = 1 / determinant;
  const offset = subtract(origin, triangle.a);
  const u = dot(offset, p) * inverse;
  if (u < 0 || u > 1) return false;
  const q = cross(offset, edge1);
  const v = dot(direction, q) * inverse;
  if (v < 0 || u + v > 1) return false;
  const t = dot(edge2, q) * inverse;
  const segmentLength = Math.hypot(direction[0]!, direction[1]!, direction[2]!);
  if (segmentLength <= 1e-4) return false;
  const endpointFraction = 1e-4 / segmentLength;
  return t > endpointFraction && t < 1 - endpointFraction;
}

/** Tests a finite world-space light segment against the same bounded triangle/epsilon contract used by GI visibility. */
export function isTerraGiSegmentBlocked(
  originInput: readonly [number, number, number],
  endpointInput: readonly [number, number, number],
  trianglesInput: readonly TerraGiTriangle[],
): boolean {
  const origin = readVector3(originInput, 'segment origin', -1e4, 1e4);
  const endpoint = readVector3(endpointInput, 'segment endpoint', -1e4, 1e4);
  if (!Array.isArray(trianglesInput) || trianglesInput.length > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraPatchGiError('triangle count must be in [0, ' + TERRA_PATCH_GI_MAX_TRIANGLES + ']');
  }
  assertDenseArray(trianglesInput, 'triangles');
  const triangles = trianglesInput.map(validateTriangle);
  return triangles.some((triangle) => blocksSegment(origin, endpoint, triangle));
}

function visible(
  source: TerraDiffusePatch,
  receiver: TerraDiffusePatch,
  triangles: readonly TerraGiTriangle[],
): boolean {
  const epsilon = 1e-4;
  const origin: [number, number, number] = [
    source.center[0] + source.normal[0] * epsilon,
    source.center[1] + source.normal[1] * epsilon,
    source.center[2] + source.normal[2] * epsilon,
  ];
  const endpoint: [number, number, number] = [
    receiver.center[0] + receiver.normal[0] * epsilon,
    receiver.center[1] + receiver.normal[1] * epsilon,
    receiver.center[2] + receiver.normal[2] * epsilon,
  ];
  return !triangles.some((triangle) => blocksSegment(origin, endpoint, triangle));
}
function pairContribution(
  receiver: TerraDiffusePatch,
  source: TerraDiffusePatch,
  triangles: readonly TerraGiTriangle[],
): [number, number, number] | undefined {
  const toSource = subtract(source.center, receiver.center);
  const distanceSquared = dot(toSource, toSource);
  if (distanceSquared < 1e-8) return undefined;
  const inverseDistance = 1 / Math.sqrt(distanceSquared);
  const cosineReceiver = Math.max(dot(receiver.normal, toSource) * inverseDistance, 0);
  const cosineSource = Math.max(dot(source.normal, toSource) * -inverseDistance, 0);
  if (cosineReceiver <= 0 || cosineSource <= 0 || !visible(source, receiver, triangles)) return undefined;
  const transfer = Math.min(1, source.area * cosineReceiver * cosineSource / (Math.PI * distanceSquared));
  return [
    receiver.albedo[0] * source.radiance[0] * transfer,
    receiver.albedo[1] * source.radiance[1] * transfer,
    receiver.albedo[2] * source.radiance[2] * transfer,
  ];
}


export function evaluateTerraPointLightAtPatch(
  patchInput: TerraDiffusePatch,
  lightInput: TerraDiffusePointLight,
  trianglesInput: readonly TerraGiTriangle[] = [],
): [number, number, number] {
  const patch = validatePatch(patchInput, 0);
  const range = validateTerraPointLightRange(lightInput.range);
  const lightPosition = readVector3(lightInput.position, 'light.position', -1e4, 1e4);
  const intensity = readVector3(lightInput.intensity, 'light.intensity', 0, 1e4);
  if (!Array.isArray(trianglesInput) || trianglesInput.length > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraPatchGiError('triangle count must be in [0, ' + TERRA_PATCH_GI_MAX_TRIANGLES + ']');
  }
  assertDenseArray(trianglesInput, 'triangles');
  const triangles = trianglesInput.map(validateTriangle);
  const toLight = subtract(lightPosition, patch.center);
  const distanceSquared = dot(toLight, toLight);
  if (distanceSquared < 1e-8) return [0, 0, 0];
  const inverseDistance = 1 / Math.sqrt(distanceSquared);
  const cosine = Math.max(dot(patch.normal, toLight) * inverseDistance, 0);
  if (cosine <= 0) return [0, 0, 0];
  const origin = [
    patch.center[0] + patch.normal[0] * 1e-4,
    patch.center[1] + patch.normal[1] * 1e-4,
    patch.center[2] + patch.normal[2] * 1e-4,
  ];
  if (triangles.some((triangle) => blocksSegment(origin, lightPosition, triangle))) return [0, 0, 0];
  const scale = range === undefined
    ? cosine / (Math.PI * distanceSquared)
    : cosine * punctualRangeAttenuation(Math.sqrt(distanceSquared), range) / Math.PI;
  const radiance = [
    Math.fround(patch.albedo[0] * intensity[0] * scale),
    Math.fround(patch.albedo[1] * intensity[1] * scale),
    Math.fround(patch.albedo[2] * intensity[2] * scale),
  ] as [number, number, number];
  for (let channel = 0; channel < radiance.length; channel += 1) {
    if (!Number.isFinite(radiance[channel]) || radiance[channel]! > TERRA_PATCH_GI_MAX_RADIANCE) {
      throw new TerraPatchGiError(
        'direct point-light radiance[' + channel + '] exceeds the supported finite range [0, ' +
        TERRA_PATCH_GI_MAX_RADIANCE + ']',
      );
    }
  }
  return radiance;
}

export function solveTerraDiffusePatchGiCpu(
  patchesInput: readonly TerraDiffusePatch[],
  trianglesInput: readonly TerraGiTriangle[] = [],
): Float32Array {
  const { patches, triangles } = validateTerraPatchGiInput(patchesInput, trianglesInput);
  const output = new Float32Array(patches.length * 3);
  for (let receiverIndex = 0; receiverIndex < patches.length; receiverIndex += 1) {
    const receiver = patches[receiverIndex]!;
    let red = 0, green = 0, blue = 0;
    for (let sourceIndex = 0; sourceIndex < patches.length; sourceIndex += 1) {
      if (sourceIndex === receiverIndex) continue;
      const contribution = pairContribution(receiver, patches[sourceIndex]!, triangles);
      if (!contribution) continue;
      red += contribution[0];
      green += contribution[1];
      blue += contribution[2];
    }
    const offset = receiverIndex * 3;
    output[offset] = red;
    output[offset + 1] = green;
    output[offset + 2] = blue;
  }
  return output;
}

export const TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER = 64;
export const TERRA_PATCH_GI_MAX_TOTAL_SAMPLES = 8192;

export interface TerraDiffusePatchGiSampledResult {
  readonly radiance: Float32Array;
  /** Approximate standard error per output RGB component; null for one sample. */
  readonly standardError: Float32Array | null;
  readonly samplesPerReceiver: number;
  readonly seed: number;
}

export interface TerraDiffusePatchGiSamplingOptions {
  readonly samplesPerReceiver: number;
  readonly seed: number;
}

function createSplitMix32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x9e3779b9) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 16), 0x21f0aaad);
    value = Math.imul(value ^ (value >>> 15), 0x735a2d97);
    return (value ^ (value >>> 15)) >>> 0;
  };
}

function sampleBoundedIndex(nextUint32: () => number, bound: number): number {
  const range = 0x1_0000_0000;
  const limit = range - (range % bound);
  let value: number;
  do { value = nextUint32(); } while (value >= limit);
  return value % bound;
}

/**
 * Uniform-with-replacement Monte Carlo estimate of the existing full source sum.
 * Each receiver samples k of its N-1 other patches and scales the sample mean by
 * N-1; therefore the estimator is unbiased under uniform draws. Seed is a
 * deterministic 32-bit SplitMix sequence; varying the seed per frame changes
 * the sample set. Correlation can change temporal variance, but does not change
 * the estimator's expected value when each draw is uniform; fixed seeds remain
 * deterministic and do not guarantee convergence for any one sequence. The
 * reported standard error is the usual independent-draw estimate and is
 * diagnostic, not a confidence guarantee for correlated frames. A matching
 * bounded GPU variant uses the same estimator and caps but a separate
 * deterministic hash sequence, so individual CPU/GPU samples need not match.
 * Hard caps: 64 samples per receiver and 8192 total samples per solve. N=1
 * correctly has no source choices and returns zero.
 */
export function solveTerraDiffusePatchGiCpuSampled(
  patchesInput: readonly TerraDiffusePatch[],
  options: TerraDiffusePatchGiSamplingOptions,
  trianglesInput: readonly TerraGiTriangle[] = [],
): TerraDiffusePatchGiSampledResult {
  const { patches, triangles } = validateTerraPatchGiInput(patchesInput, trianglesInput);
  const samplesPerReceiver = options?.samplesPerReceiver;
  const seed = options?.seed;
  if (!Number.isSafeInteger(samplesPerReceiver) || samplesPerReceiver < 1 ||
      samplesPerReceiver > TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER) {
    throw new TerraPatchGiError(
      'samplesPerReceiver must be in [1, ' + TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER + ']',
    );
  }
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new TerraPatchGiError('seed must be an unsigned 32-bit integer');
  }
  const totalSamples = patches.length > 1 ? patches.length * samplesPerReceiver : 0;
  if (totalSamples > TERRA_PATCH_GI_MAX_TOTAL_SAMPLES) {
    throw new TerraPatchGiError('sample count exceeds total budget ' + TERRA_PATCH_GI_MAX_TOTAL_SAMPLES);
  }
  const radiance = new Float32Array(patches.length * 3);
  const standardError = samplesPerReceiver > 1 ? new Float32Array(patches.length * 3) : null;
  if (patches.length < 2) return { radiance, standardError, samplesPerReceiver: 0, seed };
  const nextUint32 = createSplitMix32(seed);
  const sourceChoiceCount = patches.length - 1;
  for (let receiverIndex = 0; receiverIndex < patches.length; receiverIndex += 1) {
    const receiver = patches[receiverIndex]!;
    const sums = [0, 0, 0];
    const squares = [0, 0, 0];
    for (let sample = 0; sample < samplesPerReceiver; sample += 1) {
      const choice = sampleBoundedIndex(nextUint32, sourceChoiceCount);
      const sourceIndex = choice >= receiverIndex ? choice + 1 : choice;
      const contribution = pairContribution(receiver, patches[sourceIndex]!, triangles);
      if (!contribution) continue;
      for (let channel = 0; channel < 3; channel += 1) {
        const value = contribution[channel]!;
        sums[channel]! += value;
        squares[channel]! += value * value;
      }
    }
    for (let channel = 0; channel < 3; channel += 1) {
      const offset = receiverIndex * 3 + channel;
      radiance[offset] = (sums[channel]! / samplesPerReceiver) * sourceChoiceCount;
      if (standardError) {
        const centeredSum = Math.max(0, squares[channel]! - sums[channel]! * sums[channel]! / samplesPerReceiver);
        const sampleVariance = centeredSum / (samplesPerReceiver - 1);
        standardError[offset] = sourceChoiceCount * Math.sqrt(sampleVariance / samplesPerReceiver);
      }
    }
  }
  return { radiance, standardError, samplesPerReceiver, seed };
}

export function packTerraPatchGiPatches(patchesInput: readonly TerraDiffusePatch[]): Float32Array {
  const { patches } = validateTerraPatchGiInput(patchesInput, []);
  const packed = new Float32Array(patches.length * TERRA_PATCH_GI_PATCH_STRIDE_FLOATS);
  patches.forEach((patch, index) => {
    const offset = index * TERRA_PATCH_GI_PATCH_STRIDE_FLOATS;
    packed.set([patch.center[0], patch.center[1], patch.center[2], patch.area], offset);
    packed.set([patch.normal[0], patch.normal[1], patch.normal[2], 0], offset + 4);
    packed.set([patch.albedo[0], patch.albedo[1], patch.albedo[2], 0], offset + 8);
    packed.set([patch.radiance[0], patch.radiance[1], patch.radiance[2], 0], offset + 12);
  });
  return packed;
}

export function packTerraPatchGiTriangles(trianglesInput: readonly TerraGiTriangle[]): Float32Array {
  const { triangles } = validateTerraPatchGiInput([
    { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [0, 0, 0], radiance: [0, 0, 0] },
  ], trianglesInput);
  const packed = new Float32Array(Math.max(1, triangles.length) * TERRA_PATCH_GI_TRIANGLE_STRIDE_FLOATS);
  triangles.forEach((triangle, index) => {
    const offset = index * TERRA_PATCH_GI_TRIANGLE_STRIDE_FLOATS;
    packed.set([triangle.a[0], triangle.a[1], triangle.a[2], 0], offset);
    packed.set([triangle.b[0], triangle.b[1], triangle.b[2], 0], offset + 4);
    packed.set([triangle.c[0], triangle.c[1], triangle.c[2], 0], offset + 8);
  });
  return packed;
}

export const TERRA_PATCH_DIFFUSE_GI_WGSL = /* wgsl */ `
struct Patch {
  centerArea: vec4<f32>,
  normal: vec4<f32>,
  albedo: vec4<f32>,
  radiance: vec4<f32>,
}
struct Triangle {
  a: vec4<f32>,
  b: vec4<f32>,
  c: vec4<f32>,
}
struct Params {
  patchCount: u32,
  triangleCount: u32,
  padding0: u32,
  padding1: u32,
}
// Host contract: runtime storage-array lengths must be >= patchCount for patches,
// >= triangleCount for triangles, and >= patchCount for outputRadiance. Counts alone
// cannot prove bound-buffer capacities in WGSL, so callers must bind matching buffers.
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(2) var<storage, read_write> outputRadiance: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;

const PI: f32 = 3.14159265358979323846;
const RAY_ORIGIN_EPSILON: f32 = 1e-4;

fn dot3(a: vec3<f32>, b: vec3<f32>) -> f32 { return dot(a, b); }
fn cross3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> { return cross(a, b); }

fn blocked(origin: vec3<f32>, endpoint: vec3<f32>, tri: Triangle) -> bool {
  let direction = endpoint - origin;
  let edge1 = tri.b.xyz - tri.a.xyz;
  let edge2 = tri.c.xyz - tri.a.xyz;
  let p = cross3(direction, edge2);
  let determinant = dot3(edge1, p);
  if (abs(determinant) < 1e-10) { return false; }
  let inverse = 1.0 / determinant;
  let offset = origin - tri.a.xyz;
  let u = dot3(offset, p) * inverse;
  if (u < 0.0 || u > 1.0) { return false; }
  let q = cross3(offset, edge1);
  let v = dot3(direction, q) * inverse;
  if (v < 0.0 || u + v > 1.0) { return false; }
  let t = dot3(edge2, q) * inverse;
  let segmentLength = length(direction);
  if (segmentLength <= RAY_ORIGIN_EPSILON) { return false; }
  let endpointFraction = RAY_ORIGIN_EPSILON / segmentLength;
  return t > endpointFraction && t < 1.0 - endpointFraction;
}

fn segmentVisible(origin: vec3<f32>, endpoint: vec3<f32>) -> bool {
  for (var index = 0u; index < params.triangleCount; index += 1u) {
    if (blocked(origin, endpoint, triangles[index])) { return false; }
  }
  return true;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let receiverIndex = globalId.x;
  if (receiverIndex >= params.patchCount) { return; }
  let receiver = patches[receiverIndex];
  var result = vec3<f32>(0.0);
  for (var sourceIndex = 0u; sourceIndex < params.patchCount; sourceIndex += 1u) {
    if (sourceIndex == receiverIndex) { continue; }
    let source = patches[sourceIndex];
    let toSource = source.centerArea.xyz - receiver.centerArea.xyz;
    let distanceSquared = dot(toSource, toSource);
    if (distanceSquared < 1e-8) { continue; }
    let inverseDistance = inverseSqrt(distanceSquared);
    let cosineReceiver = max(dot(receiver.normal.xyz, toSource) * inverseDistance, 0.0);
    let cosineSource = max(dot(source.normal.xyz, toSource) * -inverseDistance, 0.0);
    if (cosineReceiver <= 0.0 || cosineSource <= 0.0) { continue; }
    let origin = source.centerArea.xyz + source.normal.xyz * RAY_ORIGIN_EPSILON;
    let endpoint = receiver.centerArea.xyz + receiver.normal.xyz * RAY_ORIGIN_EPSILON;
    if (!segmentVisible(origin, endpoint)) { continue; }
    let transfer = min(1.0, source.centerArea.w * cosineReceiver * cosineSource / (PI * distanceSquared));
    result += receiver.albedo.xyz * source.radiance.xyz * transfer;
  }
  outputRadiance[receiverIndex] = vec4<f32>(result, 1.0);
}
`;
