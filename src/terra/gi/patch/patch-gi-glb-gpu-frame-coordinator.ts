/**
 * Single-encoder GPU coordinator for bounded GLB patch GI.
 *
 * CPU scene extraction creates one immutable Float32 snapshot. One GPU command
 * encoder then records one-bounce solve, temporal accumulation, blocker-aware
 * spatial filtering, and surface interpolation in queue order, followed by one
 * submit. It performs no per-frame readback. The returned output buffer is
 * overwritten by the next submitted frame; submit downstream consumers before
 * requesting another frame.
 *
 * This is an experimental one-bounce diffuse approximation. It adds no
 * ambient fallback, recursive bounces, material/UV reconstruction, or
 * denoising guarantee. Scene extraction/packing runs on the caller thread.
 * Capacities are limited to 128 patches, 256 blockers, 128 surface samples
 * and eight direct point/directional/spot lights; sampled solve work is capped at
 * 8192 pairs. GI working GPU buffers are capped at 128 KiB; opt-in timestamp
 * diagnostics add at most four 128-byte readback slots (512 bytes of buffer
 * storage, plus query-set objects). Transient CPU snapshot arrays are additional
 * bounded data.
 */
import {
  TERRA_PATCH_DIFFUSE_GI_WGSL,
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER,
  TERRA_PATCH_GI_MAX_TOTAL_SAMPLES,
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  validateTerraPointLightRange,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';
import { TERRA_PATCH_DIFFUSE_GI_SAMPLED_WGSL } from './patch-diffuse-gi-sampled-wgsl.ts';
import { TERRA_PATCH_DIFFUSE_GI_SPATIAL_FILTER_WGSL } from './patch-diffuse-gi-spatial-filter-wgsl.ts';
import { TERRA_PATCH_DIFFUSE_GI_INTERPOLATION_WGSL } from './patch-diffuse-gi-interpolation-wgsl.ts';
import {
  TERRA_PATCH_GI_MAX_SURFACE_SAMPLES,
  validateTerraPatchGiSurfaceInterpolationInput,
  type TerraPatchGiSurfaceSample,
  type TerraPatchGiInterpolationOptions,
} from './patch-diffuse-gi-interpolation.ts';
import {
  TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE,
  type TerraPatchGiSpatialFilterOptions,
} from './patch-diffuse-gi-spatial-filter.ts';
import {
  areTerraPatchGiTemporalSignaturesEqual,
  createTerraPatchGiTemporalSignature,
} from './patch-gi-temporal.ts';
import {
  prepareViewerPatchGiScene,
  VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS,
  type ViewerPatchGiDirectLight,
} from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import { snapshotTerraPatchGiSpotLight } from './patch-gi-punctual-source.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import {
  createTerraPatchGiGpuDiagnostics,
  type TerraPatchGiGpuDiagnostics,
  type TerraPatchGiGpuDiagnosticsFrameStatus,
  type TerraPatchGiGpuDiagnosticsOptions,
  type TerraPatchGiGpuDiagnosticsPollResult,
  type TerraPatchGiGpuDiagnosticsReservation,
} from './patch-gi-gpu-diagnostics.ts';

const WORKGROUP_SIZE = 64;
const PATCH_BYTES = 64;
const TRIANGLE_BYTES = 48;
const VEC4_BYTES = 16;
const RECORD_BYTES = 64;
const SOLVER_PARAMS_BYTES = 16;
const TEMPORAL_PARAMS_BYTES = 16;
const SPATIAL_PARAMS_BYTES = 16;
const INTERPOLATION_PARAMS_BYTES = 32;
export const TERRA_PATCH_GI_GL_GPU_FRAME_MAX_OWNED_BYTES = 128 * 1024;

export interface TerraPatchGiGlbGpuFrameCoordinatorOptions {
  readonly patchCapacity?: number;
  readonly blockerCapacity?: number;
  readonly surfaceSampleCapacity?: number;
  readonly samplesPerReceiver?: number;
  readonly seed?: number;
  readonly historyWeight?: number;
  readonly spatialFilter: TerraPatchGiSpatialFilterOptions;
  readonly surfaceInterpolation: TerraPatchGiInterpolationOptions;
  readonly maxOwnedBytes?: number;
  /**
   * Opt-in four-pass timestamps. This fixed asynchronous ring adds at most
   * 512 bytes of buffers (four slots × 128 bytes), outside maxOwnedBytes.
   */
  readonly diagnostics?: TerraPatchGiGpuDiagnosticsOptions;
}

export interface TerraPatchGiGlbGpuFrame {
  readonly frameIndex: number;
  readonly sceneIndex: number | null;
  /** Immutable source snapshot used for this frame and its temporal signature. */
  readonly directLights: readonly ViewerPatchGiDirectLight[];
  readonly patchCount: number;
  readonly blockerCount: number;
  readonly surfaceSampleCount: number;
  readonly usedTemporalHistory: boolean;
  readonly sampling: 'full' | 'uniform-sampled';
  readonly samplesPerReceiver: number;
  readonly seed: number | null;
  /** Owned output. Valid in queue order until the next submitFrame() overwrites it. */
  readonly surfaceRadianceBuffer: GPUBuffer;
  /** Pending/unavailable/dropped reservation state; use pollDiagnostics() for async results. */
  readonly diagnostics?: TerraPatchGiGpuDiagnosticsFrameStatus;
}

export interface TerraPatchGiGlbGpuFrameCoordinator {
  submitFrame(
    selectedScene: StaticSceneGLB,
    surfaceSamples: readonly TerraPatchGiSurfaceSample[],
    frameOptions?: {
      readonly directLight?: ViewerPatchGiDirectLight;
      readonly directLights?: readonly ViewerPatchGiDirectLight[];
      readonly seed?: number;
    },
  ): Promise<TerraPatchGiGlbGpuFrame>;
  invalidate(): void;
  dispose(): Promise<void>;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  /** True only after an asynchronous GPU frame write/encode/submit failure. */
  readonly faulted: boolean;
  /** GI working buffers only; excludes the separately bounded diagnostics ring. */
  readonly ownedBytes: number;
  /** Nonblocking readout of completed diagnostic results; empty while GPU readback is pending. */
  pollDiagnostics(): readonly TerraPatchGiGpuDiagnosticsPollResult[];
}

export class TerraPatchGiGlbGpuFrameCoordinatorError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiGlbGpuFrameCoordinatorError';
  }
}

export interface TerraPatchGiGlbGpuFrameLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
}

export interface TerraPatchGiGlbGpuFrameCapacity {
  readonly patchCapacity: number;
  readonly blockerCapacity: number;
  readonly surfaceSampleCapacity: number;
  readonly patchBytes: number;
  readonly blockerBytes: number;
  readonly recordsBytes: number;
  readonly patchRadianceBytes: number;
  readonly surfaceRadianceBytes: number;
  readonly ownedBytes: number;
  readonly workgroupsX: number;
}

export function validateTerraPatchGiGlbGpuFrameCapacity(
  options: TerraPatchGiGlbGpuFrameCoordinatorOptions,
  limits?: TerraPatchGiGlbGpuFrameLimits,
): TerraPatchGiGlbGpuFrameCapacity {
  const patchCapacity = options.patchCapacity ?? TERRA_PATCH_GI_MAX_PATCHES;
  const blockerCapacity = options.blockerCapacity ?? TERRA_PATCH_GI_MAX_TRIANGLES;
  const surfaceSampleCapacity = options.surfaceSampleCapacity ?? TERRA_PATCH_GI_MAX_SURFACE_SAMPLES;
  if (!Number.isSafeInteger(patchCapacity) || patchCapacity < 1 || patchCapacity > TERRA_PATCH_GI_MAX_PATCHES) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('patchCapacity must be in [1, ' + TERRA_PATCH_GI_MAX_PATCHES + ']');
  }
  if (!Number.isSafeInteger(blockerCapacity) || blockerCapacity < 0 || blockerCapacity > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('blockerCapacity must be in [0, ' + TERRA_PATCH_GI_MAX_TRIANGLES + ']');
  }
  if (!Number.isSafeInteger(surfaceSampleCapacity) || surfaceSampleCapacity < 1 ||
      surfaceSampleCapacity > TERRA_PATCH_GI_MAX_SURFACE_SAMPLES) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError(
      'surfaceSampleCapacity must be in [1, ' + TERRA_PATCH_GI_MAX_SURFACE_SAMPLES + ']',
    );
  }
  const samplesPerReceiver = options.samplesPerReceiver ?? 0;
  if (!Number.isSafeInteger(samplesPerReceiver) || samplesPerReceiver < 0 ||
      samplesPerReceiver > TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER ||
      (samplesPerReceiver > 0 && patchCapacity * samplesPerReceiver > TERRA_PATCH_GI_MAX_TOTAL_SAMPLES)) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('sampled work exceeds the fixed per-frame sample budget');
  }
  const historyWeight = options.historyWeight ?? 0.6;
  if (!Number.isFinite(historyWeight) || historyWeight < 0 || historyWeight > 0.98) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('historyWeight must be finite and in [0, 0.98]');
  }
  const spatialRadius = Math.fround(options.spatialFilter?.radius);
  if (!Number.isFinite(spatialRadius) || spatialRadius <= 0 || spatialRadius > 1e4) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('spatialFilter.radius must be finite and in (0, 10000]');
  }
  const spatialNormalDot = Math.fround(options.spatialFilter?.minNormalDot ?? 0.85);
  if (!Number.isFinite(spatialNormalDot) || spatialNormalDot < -1 || spatialNormalDot >= 1) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('spatialFilter.minNormalDot must be in [-1, 1) after Float32 rounding');
  }
  const patchBytes = patchCapacity * PATCH_BYTES;
  const blockerBytes = Math.max(1, blockerCapacity) * TRIANGLE_BYTES;
  const recordsBytes = (patchCapacity + surfaceSampleCapacity) * RECORD_BYTES;
  const patchRadianceBytes = patchCapacity * VEC4_BYTES;
  const surfaceRadianceBytes = surfaceSampleCapacity * VEC4_BYTES;
  // Input scene buffers, solver output, temporal history+output, spatial output,
  // combined sample+patch records, surface output and four parameter blocks.
  const ownedBytes = patchBytes + blockerBytes + patchRadianceBytes * 4 +
    recordsBytes + surfaceRadianceBytes +
    SOLVER_PARAMS_BYTES + TEMPORAL_PARAMS_BYTES + SPATIAL_PARAMS_BYTES + INTERPOLATION_PARAMS_BYTES;
  const maxOwnedBytes = options.maxOwnedBytes ?? TERRA_PATCH_GI_GL_GPU_FRAME_MAX_OWNED_BYTES;
  if (!Number.isSafeInteger(maxOwnedBytes) || maxOwnedBytes < 1 ||
      maxOwnedBytes > TERRA_PATCH_GI_GL_GPU_FRAME_MAX_OWNED_BYTES || ownedBytes > maxOwnedBytes) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError(
      'coordinator requires ' + ownedBytes + ' owned bytes, exceeding maxOwnedBytes ' + maxOwnedBytes,
    );
  }
  const workgroupsX = Math.ceil(Math.max(patchCapacity, surfaceSampleCapacity) / WORKGROUP_SIZE);
  if (limits) {
    const storageBindings = [
      patchBytes, blockerBytes, patchRadianceBytes, recordsBytes, surfaceRadianceBytes,
    ];
    if (storageBindings.some(size => size > limits.maxBufferSize)) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('a GI storage buffer exceeds device maxBufferSize');
    }
    if (storageBindings.some(size => size > limits.maxStorageBufferBindingSize)) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('a GI storage binding exceeds maxStorageBufferBindingSize');
    }
    const uniformSizes = [
      SOLVER_PARAMS_BYTES, TEMPORAL_PARAMS_BYTES, SPATIAL_PARAMS_BYTES, INTERPOLATION_PARAMS_BYTES,
    ];
    if (uniformSizes.some(size => size > limits.maxBufferSize || size > limits.maxUniformBufferBindingSize)) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('a GI uniform buffer exceeds device limits');
    }
    if (limits.maxStorageBuffersPerShaderStage < 4) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('GI coordinator requires at least four storage buffers per compute stage');
    }
    if (workgroupsX > limits.maxComputeWorkgroupsPerDimension) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('GI dispatch exceeds maxComputeWorkgroupsPerDimension');
    }
  }
  return {
    patchCapacity, blockerCapacity, surfaceSampleCapacity, patchBytes, blockerBytes, recordsBytes,
    patchRadianceBytes, surfaceRadianceBytes, ownedBytes, workgroupsX,
  };
}

const TEMPORAL_WGSL = /* wgsl */ `
struct Params { count: u32, historyValid: u32, weight: f32, pad: u32, }
@group(0) @binding(0) var<storage, read> currentValues: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> historyValues: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= params.count) { return; }
  let current = currentValues[i];
  var result = current;
  if (params.historyValid != 0u) {
    let previous = historyValues[i];
    result = vec4<f32>(mix(current.rgb, previous.rgb, params.weight), 1.0);
  } else {
    result.w = 1.0;
  }
  outputValues[i] = result;
  historyValues[i] = result;
}
`;

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error && typeof error === 'object' && 'message' in error) return String((error as { message: unknown }).message);
  return String(error);
}

function ownedBytesOf(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

function destroyAll(buffers: GPUBuffer[]): void {
  // Consume the ownership list so loss, rollback, and later dispose cannot
  // destroy the same device-bound buffer twice.
  while (buffers.length > 0) {
    const buffer = buffers.pop()!;
    try { buffer.destroy(); } catch { /* best effort after rollback/loss */ }
  }
}

async function scoped<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
  let validation = false;
  let oom = false;
  let value!: T;
  let syncError: unknown;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    validation = true;
    device.pushErrorScope('out-of-memory');
    oom = true;
    value = operation();
  } catch (error) {
    syncError = error;
  }
  const pending: Promise<GPUError | null>[] = [];
  if (oom) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  if (validation) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  for (const settled of await Promise.allSettled(pending)) {
    if (settled.status === 'rejected') errors.push(settled.reason);
    else if (settled.value) errors.push(settled.value);
  }
  if (syncError !== undefined || errors.length) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError(
      label + ' failed' + (errors.length ? ': ' + errors.map(errorText).join('; ') : ''),
      { cause: syncError ?? errors[0] },
    );
  }
  return value;
}

function snapshotLight(light: ViewerPatchGiDirectLight | undefined): ViewerPatchGiDirectLight | undefined {
  if (light === undefined) return undefined;
  if (!light || typeof light !== 'object') {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('directLight must be a point or directional record');
  }
  if (light.kind === 'point') {
    let range: number | undefined;
    try { range = validateTerraPointLightRange(light.light?.range); }
    catch (error) { throw new TerraPatchGiGlbGpuFrameCoordinatorError(error instanceof Error ? error.message : String(error)); }
    const position = light.light?.position;
    const intensity = light.light?.intensity;
    if (!Array.isArray(position) || position.length !== 3 || !Array.isArray(intensity) || intensity.length !== 3) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('point light vectors must be vec3');
    }
    const p = position.map(value => Math.fround(value));
    const i = intensity.map(value => Math.fround(value));
    if (![...p, ...i].every(Number.isFinite) || p.some(value => Math.abs(value) > 1e4) ||
        i.some(value => value < 0 || value > 1e4)) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('point light is outside finite supported bounds');
    }
    return { kind: 'point', light: { position: p as [number, number, number], intensity: i as [number, number, number],
      ...(range === undefined ? {} : { range }) } };
  }
  if (light.kind === 'directional') {
    const direction = light.light.directionToLight.map(value => Math.fround(value));
    const irradiance = light.light.irradiance.map(value => Math.fround(value));
    if (direction.length !== 3 || irradiance.length !== 3 ||
        ![...direction, ...irradiance].every(Number.isFinite)) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('directional light vectors must be finite vec3 values');
    }
    return { kind: 'directional', light: {
      directionToLight: direction as [number, number, number],
      irradiance: irradiance as [number, number, number],
    } };
  }
  if (light.kind === 'spot') {
    try {
      return { kind: 'spot', light: snapshotTerraPatchGiSpotLight(light.light) };
    } catch (error) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError(
        'spot light is invalid: ' + errorText(error),
        { cause: error },
      );
    }
  }
  throw new TerraPatchGiGlbGpuFrameCoordinatorError('directLight.kind must be point, directional, or spot');
}

function snapshotLights(
  legacy: ViewerPatchGiDirectLight | undefined,
  list: readonly ViewerPatchGiDirectLight[] | undefined,
): readonly ViewerPatchGiDirectLight[] {
  if (legacy !== undefined && list !== undefined) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('provide directLight or directLights, not both');
  }
  const input = list === undefined ? (legacy === undefined ? [] : [legacy]) : list;
  if (!Array.isArray(input) || input.length > VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('directLights must contain at most ' + VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS + ' sources');
  }
  const result: ViewerPatchGiDirectLight[] = [];
  for (let index = 0; index < input.length; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(input, index)) {
      throw new TerraPatchGiGlbGpuFrameCoordinatorError('directLights must be dense');
    }
    result.push(snapshotLight(input[index])!);
  }
  return Object.freeze(result);
}

function sourceValues(lights: readonly ViewerPatchGiDirectLight[], options: TerraPatchGiGlbGpuFrameCoordinatorOptions): number[] {
  const values = [options.samplesPerReceiver ?? 0, lights.length];
  for (const light of lights) {
    if (light.kind === 'point') values.push(1, ...light.light.position, ...light.light.intensity, light.light.range ?? 0);
    else if (light.kind === 'directional') values.push(2, ...light.light.directionToLight, ...light.light.irradiance);
    else values.push(
      3, ...light.light.position, ...light.light.emissionDirection, ...light.light.color,
      light.light.intensity, light.light.range ?? 0,
      light.light.innerConeAngle, light.light.outerConeAngle,
    );
  }
  return values;
}

function makeRecords(
  samples: readonly TerraPatchGiSurfaceSample[],
  patches: readonly TerraDiffusePatch[],
): Float32Array {
  const records = new Float32Array((samples.length + patches.length) * 16);
  let offset = 0;
  const put = (center: readonly number[], normal: readonly number[], area: number, albedo?: readonly number[]) => {
    records[offset] = Math.fround(center[0]!);
    records[offset + 1] = Math.fround(center[1]!);
    records[offset + 2] = Math.fround(center[2]!);
    records[offset + 3] = Math.fround(area);
    records[offset + 4] = Math.fround(normal[0]!);
    records[offset + 5] = Math.fround(normal[1]!);
    records[offset + 6] = Math.fround(normal[2]!);
    records[offset + 7] = 0;
    if (albedo) {
      records[offset + 8] = Math.fround(albedo[0]!);
      records[offset + 9] = Math.fround(albedo[1]!);
      records[offset + 10] = Math.fround(albedo[2]!);
    }
    offset += 16;
  };
  for (const sample of samples) put(sample.position, sample.normal, 0);
  for (const patch of patches) put(patch.center, patch.normal, patch.area, patch.albedo);
  return records;
}

export async function createTerraPatchGiGlbGpuFrameCoordinator(
  device: GPUDevice,
  options: TerraPatchGiGlbGpuFrameCoordinatorOptions,
): Promise<TerraPatchGiGlbGpuFrameCoordinator> {
  if (!device || !device.limits || !options) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('device and coordinator options are required');
  }
  const samplesPerReceiver = options.samplesPerReceiver ?? 0;
  const seed = options.seed ?? 0x5eed1234;
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('seed must be an unsigned 32-bit integer');
  }
  const historyWeight = options.historyWeight ?? 0.6;
  const spatialRadius = Math.fround(options.spatialFilter?.radius);
  const spatialNormalDot = Math.fround(options.spatialFilter?.minNormalDot ?? 0.85);
  if (!Number.isFinite(spatialRadius) || spatialRadius <= 0 || spatialRadius > 1e4 ||
      !Number.isFinite(spatialNormalDot) || spatialNormalDot < -1 || spatialNormalDot >= 1) {
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('spatial filter options are outside supported Float32 ranges');
  }
  const checkedOptions = Object.freeze({
    ...options,
    patchCapacity: options.patchCapacity ?? TERRA_PATCH_GI_MAX_PATCHES,
    blockerCapacity: options.blockerCapacity ?? TERRA_PATCH_GI_MAX_TRIANGLES,
    surfaceSampleCapacity: options.surfaceSampleCapacity ?? TERRA_PATCH_GI_MAX_SURFACE_SAMPLES,
    samplesPerReceiver,
    seed,
    historyWeight,
    spatialFilter: Object.freeze({
      ...options.spatialFilter, radius: spatialRadius, minNormalDot: spatialNormalDot,
    }),
    surfaceInterpolation: Object.freeze({ ...options.surfaceInterpolation }),
  });
  const capacity = validateTerraPatchGiGlbGpuFrameCapacity(checkedOptions, {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  });
  const owned: GPUBuffer[] = [];
  let lost = false;
  let lossReason = '';
  let disposed = false;
  let faulted = false;
  let diagnostics: TerraPatchGiGpuDiagnostics | undefined;
  let historySignature: Float32Array | undefined;
  let historyEpoch = 0;
  let nextFrameIndex = 0;
  let tail: Promise<void> = Promise.resolve();
  void device.lost.then(info => {
    lost = true;
    lossReason = info.message || 'device lost';
    historySignature = undefined;
    historyEpoch += 1;
    diagnostics?.dispose();
    destroyAll(owned);
  });

  const createBuffer = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
    const buffer = device.createBuffer({ label, size, usage });
    owned.push(buffer);
    return buffer;
  };
  let resources: {
    patches: GPUBuffer; blockers: GPUBuffer; solverOutput: GPUBuffer;
    history: GPUBuffer; temporalOutput: GPUBuffer; spatialOutput: GPUBuffer;
    records: GPUBuffer; surfaceOutput: GPUBuffer;
    solverParams: GPUBuffer; temporalParams: GPUBuffer; spatialParams: GPUBuffer; interpolationParams: GPUBuffer;
    solverPipeline: GPUComputePipeline; sampledPipeline: GPUComputePipeline; temporalPipeline: GPUComputePipeline;
    spatialPipeline: GPUComputePipeline; interpolationPipeline: GPUComputePipeline;
    solverGroup: GPUBindGroup; sampledGroup: GPUBindGroup; temporalGroup: GPUBindGroup;
    spatialGroup: GPUBindGroup; interpolationGroup: GPUBindGroup;
  };
  try {
    const modules = await scoped(device, 'GI coordinator buffer and shader allocation', () => {
      const patches = createBuffer('Terra GI frame patches', capacity.patchBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const blockers = createBuffer('Terra GI frame blockers', capacity.blockerBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const solverOutput = createBuffer('Terra GI current solve', capacity.patchRadianceBytes, GPUBufferUsage.STORAGE);
      const history = createBuffer('Terra GI temporal history', capacity.patchRadianceBytes, GPUBufferUsage.STORAGE);
      const temporalOutput = createBuffer('Terra GI temporal output', capacity.patchRadianceBytes, GPUBufferUsage.STORAGE);
      const spatialOutput = createBuffer('Terra GI spatial output', capacity.patchRadianceBytes, GPUBufferUsage.STORAGE);
      const records = createBuffer('Terra GI sample and patch records', capacity.recordsBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const surfaceOutput = createBuffer('Terra GI surface output', capacity.surfaceRadianceBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const solverParams = createBuffer('Terra GI solver params', SOLVER_PARAMS_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const temporalParams = createBuffer('Terra GI temporal params', TEMPORAL_PARAMS_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const spatialParams = createBuffer('Terra GI spatial params', SPATIAL_PARAMS_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const interpolationParams = createBuffer('Terra GI interpolation params', INTERPOLATION_PARAMS_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const solver = device.createShaderModule({ label: 'Terra GI full solver', code: TERRA_PATCH_DIFFUSE_GI_WGSL });
      const sampled = device.createShaderModule({ label: 'Terra GI sampled solver', code: TERRA_PATCH_DIFFUSE_GI_SAMPLED_WGSL });
      const temporal = device.createShaderModule({ label: 'Terra GI temporal pass', code: TEMPORAL_WGSL });
      const spatial = device.createShaderModule({ label: 'Terra GI spatial pass', code: TERRA_PATCH_DIFFUSE_GI_SPATIAL_FILTER_WGSL });
      const interpolation = device.createShaderModule({ label: 'Terra GI surface interpolation', code: TERRA_PATCH_DIFFUSE_GI_INTERPOLATION_WGSL });
      return { patches, blockers, solverOutput, history, temporalOutput, spatialOutput, records, surfaceOutput,
        solverParams, temporalParams, spatialParams, interpolationParams, solver, sampled, temporal, spatial, interpolation };
    });
    const shaderModules: readonly [string, GPUShaderModule][] = [
      ['solver', modules.solver],
      ['sampled', modules.sampled],
      ['temporal', modules.temporal],
      ['spatial', modules.spatial],
      ['interpolation', modules.interpolation],
    ];
    for (const [name, module] of shaderModules) {
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((message) => message.type === 'error');
      if (errors.length) throw new TerraPatchGiGlbGpuFrameCoordinatorError(
        name + ' WGSL compilation failed: ' + errors.map((message) => message.message).join('; '),
      );
    }
    if (lost) throw new TerraPatchGiGlbGpuFrameCoordinatorError('device lost during GI coordinator setup: ' + lossReason);
    const setup = await scoped(device, 'GI coordinator pipeline and bind-group creation', () => {
      const makePipeline = (module: GPUShaderModule) => device.createComputePipeline({
        layout: 'auto', compute: { module, entryPoint: 'main' },
      });
      const solverPipeline = makePipeline(modules.solver);
      const sampledPipeline = makePipeline(modules.sampled);
      const temporalPipeline = makePipeline(modules.temporal);
      const spatialPipeline = makePipeline(modules.spatial);
      const interpolationPipeline = makePipeline(modules.interpolation);
      const solverGroup = device.createBindGroup({ layout: solverPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: modules.patches } },
        { binding: 1, resource: { buffer: modules.blockers } },
        { binding: 2, resource: { buffer: modules.solverOutput } },
        { binding: 3, resource: { buffer: modules.solverParams } },
      ] });
      const sampledGroup = device.createBindGroup({ layout: sampledPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: modules.patches } },
        { binding: 1, resource: { buffer: modules.blockers } },
        { binding: 2, resource: { buffer: modules.solverOutput } },
        { binding: 3, resource: { buffer: modules.solverParams } },
      ] });
      const temporalGroup = device.createBindGroup({ layout: temporalPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: modules.solverOutput } },
        { binding: 1, resource: { buffer: modules.history } },
        { binding: 2, resource: { buffer: modules.temporalOutput } },
        { binding: 3, resource: { buffer: modules.temporalParams } },
      ] });
      const spatialGroup = device.createBindGroup({ layout: spatialPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: modules.patches } },
        { binding: 1, resource: { buffer: modules.temporalOutput } },
        { binding: 2, resource: { buffer: modules.blockers } },
        { binding: 3, resource: { buffer: modules.spatialOutput } },
        { binding: 4, resource: { buffer: modules.spatialParams } },
      ] });
      const interpolationGroup = device.createBindGroup({ layout: interpolationPipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: modules.records } },
        { binding: 1, resource: { buffer: modules.spatialOutput } },
        { binding: 2, resource: { buffer: modules.blockers } },
        { binding: 3, resource: { buffer: modules.surfaceOutput } },
        { binding: 4, resource: { buffer: modules.interpolationParams } },
      ] });
      return { solverPipeline, sampledPipeline, temporalPipeline, spatialPipeline, interpolationPipeline,
        solverGroup, sampledGroup, temporalGroup, spatialGroup, interpolationGroup };
    });
    resources = { ...modules, ...setup } as typeof resources;
    if (checkedOptions.diagnostics) {
      diagnostics = await createTerraPatchGiGpuDiagnostics(device, checkedOptions.diagnostics);
      if (lost) diagnostics.dispose();
    }
  } catch (error) {
    destroyAll(owned);
    if (error instanceof TerraPatchGiGlbGpuFrameCoordinatorError) throw error;
    throw new TerraPatchGiGlbGpuFrameCoordinatorError('could not initialize GI GPU frame coordinator: ' + errorText(error), { cause: error });
  }

  const assertActive = (): void => {
    if (disposed) throw new TerraPatchGiGlbGpuFrameCoordinatorError('GI frame coordinator is disposed');
    if (lost) throw new TerraPatchGiGlbGpuFrameCoordinatorError('GI frame coordinator device is lost: ' + lossReason);
    if (faulted) throw new TerraPatchGiGlbGpuFrameCoordinatorError('GI frame coordinator is faulted; recreate it before use');
  };
  const invalidate = (): void => {
    historySignature = undefined;
    historyEpoch += 1;
  };
  const enqueue = <T>(operation: () => Promise<T>): Promise<T> => {
    const result = tail.then(operation);
    tail = result.then(() => undefined, () => undefined);
    return result;
  };

  return {
    get disposed() { return disposed; },
    get deviceLost() { return lost; },
    get faulted() { return faulted; },
    get ownedBytes() { return capacity.ownedBytes; },
    pollDiagnostics() {
      return diagnostics?.poll(nextFrameIndex) ?? [];
    },
    invalidate,
    submitFrame(selectedScene, surfaceSamples, frameOptions = {}) {
      try { assertActive(); } catch (error) { return Promise.reject(error); }
      let snapshot: {
        patches: readonly TerraDiffusePatch[]; blockers: readonly TerraGiTriangle[];
        samples: readonly TerraPatchGiSurfaceSample[]; sceneIndex: number | null;
        signature: Float32Array; epoch: number; seed: number; patchPacked: Float32Array;
        trianglePacked: Float32Array; recordsPacked: Float32Array; sampleCount: number;
        directLights: readonly ViewerPatchGiDirectLight[];
      };
      try {
        const directLights = snapshotLights(frameOptions.directLight, frameOptions.directLights);
        const seedValue = frameOptions.seed ?? checkedOptions.seed!;
        if (!Number.isSafeInteger(seedValue) || seedValue < 0 || seedValue > 0xffffffff) {
          throw new TerraPatchGiGlbGpuFrameCoordinatorError('frame seed must be an unsigned 32-bit integer');
        }
        const prepared = prepareViewerPatchGiScene(selectedScene, {
          maxPatches: capacity.patchCapacity,
          maxBlockerTriangles: capacity.blockerCapacity,
          directLights,
        });
        const sceneIndex = selectedScene?.scene?.sceneIndex ?? null;
        const validated = validateTerraPatchGiSurfaceInterpolationInput(
          surfaceSamples,
          prepared.patches,
          new Float32Array(prepared.patches.length * 3),
          checkedOptions.surfaceInterpolation,
          prepared.blockerTriangles,
        );
        if (validated.samples.length > capacity.surfaceSampleCapacity) {
          throw new TerraPatchGiGlbGpuFrameCoordinatorError('surface sample count exceeds allocated capacity');
        }
        const signature = createTerraPatchGiTemporalSignature({
          patches: validated.patches,
          blockers: validated.triangles,
          sourceValues: [
            sceneIndex ?? -1,
            checkedOptions.samplesPerReceiver!,
            ...sourceValues(directLights, checkedOptions),
          ],
        });
        snapshot = {
          patches: validated.patches,
          blockers: validated.triangles,
          samples: validated.samples,
          sceneIndex,
          signature,
          epoch: historyEpoch,
          seed: seedValue,
          patchPacked: new Float32Array(packTerraPatchGiPatches(validated.patches)),
          trianglePacked: new Float32Array(packTerraPatchGiTriangles(validated.triangles)),
          recordsPacked: makeRecords(validated.samples, validated.patches),
          sampleCount: validated.samples.length,
          directLights,
        };
      } catch (error) {
        invalidate();
        return Promise.reject(error instanceof TerraPatchGiGlbGpuFrameCoordinatorError
          ? error
          : new TerraPatchGiGlbGpuFrameCoordinatorError(
            'GI frame snapshot rejected: ' + errorText(error), { cause: error },
          ));
      }
      return enqueue(async () => {
        assertActive();
        const historyValid = snapshot.epoch === historyEpoch &&
          areTerraPatchGiTemporalSignaturesEqual(historySignature, snapshot.signature);
        const usedTemporalHistory = historyValid && historyWeight > 0;
        const patchCount = snapshot.patches.length;
        const triangleCount = snapshot.blockers.length;
        const sampleCount = snapshot.sampleCount;
        const solverBytes = new ArrayBuffer(SOLVER_PARAMS_BYTES);
        const solverView = new DataView(solverBytes);
        solverView.setUint32(0, patchCount, true);
        solverView.setUint32(4, triangleCount, true);
        solverView.setUint32(8, checkedOptions.samplesPerReceiver!, true);
        solverView.setUint32(12, snapshot.seed, true);
        const temporalBytes = new ArrayBuffer(TEMPORAL_PARAMS_BYTES);
        const temporalView = new DataView(temporalBytes);
        temporalView.setUint32(0, patchCount, true);
        temporalView.setUint32(4, usedTemporalHistory ? 1 : 0, true);
        temporalView.setFloat32(8, historyWeight, true);
        const spatialBytes = new ArrayBuffer(SPATIAL_PARAMS_BYTES);
        const spatialView = new DataView(spatialBytes);
        spatialView.setUint32(0, patchCount, true);
        spatialView.setUint32(4, triangleCount, true);
        spatialView.setFloat32(8, Math.fround(checkedOptions.spatialFilter.radius), true);
        spatialView.setFloat32(12, Math.fround(checkedOptions.spatialFilter.minNormalDot ?? 0.85), true);
        const interpolationBytes = new ArrayBuffer(INTERPOLATION_PARAMS_BYTES);
        const interpolationView = new DataView(interpolationBytes);
        interpolationView.setUint32(0, sampleCount, true);
        interpolationView.setUint32(4, patchCount, true);
        interpolationView.setUint32(8, triangleCount, true);
        interpolationView.setFloat32(12, Math.fround(checkedOptions.surfaceInterpolation.radius), true);
        interpolationView.setFloat32(16, Math.fround(checkedOptions.surfaceInterpolation.minNormalDot ?? 0.85), true);
        const diagnosticFrameIndex = nextFrameIndex;
        let diagnosticReservation: TerraPatchGiGpuDiagnosticsReservation | undefined;
        let diagnosticFrameStatus: TerraPatchGiGpuDiagnosticsFrameStatus | undefined;
        if (diagnostics) {
          const reserved = diagnostics.reserve(diagnosticFrameIndex);
          if ('slotIndex' in reserved) {
            diagnosticReservation = reserved;
            diagnosticFrameStatus = { status: 'pending', frameIndex: diagnosticFrameIndex };
          } else {
            diagnosticFrameStatus = reserved;
          }
        }
        try {
          const inertTriangle = snapshot.trianglePacked.byteLength === 0 ? new Float32Array(TRIANGLE_BYTES / 4) : snapshot.trianglePacked;
          await scoped(device, 'GI frame writes, encode and submit', () => {
            device.queue.writeBuffer(resources.patches, 0, ownedBytesOf(snapshot.patchPacked));
            device.queue.writeBuffer(resources.blockers, 0, ownedBytesOf(inertTriangle));
            device.queue.writeBuffer(resources.records, 0, ownedBytesOf(snapshot.recordsPacked));
            device.queue.writeBuffer(resources.solverParams, 0, solverBytes);
            device.queue.writeBuffer(resources.temporalParams, 0, temporalBytes);
            device.queue.writeBuffer(resources.spatialParams, 0, spatialBytes);
            device.queue.writeBuffer(resources.interpolationParams, 0, interpolationBytes);
            const encoder = device.createCommandEncoder({ label: 'Terra patch GI complete frame' });
            const compute = (label: string, pipeline: GPUComputePipeline, group: GPUBindGroup, count: number, passIndex: number) => {
              const timestampWrites = diagnosticReservation
                ? diagnostics!.timestampWrites(diagnosticReservation, passIndex)
                : undefined;
              const pass = encoder.beginComputePass({
                label,
                ...(timestampWrites ? { timestampWrites } : {}),
              });
              pass.setPipeline(pipeline);
              pass.setBindGroup(0, group);
              pass.dispatchWorkgroups(Math.ceil(count / WORKGROUP_SIZE));
              pass.end();
            };
            compute('Terra GI one-bounce solve', checkedOptions.samplesPerReceiver === 0
              ? resources.solverPipeline : resources.sampledPipeline,
              checkedOptions.samplesPerReceiver === 0 ? resources.solverGroup : resources.sampledGroup, patchCount, 0);
            compute('Terra GI temporal accumulation', resources.temporalPipeline, resources.temporalGroup, patchCount, 1);
            compute('Terra GI spatial filter', resources.spatialPipeline, resources.spatialGroup, patchCount, 2);
            compute('Terra GI surface interpolation', resources.interpolationPipeline, resources.interpolationGroup, sampleCount, 3);
            if (diagnosticReservation) diagnostics!.encodeResolve(diagnosticReservation, encoder);
            device.queue.submit([encoder.finish()]);
          });
          if (diagnosticReservation) diagnostics!.submitted(diagnosticReservation);
        } catch (error) {
          if (diagnosticReservation) {
            try { diagnostics?.cancel(diagnosticReservation); } catch { /* preserve the frame failure */ }
          }
          faulted = true;
          invalidate();
          destroyAll(owned);
          throw new TerraPatchGiGlbGpuFrameCoordinatorError(
            'GI frame writes, encode or submit failed: ' + errorText(error) + '; coordinator released owned resources',
            { cause: error },
          );
        }
        assertActive();
        if (snapshot.epoch !== historyEpoch) {
          throw new TerraPatchGiGlbGpuFrameCoordinatorError('GI frame was invalidated while it was being submitted');
        }
        historySignature = snapshot.signature.slice();
        const frameIndex = nextFrameIndex++;
        return Object.freeze({
          frameIndex, sceneIndex: snapshot.sceneIndex, directLights: snapshot.directLights,
          patchCount, blockerCount: triangleCount,
          surfaceSampleCount: sampleCount, usedTemporalHistory,
          sampling: checkedOptions.samplesPerReceiver === 0 ? 'full' : 'uniform-sampled',
          samplesPerReceiver: checkedOptions.samplesPerReceiver!,
          seed: checkedOptions.samplesPerReceiver === 0 ? null : snapshot.seed,
          surfaceRadianceBuffer: resources.surfaceOutput,
          ...(diagnosticFrameStatus ? { diagnostics: diagnosticFrameStatus } : {}),
        });
      });
    },
    async dispose() {
      if (disposed) return;
      disposed = true;
      invalidate();
      await tail;
      diagnostics?.dispose();
      destroyAll(owned);
    },
  };
}
