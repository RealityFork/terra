import {
  MAX_SPECULAR_IBL_JOB_BYTES,
  type SpecularIblPrecomputeResult,
} from './specular-ibl-worker.ts';
import {
  assertTerraSpecularIblDeviceLimits,
  assertTerraSpecularIblSampleWork,
  estimateTerraSpecularIblSampleWork,
  estimateTerraSpecularIblTextureFootprint,
  type TerraSpecularIblTextureFootprint,
  type TerraSpecularIblTextureRequest,
} from './specular-ibl-shader.ts';
import { HALF_FLOAT_MAX } from './specular-ibl.ts';

const TEXTURE_BINDING = 0x04;
const COPY_DST = 0x02;
export const MAX_TERRA_SPECULAR_IBL_GPU_CANDIDATE_PEAK_BYTES = 32 * 1024 * 1024;

export class TerraSpecularIblGpuError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'TerraSpecularIblGpuError';
  }
}

export interface TerraSpecularIblGpuResources {
  readonly cubeTexture: GPUTexture;
  readonly cubeView: GPUTextureView;
  readonly cubeSampler: GPUSampler;
  readonly brdfTexture: GPUTexture;
  readonly brdfView: GPUTextureView;
  readonly brdfSampler: GPUSampler;
  readonly footprint: TerraSpecularIblTextureFootprint;
  readonly candidatePeakBytes: number;
  readonly disposed: boolean;
  /** Idempotent; also called automatically when the owning device is lost. */
  dispose(): void;
}

export interface TerraSpecularIblGpuCreateOptions {
  /** Existing environment texture bytes retained while a replacement is prepared. */
  readonly existingTextureBytes?: number;
}

interface ValidatedCandidate {
  readonly request: TerraSpecularIblTextureRequest;
  readonly footprint: TerraSpecularIblTextureFootprint;
  readonly outputArrayBytes: number;
  readonly candidatePeakBytes: number;
}

interface OwnedState {
  disposed: boolean;
  readonly textures: GPUTexture[];
}

function validatePrecomputed(
  precomputed: SpecularIblPrecomputeResult,
  existingTextureBytes: number,
): ValidatedCandidate {
  if (!precomputed || !precomputed.prefilter || !precomputed.lut) {
    throw new TerraSpecularIblGpuError('Specular IBL precompute result is required.');
  }
  if (!Number.isSafeInteger(existingTextureBytes) || existingTextureBytes < 0) {
    throw new TerraSpecularIblGpuError('existingTextureBytes must be a nonnegative safe integer.');
  }
  const prefilter = precomputed.prefilter;
  const lut = precomputed.lut;
  if (!Number.isSafeInteger(prefilter.faceSize) || prefilter.faceSize < 1 ||
      !Number.isSafeInteger(prefilter.sampleCount) || !Array.isArray(prefilter.levels) ||
      prefilter.levels.length < 1) {
    throw new TerraSpecularIblGpuError('Specular prefilter metadata is malformed.');
  }
  const request: TerraSpecularIblTextureRequest = {
    faceSize: prefilter.faceSize,
    mipCount: prefilter.levels.length,
    brdfWidth: lut.width,
    brdfHeight: lut.height,
  };
  try {
    assertTerraSpecularIblDeviceLimits({
      maxBindGroups: 4,
      maxTextureDimension2D: Number.MAX_SAFE_INTEGER,
      maxTextureArrayLayers: 6,
    }, request);
    const work = estimateTerraSpecularIblSampleWork({
      faceSize: prefilter.faceSize,
      mipCount: prefilter.levels.length,
      prefilterSamples: prefilter.sampleCount,
      brdfWidth: lut.width,
      brdfHeight: lut.height,
      brdfSamples: lut.sampleCount,
    });
    assertTerraSpecularIblSampleWork({
      faceSize: prefilter.faceSize,
      mipCount: prefilter.levels.length,
      prefilterSamples: prefilter.sampleCount,
      brdfWidth: lut.width,
      brdfHeight: lut.height,
      brdfSamples: lut.sampleCount,
    });
    if (precomputed.sampleWorkUnits !== work) {
      throw new TerraSpecularIblGpuError('Precompute work metadata does not match its texture data.');
    }
  } catch (error) {
    if (error instanceof TerraSpecularIblGpuError) throw error;
    throw new TerraSpecularIblGpuError(
      error instanceof Error ? error.message : String(error),
      { cause: error },
    );
  }

  let texels = 0;
  for (let mip = 0; mip < prefilter.levels.length; mip += 1) {
    const levelSize = Math.max(1, prefilter.faceSize >> mip);
    const level = prefilter.levels[mip];
    const expectedRoughness = prefilter.levels.length === 1 ? 0 : mip / (prefilter.levels.length - 1);
    if (!level || level.size !== levelSize || level.roughness !== expectedRoughness ||
        !Array.isArray(level.faces) || level.faces.length !== 6) {
      throw new TerraSpecularIblGpuError('Specular prefilter mip metadata is invalid.');
    }
    texels += levelSize * levelSize * 6;
    for (const face of level.faces) {
      if (!(face instanceof Float32Array) || face.length !== levelSize * levelSize * 3 ||
          face.byteOffset !== 0 || face.buffer.byteLength !== face.byteLength) {
        throw new TerraSpecularIblGpuError('Specular prefilter face must own its exact Float32 buffer.');
      }
      for (let i = 0; i < face.length; i += 1) {
        const sample = face[i]!;
        if (!Number.isFinite(sample) || sample < 0 || sample > HALF_FLOAT_MAX) {
          throw new TerraSpecularIblGpuError('Specular prefilter value is outside finite rgba16float range.');
        }
      }
    }
  }
  if (prefilter.texelCount !== texels || prefilter.byteLength !== texels * 12 ||
      !(lut.ab instanceof Float32Array) || lut.ab.length !== lut.width * lut.height * 2 ||
      lut.ab.byteOffset !== 0 || lut.ab.buffer.byteLength !== lut.ab.byteLength ||
      lut.byteLength !== lut.ab.byteLength ||
      !Number.isSafeInteger(lut.sampleCount) || lut.sampleCount < 1) {
    throw new TerraSpecularIblGpuError('Specular prefilter or BRDF LUT byte metadata is inconsistent.');
  }
  for (let i = 0; i < lut.ab.length; i += 1) {
    const value = lut.ab[i]!;
    if (!Number.isFinite(value) || value < 0 || value > 1.001) {
      throw new TerraSpecularIblGpuError('BRDF LUT values must be finite and in [0, 1.001].');
    }
  }
  const footprint = estimateTerraSpecularIblTextureFootprint(request);
  const outputArrayBytes = prefilter.byteLength + lut.byteLength;
  if (!Number.isSafeInteger(outputArrayBytes) || !Number.isSafeInteger(precomputed.cpuArrayBytes) ||
      precomputed.cpuArrayBytes < outputArrayBytes || precomputed.cpuArrayBytes > MAX_SPECULAR_IBL_JOB_BYTES) {
    throw new TerraSpecularIblGpuError('Precompute CPU byte metadata exceeds its bounded worker output.');
  }
  const candidatePeakBytes = outputArrayBytes + footprint.totalUploadBytes +
    footprint.totalTextureBytes + existingTextureBytes;
  if (!Number.isSafeInteger(candidatePeakBytes) ||
      candidatePeakBytes > MAX_TERRA_SPECULAR_IBL_GPU_CANDIDATE_PEAK_BYTES) {
    throw new TerraSpecularIblGpuError(
      'Specular IBL GPU replacement peak exceeds ' +
      MAX_TERRA_SPECULAR_IBL_GPU_CANDIDATE_PEAK_BYTES + ' bytes.',
    );
  }
  return { request, footprint, outputArrayBytes, candidatePeakBytes };
}

export function estimateTerraSpecularIblGpuCandidatePeakBytes(
  precomputed: SpecularIblPrecomputeResult,
  options: TerraSpecularIblGpuCreateOptions = {},
): number {
  return validatePrecomputed(precomputed, options.existingTextureBytes ?? 0).candidatePeakBytes;
}

const float32Scratch = new Float32Array(1);
const float32BitsScratch = new Uint32Array(float32Scratch.buffer);

function roundShiftRightEven(value: number, shift: number): number {
  const truncated = value >>> shift;
  const mask = (1 << shift) - 1;
  const remainder = value & mask;
  const halfway = 1 << (shift - 1);
  return truncated + (remainder > halfway || (remainder === halfway && (truncated & 1) !== 0) ? 1 : 0);
}

function halfBits(value: number): number {
  if (!Number.isFinite(value) || Math.abs(value) > HALF_FLOAT_MAX) {
    throw new TerraSpecularIblGpuError('Refusing to encode a non-finite or out-of-range half-float.');
  }
  float32Scratch[0] = value;
  const bits = float32BitsScratch[0]!;
  const sign = (bits >>> 16) & 0x8000;
  let exponent = ((bits >>> 23) & 0xff) - 127 + 15;
  const mantissa = bits & 0x7fffff;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    const subnormal = roundShiftRightEven(mantissa | 0x800000, 14 - exponent);
    return sign | subnormal;
  }
  let roundedMantissa = roundShiftRightEven(mantissa, 13);
  if (roundedMantissa === 0x400) {
    roundedMantissa = 0;
    exponent += 1;
  }
  if (exponent >= 31) throw new TerraSpecularIblGpuError('Half-float conversion overflowed.');
  return sign | (exponent << 10) | roundedMantissa;
}

function uploadCube(device: GPUDevice, texture: GPUTexture, prefilter: SpecularIblPrecomputeResult['prefilter']): void {
  for (let mip = 0; mip < prefilter.levels.length; mip += 1) {
    const level = prefilter.levels[mip]!;
    const rowBytes = Math.ceil(level.size * 8 / 256) * 256;
    const rowHalfStride = rowBytes / 2;
    for (let face = 0; face < 6; face += 1) {
      const source = level.faces[face]!;
      const bytes = new Uint8Array(rowBytes * level.size);
      const packed = new Uint16Array(bytes.buffer);
      for (let y = 0; y < level.size; y += 1) {
        for (let x = 0; x < level.size; x += 1) {
          const sourceBase = (y * level.size + x) * 3;
          const targetBase = y * rowHalfStride + x * 4;
          packed[targetBase] = halfBits(source[sourceBase]!);
          packed[targetBase + 1] = halfBits(source[sourceBase + 1]!);
          packed[targetBase + 2] = halfBits(source[sourceBase + 2]!);
          packed[targetBase + 3] = halfBits(1);
        }
      }
      device.queue.writeTexture(
        { texture, origin: { x: 0, y: 0, z: face }, mipLevel: mip },
        bytes,
        { offset: 0, bytesPerRow: rowBytes, rowsPerImage: level.size },
        { width: level.size, height: level.size, depthOrArrayLayers: 1 },
      );
    }
  }
}

function uploadBrdf(device: GPUDevice, texture: GPUTexture, lut: SpecularIblPrecomputeResult['lut']): void {
  const rowBytes = Math.ceil(lut.width * 8 / 256) * 256;
  const rowHalfStride = rowBytes / 2;
  const bytes = new Uint8Array(rowBytes * lut.height);
  const packed = new Uint16Array(bytes.buffer);
  for (let y = 0; y < lut.height; y += 1) {
    for (let x = 0; x < lut.width; x += 1) {
      const sourceBase = (y * lut.width + x) * 2;
      const targetBase = y * rowHalfStride + x * 4;
      packed[targetBase] = halfBits(lut.ab[sourceBase]!);
      packed[targetBase + 1] = halfBits(lut.ab[sourceBase + 1]!);
      packed[targetBase + 2] = halfBits(0);
      packed[targetBase + 3] = halfBits(1);
    }
  }
  device.queue.writeTexture(
    { texture },
    bytes,
    { offset: 0, bytesPerRow: rowBytes, rowsPerImage: lut.height },
    { width: lut.width, height: lut.height, depthOrArrayLayers: 1 },
  );
}

async function scopedCandidateAllocation<T>(
  device: GPUDevice,
  label: string,
  allocate: () => T,
): Promise<T> {
  let pushed = 0;
  let value!: T;
  let operationFailed = false;
  let operationCause: unknown;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    pushed += 1;
    device.pushErrorScope('out-of-memory');
    pushed += 1;
    value = allocate();
  } catch (error) {
    operationFailed = true;
    operationCause = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  while (pushed > 0) {
    pushed -= 1;
    try { pops.push(device.popErrorScope()); }
    catch (error) { errors.push(error); }
  }
  for (const item of await Promise.allSettled(pops)) {
    if (item.status === 'rejected') errors.push(item.reason);
    else if (item.value) errors.push(item.value);
  }
  if (operationFailed || errors.length > 0) {
    const cause = operationFailed ? operationCause : errors[0];
    const describe = (error: unknown): string => {
      if (error instanceof Error) return error.message;
      if (error && typeof error === 'object' && 'message' in error) {
        return String((error as { message: unknown }).message);
      }
      return String(error);
    };
    const details = [
      ...(operationFailed ? [describe(operationCause)] : []),
      ...errors.map(describe),
    ].filter(Boolean).join('; ');
    throw new TerraSpecularIblGpuError(
      label + ' failed' + (details ? ': ' + details : ''),
      { cause },
    );
  }
  return value;
}

function destroyOwnedState(state: OwnedState): void {
  if (state.disposed) return;
  state.disposed = true;
  for (const texture of state.textures) {
    try { texture.destroy(); } catch { /* best-effort teardown after failure or device loss */ }
  }
  state.textures.length = 0;
}

/**
 * Uploads a validated precompute result into an owned rgba16float cube and DFG
 * texture pair. The two scoped error pushes and their pops are synchronous around
 * allocation/upload; no device error-scope stack is held across an await.
 *
 * existingTextureBytes allows callers to include the old environment during an
 * atomic replacement. The peak cap counts result arrays, padded upload traffic,
 * candidate texture storage, and that old texture storage; it intentionally omits
 * driver/internal command copies. Bind groups and control uniforms remain caller-owned.
 */
export async function createTerraSpecularIblGpuResources(
  device: GPUDevice,
  precomputed: SpecularIblPrecomputeResult,
  options: TerraSpecularIblGpuCreateOptions = {},
): Promise<TerraSpecularIblGpuResources> {
  if (!device || !device.limits || !device.queue ||
      typeof device.createTexture !== 'function' || typeof device.createSampler !== 'function' ||
      typeof device.pushErrorScope !== 'function' || typeof device.popErrorScope !== 'function') {
    throw new TerraSpecularIblGpuError('A WebGPU device with texture, queue, and error-scope support is required.');
  }
  const validated = validatePrecomputed(precomputed, options.existingTextureBytes ?? 0);
  try {
    assertTerraSpecularIblDeviceLimits(device.limits, validated.request);
  } catch (error) {
    if (error instanceof TerraSpecularIblGpuError) throw error;
    throw new TerraSpecularIblGpuError(
      error instanceof Error ? error.message : String(error),
      { cause: error },
    );
  }

  const state: OwnedState = { disposed: false, textures: [] };
  const weakState = new WeakRef(state);
  void device.lost.then(() => {
    const lostState = weakState.deref();
    if (lostState) destroyOwnedState(lostState);
  });

  try {
    const resources = await scopedCandidateAllocation(device, 'specular IBL texture upload', () => {
      const cubeTexture = device.createTexture({
        label: 'Terra specular IBL prefiltered environment',
        size: { width: validated.request.faceSize, height: validated.request.faceSize, depthOrArrayLayers: 6 },
        mipLevelCount: validated.request.mipCount,
        dimension: '2d',
        format: 'rgba16float',
        usage: TEXTURE_BINDING | COPY_DST,
      });
      state.textures.push(cubeTexture);
      const brdfTexture = device.createTexture({
        label: 'Terra specular IBL DFG LUT',
        size: { width: validated.request.brdfWidth, height: validated.request.brdfHeight, depthOrArrayLayers: 1 },
        mipLevelCount: 1,
        dimension: '2d',
        format: 'rgba16float',
        usage: TEXTURE_BINDING | COPY_DST,
      });
      state.textures.push(brdfTexture);
      const cubeView = cubeTexture.createView({
        label: 'Terra specular IBL cube view',
        dimension: 'cube',
        baseMipLevel: 0,
        mipLevelCount: validated.request.mipCount,
        baseArrayLayer: 0,
        arrayLayerCount: 6,
      });
      const brdfView = brdfTexture.createView({
        label: 'Terra specular IBL DFG view',
        dimension: '2d',
        baseMipLevel: 0,
        mipLevelCount: 1,
        baseArrayLayer: 0,
        arrayLayerCount: 1,
      });
      const cubeSampler = device.createSampler({
        label: 'Terra specular IBL cube sampler',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
        addressModeW: 'clamp-to-edge',
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        lodMinClamp: 0,
        lodMaxClamp: validated.request.mipCount - 1,
      });
      const brdfSampler = device.createSampler({
        label: 'Terra specular IBL DFG sampler',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'nearest',
        lodMinClamp: 0,
        lodMaxClamp: 0,
      });
      uploadCube(device, cubeTexture, precomputed.prefilter);
      uploadBrdf(device, brdfTexture, precomputed.lut);
      return { cubeTexture, cubeView, cubeSampler, brdfTexture, brdfView, brdfSampler };
    });
    if (state.disposed) throw new TerraSpecularIblGpuError('WebGPU device was lost during specular IBL upload.');
    return {
      ...resources,
      footprint: validated.footprint,
      candidatePeakBytes: validated.candidatePeakBytes,
      get disposed() { return state.disposed; },
      dispose() { destroyOwnedState(state); },
    };
  } catch (error) {
    destroyOwnedState(state);
    if (error instanceof TerraSpecularIblGpuError) throw error;
    throw new TerraSpecularIblGpuError(
      'Could not create specular IBL GPU resources: ' +
      (error instanceof Error ? error.message : String(error)),
      { cause: error },
    );
  }
}
