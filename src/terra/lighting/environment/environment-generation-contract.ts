import {
  MAX_SPECULAR_FACE_SIZE,
  MAX_SPECULAR_SAMPLES,
} from './specular-ibl.ts';
import {
  MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK,
  TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
  TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE,
  estimateTerraSpecularIblSampleWork,
} from './specular-ibl-shader.ts';

export const MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES = 16 * 1024 * 1024;
export const MAX_TERRA_ENVIRONMENT_PIXELS = 512 * 1024;
export const MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES = 24 * 1024 * 1024;
export const MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS = 160_000_000;
export const TERRA_ENVIRONMENT_SOURCE_COLOR_SPACE = 'Radiance-standard-RGB' as const;
export const TERRA_ENVIRONMENT_DIFFUSE_COLOR_SPACE = 'linear-sRGB' as const;
export const TERRA_ENVIRONMENT_SPECULAR_COLOR_SPACE = 'Radiance-standard-RGB' as const;
export { TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID };

export interface TerraEnvironmentGenerationOptions {
  readonly yawRadians: number;
  readonly prefilter?: {
    readonly faceSize?: number;
    readonly sampleCount?: number;
    readonly mipCount?: number;
  };
  readonly lut?: {
    readonly width?: number;
    readonly height?: number;
    readonly sampleCount?: number;
  };
}

export interface TerraEnvironmentGenerationProfile {
  readonly faceSize: number;
  readonly prefilterSamples: number;
  readonly mipCount: number;
  readonly lutWidth: number;
  readonly lutHeight: number;
  readonly lutSamples: number;
}

export interface TerraEnvironmentGenerationEstimate {
  readonly width: number;
  readonly height: number;
  readonly pixelCount: number;
  readonly encodedTransferBytes: number;
  readonly decodedRadianceBytes: number;
  readonly decoderScratchBytes: number;
  readonly prefilterOutputBytes: number;
  readonly lutOutputBytes: number;
  readonly diffuseCoefficientBytes: number;
  /** Bounded operation estimate; it is not a wall-clock prediction. */
  readonly operationWorkUnits: number;
  readonly specularSampleWorkUnits: number;
  /** Encoded transfer copy + decoded RGB + decoder scratch + all retained CPU outputs. */
  readonly peakTypedArrayBytes: number;
  /** Specular uploader-compatible decoded RGB + prefilter + LUT arrays. */
  readonly specularCpuArrayBytes: number;
  readonly profile: TerraEnvironmentGenerationProfile;
}

export class TerraEnvironmentGenerationError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'TerraEnvironmentGenerationError';
  }
}

export function normalizeTerraEnvironmentYawRadians(value: number): number {
  if (!Number.isFinite(value)) {
    throw new TerraEnvironmentGenerationError('Environment yaw must be finite.');
  }
  const piF32 = Math.fround(Math.PI);
  // Preserve canonical f32 endpoints: rounding pi to f32 lies just outside
  // the exact interval, so another trig reduction would flip its sign.
  if (value === piF32 || value === -piF32) return value;

  // Modulo 2*pi loses phase for very large finite values. atan2(sin, cos)
  // uses the same runtime argument reduction as the SH projection.
  const reduced = Math.atan2(Math.sin(value), Math.cos(value));
  const canonical = Math.fround(reduced);
  if (!Number.isFinite(canonical)) {
    throw new TerraEnvironmentGenerationError('Environment yaw cannot be represented by the shader f32 control.');
  }
  return canonical;
}

function integerInRange(value: number, label: string, minimum: number, maximum: number): void {
  if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
    throw new TerraEnvironmentGenerationError(
      label + ' must be a safe integer in [' + minimum + ', ' + maximum + '].',
    );
  }
}

export function normalizeTerraEnvironmentGenerationProfile(
  options: TerraEnvironmentGenerationOptions,
): TerraEnvironmentGenerationProfile {
  if (!options) throw new TerraEnvironmentGenerationError('Environment generation options are required.');
  normalizeTerraEnvironmentYawRadians(options.yawRadians);
  const faceSize = options.prefilter?.faceSize ?? TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE.faceSize;
  integerInRange(faceSize, 'Cube face size', 1, MAX_SPECULAR_FACE_SIZE);
  const prefilterSamples = options.prefilter?.sampleCount ?? TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE.prefilterSamples;
  integerInRange(prefilterSamples, 'Prefilter sample count', 1, MAX_SPECULAR_SAMPLES);
  const maximumMips = Math.floor(Math.log2(faceSize)) + 1;
  const mipCount = options.prefilter?.mipCount ?? maximumMips;
  integerInRange(mipCount, 'Cube mip count', 1, maximumMips);
  const lutWidth = options.lut?.width ?? TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE.brdfWidth;
  const lutHeight = options.lut?.height ?? TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE.brdfHeight;
  const lutSamples = options.lut?.sampleCount ?? TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE.brdfSamples;
  integerInRange(lutWidth, 'BRDF LUT width', 2, 512);
  integerInRange(lutHeight, 'BRDF LUT height', 2, 512);
  integerInRange(lutSamples, 'BRDF LUT sample count', 1, MAX_SPECULAR_SAMPLES);
  return Object.freeze({ faceSize, prefilterSamples, mipCount, lutWidth, lutHeight, lutSamples });
}

function readAsciiLine(bytes: Uint8Array, start: number, maximumEnd: number): { text: string; next: number } {
  let end = start;
  while (end < bytes.byteLength && end - start <= maximumEnd && bytes[end] !== 10) end += 1;
  if (end >= bytes.byteLength || end - start > maximumEnd) {
    throw new TerraEnvironmentGenerationError('HDR header is truncated or exceeds its bounded header size.');
  }
  let stop = end;
  if (stop > start && bytes[stop - 1] === 13) stop -= 1;
  let text = '';
  for (let i = start; i < stop; i += 1) {
    const code = bytes[i]!;
    if (code > 127 || code === 0) throw new TerraEnvironmentGenerationError('HDR header must contain ASCII text only.');
    text += String.fromCharCode(code);
  }
  return { text, next: end + 1 };
}

/** Read only the bounded header needed for preflight; the authoritative decoder validates the full image later. */
export function inspectTerraEnvironmentRgbeDimensions(
  input: ArrayBuffer | Uint8Array,
): { readonly width: number; readonly height: number } {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 16 || bytes.byteLength > MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES) {
    throw new TerraEnvironmentGenerationError(
      'Encoded HDR byte length must be in [16, ' + MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES + '].',
    );
  }
  const headerLimit = 64 * 1024;
  let cursor = 0;
  const signature = readAsciiLine(bytes, cursor, headerLimit);
  cursor = signature.next;
  if (signature.text !== '#?RADIANCE' && signature.text !== '#?RGBE') {
    throw new TerraEnvironmentGenerationError('Unsupported or missing Radiance signature.');
  }
  let formatCount = 0;
  let headerBytes = cursor;
  let ended = false;
  while (cursor < bytes.byteLength) {
    const line = readAsciiLine(bytes, cursor, headerLimit);
    cursor = line.next;
    headerBytes = cursor;
    if (headerBytes > headerLimit) throw new TerraEnvironmentGenerationError('HDR header exceeds 64 KiB.');
    if (line.text === '') {
      ended = true;
      break;
    }
    if (line.text.startsWith('FORMAT=')) {
      formatCount += 1;
      if (line.text !== 'FORMAT=32-bit_rle_rgbe') {
        throw new TerraEnvironmentGenerationError('Only FORMAT=32-bit_rle_rgbe is supported.');
      }
    }
    if (line.text.startsWith('PRIMARIES=') || line.text.startsWith('PIXASPECT=')) {
      throw new TerraEnvironmentGenerationError('Custom HDR primaries and pixel aspect metadata are unsupported.');
    }
  }
  if (!ended || formatCount !== 1) {
    throw new TerraEnvironmentGenerationError('HDR header must end and contain exactly one supported FORMAT line.');
  }
  const resolution = readAsciiLine(bytes, cursor, headerLimit);
  const match = /^([+-])Y ([1-9][0-9]*) ([+-])X ([1-9][0-9]*)$/.exec(resolution.text);
  if (!match) throw new TerraEnvironmentGenerationError('HDR must use signed Y-major then signed X axes.');
  const height = Number(match[2]);
  const width = Number(match[4]);
  const pixelCount = width * height;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width < 8 || width > 32767 || height < 1 ||
      width !== height * 2 || !Number.isSafeInteger(pixelCount) ||
      pixelCount > MAX_TERRA_ENVIRONMENT_PIXELS) {
    throw new TerraEnvironmentGenerationError(
      'HDR environment must be 2:1, width at least 8, and no more than ' +
      MAX_TERRA_ENVIRONMENT_PIXELS + ' pixels.',
    );
  }
  return Object.freeze({ width, height });
}

export function estimateTerraEnvironmentGeneration(
  encodedByteLength: number,
  width: number,
  height: number,
  options: TerraEnvironmentGenerationOptions,
): TerraEnvironmentGenerationEstimate {
  integerInRange(encodedByteLength, 'Encoded HDR byte length', 16, MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES);
  integerInRange(width, 'Environment width', 8, 32767);
  integerInRange(height, 'Environment height', 1, MAX_TERRA_ENVIRONMENT_PIXELS);
  const pixelCount = width * height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > MAX_TERRA_ENVIRONMENT_PIXELS || width !== height * 2) {
    throw new TerraEnvironmentGenerationError('Environment must be a bounded 2:1 equirectangular image.');
  }
  const profile = normalizeTerraEnvironmentGenerationProfile(options);
  const specularSampleWorkUnits = estimateTerraSpecularIblSampleWork({
    faceSize: profile.faceSize,
    mipCount: profile.mipCount,
    prefilterSamples: profile.prefilterSamples,
    brdfWidth: profile.lutWidth,
    brdfHeight: profile.lutHeight,
    brdfSamples: profile.lutSamples,
  });
  if (specularSampleWorkUnits > MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK) {
    throw new TerraEnvironmentGenerationError('Specular precompute sample work exceeds its shared hard limit.');
  }
  let prefilterTexels = 0;
  for (let mip = 0; mip < profile.mipCount; mip += 1) {
    const size = Math.max(1, profile.faceSize >> mip);
    prefilterTexels += 6 * size * size;
  }
  const encodedTransferBytes = encodedByteLength;
  const decodedRadianceBytes = pixelCount * 3 * Float32Array.BYTES_PER_ELEMENT;
  const decoderScratchBytes = width * 4;
  const prefilterOutputBytes = prefilterTexels * 3 * Float32Array.BYTES_PER_ELEMENT;
  const lutOutputBytes = profile.lutWidth * profile.lutHeight * 2 * Float32Array.BYTES_PER_ELEMENT;
  const diffuseCoefficientBytes = 9 * 3 * (Float64Array.BYTES_PER_ELEMENT * 2 + Float32Array.BYTES_PER_ELEMENT);
  const specularCpuArrayBytes = decodedRadianceBytes + prefilterOutputBytes + lutOutputBytes;
  const peakTypedArrayBytes = encodedTransferBytes + decodedRadianceBytes + decoderScratchBytes +
    prefilterOutputBytes + lutOutputBytes + diffuseCoefficientBytes;
  const operationWorkUnits = encodedByteLength * 4 + pixelCount * 128 + specularSampleWorkUnits;
  if (![specularCpuArrayBytes, peakTypedArrayBytes, operationWorkUnits].every(Number.isSafeInteger)) {
    throw new TerraEnvironmentGenerationError('Environment generation estimate exceeds safe integer range.');
  }
  if (peakTypedArrayBytes > MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES) {
    throw new TerraEnvironmentGenerationError(
      'Environment generation typed-array peak exceeds ' +
      MAX_TERRA_ENVIRONMENT_GENERATION_ARRAY_BYTES + ' bytes.',
    );
  }
  if (operationWorkUnits > MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS) {
    throw new TerraEnvironmentGenerationError(
      'Environment generation work estimate exceeds ' +
      MAX_TERRA_ENVIRONMENT_GENERATION_WORK_UNITS + ' units.',
    );
  }
  return Object.freeze({
    width,
    height,
    pixelCount,
    encodedTransferBytes,
    decodedRadianceBytes,
    decoderScratchBytes,
    prefilterOutputBytes,
    lutOutputBytes,
    diffuseCoefficientBytes,
    operationWorkUnits,
    specularSampleWorkUnits,
    peakTypedArrayBytes,
    specularCpuArrayBytes,
    profile,
  });
}
