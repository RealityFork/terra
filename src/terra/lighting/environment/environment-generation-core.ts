import {
  projectDiffuseEnvironmentSH,
} from './diffuse-ibl.ts';
import { convertRadianceStandardRgbToLinearSrgb } from './radiance-color.ts';
import { decodeTerraRgbe } from './rgbe.ts';
import {
  HALF_FLOAT_MAX,
  assertHalfFloatRadianceRange,
  integrateSpecularBrdfLut,
  prefilterSpecularEnvironment,
  type BrdfLut,
  type SpecularPrefilter,
} from './specular-ibl.ts';
import {
  MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES,
  MAX_TERRA_ENVIRONMENT_PIXELS,
  TERRA_ENVIRONMENT_DIFFUSE_COLOR_SPACE,
  TERRA_ENVIRONMENT_SOURCE_COLOR_SPACE,
  TERRA_ENVIRONMENT_SPECULAR_COLOR_SPACE,
  TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
  estimateTerraEnvironmentGeneration,
  inspectTerraEnvironmentRgbeDimensions,
  normalizeTerraEnvironmentYawRadians,
  type TerraEnvironmentGenerationOptions,
  type TerraEnvironmentGenerationProfile,
} from './environment-generation-contract.ts';

export interface TerraEnvironmentGenerationRequest {
  readonly type: 'generate';
  readonly requestId: number;
  readonly generation: number;
  readonly width: number;
  readonly height: number;
  readonly yawRadians: number;
  readonly encodedHdr: ArrayBuffer;
  readonly profile: TerraEnvironmentGenerationProfile;
}

export interface TerraEnvironmentGenerationSpecularResult {
  readonly prefilter: SpecularPrefilter;
  readonly lut: BrdfLut;
  readonly sampleWorkUnits: number;
  /** Matches SpecularIblPrecomputeResult's decoded-input + specular output byte contract. */
  readonly cpuArrayBytes: number;
}

export interface TerraEnvironmentGenerationResult {
  readonly type: 'result';
  readonly requestId: number;
  readonly generation: number;
  readonly width: number;
  readonly height: number;
  readonly yawRadians: number;
  readonly sourceColorSpace: typeof TERRA_ENVIRONMENT_SOURCE_COLOR_SPACE;
  readonly diffuseColorSpace: typeof TERRA_ENVIRONMENT_DIFFUSE_COLOR_SPACE;
  readonly specularColorSpace: typeof TERRA_ENVIRONMENT_SPECULAR_COLOR_SPACE;
  readonly colorTransformId: typeof TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID;
  /** 27 f32 coefficients in Terra Y-up SH order, already transformed to linear sRGB without clipping. */
  readonly diffuseCoefficients: Float32Array;
  /** Cube faces remain Radiance standard RGB; the shader applies colorTransformId at sample time. */
  readonly specular: TerraEnvironmentGenerationSpecularResult;
  readonly operationWorkUnits: number;
  readonly peakTypedArrayBytes: number;
}

export interface TerraEnvironmentGenerationFailure {
  readonly type: 'error';
  readonly requestId: number;
  readonly generation: number;
  readonly message: string;
}

function ensureProfile(profile: TerraEnvironmentGenerationProfile): TerraEnvironmentGenerationOptions {
  return {
    yawRadians: 0,
    prefilter: {
      faceSize: profile.faceSize,
      sampleCount: profile.prefilterSamples,
      mipCount: profile.mipCount,
    },
    lut: {
      width: profile.lutWidth,
      height: profile.lutHeight,
      sampleCount: profile.lutSamples,
    },
  };
}

function validateRequest(request: TerraEnvironmentGenerationRequest): void {
  if (!request || request.type !== 'generate' ||
      !Number.isSafeInteger(request.requestId) || request.requestId < 1 ||
      !Number.isSafeInteger(request.generation) || request.generation < 1 ||
      !Number.isSafeInteger(request.width) || !Number.isSafeInteger(request.height) ||
      !Number.isFinite(request.yawRadians) ||
      !(request.encodedHdr instanceof ArrayBuffer) ||
      request.encodedHdr.byteLength > MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES ||
      !request.profile) {
    throw new TypeError('Malformed or out-of-bounds environment-generation worker request.');
  }
}

function validateOutputRadiance(prefilter: SpecularPrefilter): void {
  for (const level of prefilter.levels) {
    for (const face of level.faces) {
      for (const value of face) {
        if (!Number.isFinite(value) || value < 0 || value > HALF_FLOAT_MAX) {
          throw new RangeError('Specular prefilter must remain finite, nonnegative Radiance RGB within rgba16float range.');
        }
      }
    }
  }
}

/** Worker-side generation: one RGBE decode supplies both yawed SH and the yaw-neutral Radiance-RGB cube. */
export function runTerraEnvironmentGenerationRequest(
  request: TerraEnvironmentGenerationRequest,
): TerraEnvironmentGenerationResult {
  validateRequest(request);
  const encoded = new Uint8Array(request.encodedHdr);
  const dimensions = inspectTerraEnvironmentRgbeDimensions(encoded);
  if (dimensions.width !== request.width || dimensions.height !== request.height) {
    throw new RangeError('Worker HDR dimensions do not match the preflight request.');
  }
  const yawRadians = normalizeTerraEnvironmentYawRadians(request.yawRadians);
  const options: TerraEnvironmentGenerationOptions = {
    ...ensureProfile(request.profile),
    yawRadians,
  };
  const estimate = estimateTerraEnvironmentGeneration(
    encoded.byteLength,
    request.width,
    request.height,
    options,
  );

  // This is the only image decode. Every following branch consumes image.pixels.
  const image = decodeTerraRgbe(encoded, {
    maxInputBytes: MAX_TERRA_ENVIRONMENT_HDR_INPUT_BYTES,
    maxDimension: 32767,
    maxPixels: MAX_TERRA_ENVIRONMENT_PIXELS,
    maxOutputBytes: MAX_TERRA_ENVIRONMENT_PIXELS * 12,
  });
  if (image.width !== request.width || image.height !== request.height) {
    throw new RangeError('RGBE decoder dimensions changed after generation preflight.');
  }
  assertHalfFloatRadianceRange({ width: image.width, height: image.height, rgb: image.pixels });

  const diffuseRadiance = projectDiffuseEnvironmentSH(
    image.pixels,
    image.width,
    image.height,
    { yawRadians },
  );
  const diffuseLinearSrgb64 = convertRadianceStandardRgbToLinearSrgb(diffuseRadiance.coefficients);
  const diffuseCoefficients = Float32Array.from(diffuseLinearSrgb64);
  for (const value of diffuseCoefficients) {
    if (!Number.isFinite(value)) throw new RangeError('Diffuse SH conversion is outside finite f32 range.');
  }

  const prefilter = prefilterSpecularEnvironment(
    { width: image.width, height: image.height, rgb: image.pixels },
    {
      faceSize: request.profile.faceSize,
      sampleCount: request.profile.prefilterSamples,
      mipCount: request.profile.mipCount,
    },
  );
  validateOutputRadiance(prefilter);
  const lut = integrateSpecularBrdfLut({
    width: request.profile.lutWidth,
    height: request.profile.lutHeight,
    sampleCount: request.profile.lutSamples,
  });
  const specular: TerraEnvironmentGenerationSpecularResult = Object.freeze({
    prefilter,
    lut,
    sampleWorkUnits: estimate.specularSampleWorkUnits,
    cpuArrayBytes: estimate.specularCpuArrayBytes,
  });

  return Object.freeze({
    type: 'result',
    requestId: request.requestId,
    generation: request.generation,
    width: image.width,
    height: image.height,
    yawRadians,
    sourceColorSpace: TERRA_ENVIRONMENT_SOURCE_COLOR_SPACE,
    diffuseColorSpace: TERRA_ENVIRONMENT_DIFFUSE_COLOR_SPACE,
    specularColorSpace: TERRA_ENVIRONMENT_SPECULAR_COLOR_SPACE,
    colorTransformId: TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
    diffuseCoefficients,
    specular,
    operationWorkUnits: estimate.operationWorkUnits,
    peakTypedArrayBytes: estimate.peakTypedArrayBytes,
  });
}
