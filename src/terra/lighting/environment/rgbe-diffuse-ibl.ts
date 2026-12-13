import {
  MAX_DIFFUSE_ENVIRONMENT_PIXELS,
  projectDiffuseEnvironmentSH,
  type DiffuseEnvironmentSH,
} from './diffuse-ibl.ts';
import { decodeTerraRgbe, TerraRgbeError, type TerraRgbeLimits } from './rgbe.ts';
import { convertRadianceStandardRgbToLinearSrgb } from './radiance-color.ts';

export interface TerraRgbeDiffuseOptions {
  /** Optional right-handed rotation around Terra +Y, in radians. Defaults to zero. */
  readonly yawRadians?: number;
  /** Decoder limits are clamped to the diffuse projector's lower pixel budget. */
  readonly limits?: TerraRgbeLimits;
}
export class TerraRgbeDiffuseError extends Error {
  constructor(message: string, options?: ErrorOptions) { super(message, options); this.name = 'TerraRgbeDiffuseError'; }
}

/**
 * Decode a Radiance RGBE file and project it into the existing diffuse SH model.
 * SH RGB coefficients are converted from Radiance's standard RGB primaries and
 * equal-energy white to linear sRGB/D65 by preserving XYZ without chromatic
 * adaptation. Conversion is unclamped; negative/out-of-gamut coefficients and
 * HDR values above one remain intact.
 *
 * Orientation contract: the decoder normalizes signed file axes to a top-left
 * image. The projector interprets that as an equirectangular map with image top
 * at +Y and columns sampling longitude from phi=-pi toward +pi. The
 * phi=0 meridian points along +X and lies between the middle columns because
 * accepted 2:1 maps have even widths.
 *
 * The maximum input pixel count is clamped to the SH projector's budget and
 * passed to RGBE decode, so oversized maps are rejected before allocating RGB
 * output or entering the projection loop. This is static low-frequency diffuse
 * IBL, not dynamic global illumination.
 */
export function projectTerraRgbeDiffuseEnvironment(
  bytes: ArrayBuffer | Uint8Array,
  options: TerraRgbeDiffuseOptions = {},
): DiffuseEnvironmentSH {
  if (options.yawRadians !== undefined && !Number.isFinite(options.yawRadians)) {
    throw new TerraRgbeDiffuseError('Diffuse environment yaw must be finite.');
  }
  const projectPixelLimit = Math.min(
    MAX_DIFFUSE_ENVIRONMENT_PIXELS,
    options.limits?.maxPixels ?? MAX_DIFFUSE_ENVIRONMENT_PIXELS,
  );
  if (!Number.isSafeInteger(projectPixelLimit) || projectPixelLimit < 1) {
    throw new TerraRgbeDiffuseError('Diffuse RGBE pixel limit must be a positive safe integer.');
  }
  const decoderLimits: TerraRgbeLimits = {
    ...options.limits,
    maxPixels: projectPixelLimit,
    maxOutputBytes: Math.min(options.limits?.maxOutputBytes ?? Number.MAX_SAFE_INTEGER, projectPixelLimit * 12),
  };
  let image;
  try {
    image = decodeTerraRgbe(bytes, decoderLimits);
  } catch (error) {
    if (error instanceof TerraRgbeError && /configured memory limits/.test(error.message)) {
      throw new TerraRgbeDiffuseError(
        `HDR environment exceeds the diffuse SH projector limit of ${projectPixelLimit} pixels; rejected before RGB allocation.`,
        { cause: error },
      );
    }
    throw error;
  }
  if (image.width !== image.height * 2) {
    throw new TerraRgbeDiffuseError(
      `Diffuse HDR environment must be equirectangular 2:1; received ${image.width}x${image.height}.`,
    );
  }
  try {
    const radianceEnvironment = projectDiffuseEnvironmentSH(image.pixels, image.width, image.height, {
      yawRadians: options.yawRadians,
    });
    return {
      ...radianceEnvironment,
      coefficients: convertRadianceStandardRgbToLinearSrgb(radianceEnvironment.coefficients),
    };
  } catch (error) {
    throw new TerraRgbeDiffuseError('Unable to project the decoded HDR environment into diffuse SH.', { cause: error });
  }
}
