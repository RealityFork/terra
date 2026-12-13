/**
 * Standalone, opt-in channel-clipping alternative for algorithms whose input
 * contract is already linear sRGB.
 *
 * Call this only after converting Radiance-standard RGB to linear sRGB. It
 * copies the input to an owned Float32Array, clips negative linear-sRGB
 * channels to zero, preserves HDR values above one, and rejects values outside
 * the finite rgba16float range. This is channel clipping, not hue-preserving
 * gamut mapping. It does not alter the RGBE decoder or diffuse SH defaults.
 *
 * This output is incompatible with the Radiance-tagged specular shader path:
 * that shader expects raw Radiance-standard RGB and applies the unclamped
 * Radiance-to-linear-sRGB matrix itself. The unified SH/specular generation
 * path likewise shares raw Radiance RGB between both branches. Do not feed
 * this clipped linear-sRGB output into either path.
 */
import {
  HALF_FLOAT_MAX,
  MAX_SPECULAR_ENVIRONMENT_PIXELS,
} from "./specular-ibl.ts";

export class SpecularIblGamutPolicyError extends RangeError {
  constructor(message: string) {
    super(message);
    this.name = "SpecularIblGamutPolicyError";
  }
}

export interface SpecularIblLinearSrgbPixels {
  readonly width: number;
  readonly height: number;
  /** Already converted linear-sRGB values, packed RGB; source is never mutated. */
  readonly rgb: ArrayLike<number>;
}

export interface SpecularIblClippedLinearSrgbPixels {
  readonly width: number;
  readonly height: number;
  /** Owned Float32 RGB copy after explicit negative-channel clipping. */
  readonly rgb: Float32Array;
}

/**
 * Explicit opt-in for a standalone prefilter whose input contract is linear
 * sRGB. The result must not be passed to the Radiance-tagged shader path,
 * which converts its raw Radiance-standard RGB input internally.
 */
export function clipNegativeLinearSrgbForSpecularIbl(
  pixels: SpecularIblLinearSrgbPixels,
): SpecularIblClippedLinearSrgbPixels {
  if (!pixels || !Number.isSafeInteger(pixels.width) || pixels.width < 1 ||
      !Number.isSafeInteger(pixels.height) || pixels.height < 1) {
    throw new SpecularIblGamutPolicyError("Linear-sRGB environment dimensions must be positive safe integers.");
  }
  const pixelCount = pixels.width * pixels.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > MAX_SPECULAR_ENVIRONMENT_PIXELS ||
      !pixels.rgb || !Number.isSafeInteger(pixels.rgb.length) || pixels.rgb.length !== pixelCount * 3) {
    throw new SpecularIblGamutPolicyError(
      "Linear-sRGB environment must contain bounded, exact-size packed RGB values.",
    );
  }

  const owned = new Float32Array(pixels.rgb.length);
  for (let i = 0; i < pixels.rgb.length; i += 1) {
    const value = pixels.rgb[i]!;
    if (!Number.isFinite(value)) {
      throw new SpecularIblGamutPolicyError("Linear-sRGB radiance must be finite.");
    }
    if (value > HALF_FLOAT_MAX) {
      throw new SpecularIblGamutPolicyError(
        "Linear-sRGB radiance exceeds rgba16float finite range (65504).",
      );
    }
    owned[i] = value < 0 ? 0 : value;
  }
  return { width: pixels.width, height: pixels.height, rgb: owned };
}
