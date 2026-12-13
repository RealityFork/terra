/**
 * Colorimetric conversion from Radiance's default RGB primaries to linear sRGB.
 *
 * The source uses Radiance's default primaries and equal-energy white
 * (R .640/.330, G .290/.600, B .150/.060, white 1/3,1/3). The destination is
 * sRGB/BT.709 with D65 white (.3127,.3290). This matrix preserves CIE XYZ
 * without chromatic adaptation: equal-energy source white does not become
 * neutral D65 white.
 *
 * The conversion does not clamp. Results may be negative or above one when a
 * source colour lies outside the sRGB gamut, or when values are HDR. Callers
 * must decide how and where to handle those values. Signed inputs are accepted
 * so the same transform can be applied to signed SH coefficients.
 */
const RADIANCE_STANDARD_RGB_TO_LINEAR_SRGB_MATRIX = [
  1.246741250596391, -0.041765246554966266, 0,
  0, 0.9482789226340166, 0,
  0, 0.011183412053371838, 0.8974412229975242,
] as const;

export class RadianceColorConversionError extends RangeError {
  constructor(message: string) {
    super(message);
    this.name = 'RadianceColorConversionError';
  }
}

/**
 * Convert packed interleaved Radiance-standard linear RGB triples to linear
 * sRGB. Output is Float64Array, and no gamut clamp or chromatic adaptation is
 * applied.
 */
export function convertRadianceStandardRgbToLinearSrgb(rgb: ArrayLike<number>): Float64Array {
  if (!Number.isSafeInteger(rgb.length) || rgb.length % 3 !== 0) {
    throw new RadianceColorConversionError('Radiance RGB input length must be a multiple of three.');
  }
  const converted = new Float64Array(rgb.length);
  const matrix = RADIANCE_STANDARD_RGB_TO_LINEAR_SRGB_MATRIX;
  for (let index = 0; index < rgb.length; index += 3) {
    const red = rgb[index]!;
    const green = rgb[index + 1]!;
    const blue = rgb[index + 2]!;
    if (!Number.isFinite(red) || !Number.isFinite(green) || !Number.isFinite(blue)) {
      throw new RadianceColorConversionError('Radiance RGB inputs must be finite.');
    }
    const outputRed = matrix[0] * red + matrix[1] * green + matrix[2] * blue;
    const outputGreen = matrix[3] * red + matrix[4] * green + matrix[5] * blue;
    const outputBlue = matrix[6] * red + matrix[7] * green + matrix[8] * blue;
    if (!Number.isFinite(outputRed) || !Number.isFinite(outputGreen) || !Number.isFinite(outputBlue)) {
      throw new RadianceColorConversionError('Radiance RGB conversion overflowed Float64.');
    }
    converted[index] = outputRed;
    converted[index + 1] = outputGreen;
    converted[index + 2] = outputBlue;
  }
  return converted;
}
