export type TerraImageComparisonPixelData = Uint8Array | Uint8ClampedArray | Float32Array;
export type TerraImageComparisonColorSpace = 'linear' | 'srgb';
export type TerraImageComparisonAlphaRepresentation = 'straight' | 'premultiplied';

export interface TerraRgbaImageView {
  readonly width: number;
  readonly height: number;
  readonly data: TerraImageComparisonPixelData;
  /** Applies to RGB only. Alpha is always treated as linear. */
  readonly colorSpace: TerraImageComparisonColorSpace;
  /** Premultiplied input is supported only for linear RGB. */
  readonly alphaRepresentation: TerraImageComparisonAlphaRepresentation;
}

export interface TerraImageComparisonThresholds {
  /** Inclusive upper bound for per-component mean absolute error, in linear [0,1] units. */
  readonly maxMae?: number;
  /** Inclusive upper bound for per-component root mean square error, in linear [0,1] units. */
  readonly maxRmse?: number;
  /** Inclusive lower bound for PSNR in dB; exact matches have +Infinity PSNR. */
  readonly minPsnrDb?: number;
}

export interface TerraImageComparisonOptions {
  /** Compare four components per pixel when true; otherwise compare RGB only. Defaults to false. */
  readonly includeAlpha?: boolean;
  readonly thresholds?: TerraImageComparisonThresholds;
}

export interface TerraImageComparisonResult {
  readonly width: number;
  readonly height: number;
  readonly pixelCount: number;
  readonly componentCount: number;
  readonly alphaIncluded: boolean;
  readonly colorSpace: 'linear-light';
  readonly alphaPolicy: 'alpha is linear; zero-alpha pixels contribute zero RGB; premultiplied linear RGB is unpremultiplied';
  readonly mae: number;
  readonly rmse: number;
  readonly psnrDb: number;
  readonly thresholds: TerraImageComparisonThresholds;
  /** true when all specified inclusive thresholds pass; true when no thresholds were supplied. */
  readonly passesThresholds: boolean;
}

export interface TerraLinearRgbaImageReader {
  readonly width: number;
  readonly height: number;
  readonly pixelCount: number;
  /** Writes linear RGB plus linear alpha into a caller-owned four-element scratch array. */
  readPixel(pixelIndex: number, output: Float64Array): void;
}

export const TERRA_IMAGE_COMPARISON_POLICY = Object.freeze({
  maximumPixelCount: 16_777_216,
  colorSpace: 'RGB values are converted to linear light before comparison; alpha is linear and never gamma decoded',
  alpha: 'straight alpha by default; premultiplied RGB is accepted only in linear color space and unpremultiplied for alpha > 0; RGB at alpha = 0 is defined as zero',
  aggregation: 'MAE and RMSE are per compared scalar component; PSNR uses peak value 1 and the same component-wise MSE',
  thresholds: 'maxMae/maxRmse are inclusive upper limits; minPsnrDb is an inclusive lower limit; all supplied limits must pass',
  perception: 'numerical pixel error only; no perceptual or visual-quality claim',
});

export class TerraImageComparisonError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraImageComparisonError';
  }
}

function validateImage(image: TerraRgbaImageView, label: string): number {
  if (image === null || typeof image !== 'object') {
    throw new TerraImageComparisonError(label + ' must be an image object');
  }
  if (!Number.isSafeInteger(image.width) || !Number.isSafeInteger(image.height) ||
      image.width <= 0 || image.height <= 0) {
    throw new TerraImageComparisonError(label + ' dimensions must be positive safe integers');
  }
  const pixelCount = image.width * image.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_IMAGE_COMPARISON_POLICY.maximumPixelCount) {
    throw new TerraImageComparisonError(
      label + ' pixel count exceeds ' + TERRA_IMAGE_COMPARISON_POLICY.maximumPixelCount,
    );
  }
  if (!(image.data instanceof Uint8Array) && !(image.data instanceof Uint8ClampedArray) &&
      !(image.data instanceof Float32Array)) {
    throw new TerraImageComparisonError(label + ' data must be Uint8Array, Uint8ClampedArray, or Float32Array');
  }
  if (image.data.length !== pixelCount * 4) {
    throw new TerraImageComparisonError(label + ' data length must equal width * height * 4');
  }
  if (image.colorSpace !== 'linear' && image.colorSpace !== 'srgb') {
    throw new TerraImageComparisonError(label + ' colorSpace must be linear or srgb');
  }
  if (image.alphaRepresentation !== 'straight' && image.alphaRepresentation !== 'premultiplied') {
    throw new TerraImageComparisonError(label + ' alphaRepresentation must be straight or premultiplied');
  }
  if (image.alphaRepresentation === 'premultiplied' && image.colorSpace !== 'linear') {
    throw new TerraImageComparisonError(label + ' premultiplied RGB must use linear colorSpace');
  }

  const bytes = image.data instanceof Uint8Array || image.data instanceof Uint8ClampedArray;
  for (let index = 0; index < image.data.length; index += 1) {
    const value = image.data[index]!;
    if (!Number.isFinite(value) || (bytes ? value < 0 || value > 255 : value < 0 || value > 1)) {
      throw new TerraImageComparisonError(
        label + ' component ' + index + ' is outside its finite ' + (bytes ? '[0,255]' : '[0,1]') + ' range',
      );
    }
  }
  if (image.alphaRepresentation === 'premultiplied') {
    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      const offset = pixel * 4;
      const alpha = image.data[offset + 3]!;
      if (image.data[offset]! > alpha || image.data[offset + 1]! > alpha || image.data[offset + 2]! > alpha) {
        throw new TerraImageComparisonError(label + ' premultiplied RGB components must not exceed alpha');
      }
    }
  }
  return pixelCount;
}

function validateThresholds(value: TerraImageComparisonThresholds | undefined): TerraImageComparisonThresholds {
  if (value === undefined) return {};
  if (value === null || typeof value !== 'object') {
    throw new TerraImageComparisonError('thresholds must be an object');
  }
  for (const [name, threshold] of [
    ['maxMae', value.maxMae],
    ['maxRmse', value.maxRmse],
  ] as const) {
    if (threshold !== undefined && (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)) {
      throw new TerraImageComparisonError(name + ' must be finite and in [0,1]');
    }
  }
  if (value.minPsnrDb !== undefined &&
      (!Number.isFinite(value.minPsnrDb) || value.minPsnrDb < 0)) {
    throw new TerraImageComparisonError('minPsnrDb must be finite and nonnegative');
  }
  return Object.freeze({
    ...(value.maxMae === undefined ? {} : { maxMae: value.maxMae }),
    ...(value.maxRmse === undefined ? {} : { maxRmse: value.maxRmse }),
    ...(value.minPsnrDb === undefined ? {} : { minPsnrDb: value.minPsnrDb }),
  });
}

function toUnit(value: number, bytes: boolean): number {
  return bytes ? value / 255 : value;
}

function srgbToLinear(value: number): number {
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

function linearRgb(image: TerraRgbaImageView, pixelOffset: number, output: Float64Array): void {
  const bytes = image.data instanceof Uint8Array || image.data instanceof Uint8ClampedArray;
  const alpha = toUnit(image.data[pixelOffset + 3]!, bytes);
  if (alpha === 0) {
    output[0] = 0; output[1] = 0; output[2] = 0; output[3] = 0;
    return;
  }

  let red = toUnit(image.data[pixelOffset]!, bytes);
  let green = toUnit(image.data[pixelOffset + 1]!, bytes);
  let blue = toUnit(image.data[pixelOffset + 2]!, bytes);
  if (image.colorSpace === 'srgb') {
    red = srgbToLinear(red);
    green = srgbToLinear(green);
    blue = srgbToLinear(blue);
  }
  if (image.alphaRepresentation === 'premultiplied') {
    red /= alpha;
    green /= alpha;
    blue /= alpha;
  }
  output[0] = red; output[1] = green; output[2] = blue; output[3] = alpha;
}

export function createTerraLinearRgbaImageReader(
  image: TerraRgbaImageView,
  label = 'image',
): TerraLinearRgbaImageReader {
  const pixelCount = validateImage(image, label);
  return Object.freeze({
    width: image.width,
    height: image.height,
    pixelCount,
    readPixel(pixelIndex: number, output: Float64Array): void {
      if (!Number.isSafeInteger(pixelIndex) || pixelIndex < 0 || pixelIndex >= pixelCount) {
        throw new TerraImageComparisonError('pixelIndex is outside the image');
      }
      if (!(output instanceof Float64Array) || output.length < 4) {
        throw new TerraImageComparisonError('pixel output scratch must be a Float64Array with at least four elements');
      }
      linearRgb(image, pixelIndex * 4, output);
    },
  });
}

/**
 * Compare two aligned RGBA images numerically in linear light.
 *
 * Byte inputs are normalized by 255; Float32 inputs must already be normalized.
 * RGB is sRGB-decoded when declared, alpha stays linear. Premultiplied linear
 * input is unpremultiplied before comparison. No image resampling or alignment
 * is performed; dimensions must match exactly.
 */
export function compareTerraRgbaImages(
  reference: TerraRgbaImageView,
  candidate: TerraRgbaImageView,
  options: TerraImageComparisonOptions = {},
): TerraImageComparisonResult {
  if (options === null || typeof options !== 'object') {
    throw new TerraImageComparisonError('options must be an object');
  }
  const referenceReader = createTerraLinearRgbaImageReader(reference, 'reference');
  const candidateReader = createTerraLinearRgbaImageReader(candidate, 'candidate');
  const pixelCount = referenceReader.pixelCount;
  if (candidateReader.width !== referenceReader.width || candidateReader.height !== referenceReader.height ||
      candidateReader.pixelCount !== pixelCount) {
    throw new TerraImageComparisonError('reference and candidate dimensions must match exactly');
  }
  const thresholds = validateThresholds(options.thresholds);
  if (options.includeAlpha !== undefined && typeof options.includeAlpha !== 'boolean') {
    throw new TerraImageComparisonError('includeAlpha must be a boolean');
  }
  const includeAlpha = options.includeAlpha ?? false;

  const componentsPerPixel = includeAlpha ? 4 : 3;
  const componentCount = pixelCount * componentsPerPixel;
  let absoluteErrorSum = 0;
  let squaredErrorSum = 0;
  const left = new Float64Array(4);
  const right = new Float64Array(4);
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    referenceReader.readPixel(pixel, left);
    candidateReader.readPixel(pixel, right);
    for (let component = 0; component < componentsPerPixel; component += 1) {
      const difference = left[component]! - right[component]!;
      const absoluteError = Math.abs(difference);
      absoluteErrorSum += absoluteError;
      squaredErrorSum += difference * difference;
    }
  }

  const mae = absoluteErrorSum / componentCount;
  const mse = squaredErrorSum / componentCount;
  const rmse = Math.sqrt(mse);
  const psnrDb = mse === 0 ? Number.POSITIVE_INFINITY : 10 * Math.log10(1 / mse);
  const passesThresholds =
    (thresholds.maxMae === undefined || mae <= thresholds.maxMae) &&
    (thresholds.maxRmse === undefined || rmse <= thresholds.maxRmse) &&
    (thresholds.minPsnrDb === undefined || psnrDb >= thresholds.minPsnrDb);
  return Object.freeze({
    width: referenceReader.width,
    height: referenceReader.height,
    pixelCount,
    componentCount,
    alphaIncluded: includeAlpha,
    colorSpace: 'linear-light',
    alphaPolicy: 'alpha is linear; zero-alpha pixels contribute zero RGB; premultiplied linear RGB is unpremultiplied',
    mae,
    rmse,
    psnrDb,
    thresholds,
    passesThresholds,
  });
}
