import {
  createTerraLinearRgbaImageReader,
  TERRA_IMAGE_COMPARISON_POLICY,
  TerraImageComparisonError,
  type TerraRgbaImageView,
} from './image-comparison.ts';

export type TerraImageDifferenceChannel = 'red' | 'green' | 'blue' | 'luma' | 'max' | 'alpha';
export type TerraImageDifferenceAlphaPolicy = 'ignore' | 'include';

export interface TerraImageDifferenceHeatmapOptions {
  /** Positive linear-light absolute error mapped to full grayscale intensity. */
  readonly scale: number;
  readonly channel: TerraImageDifferenceChannel;
  /** When include, alpha error is max-combined with the selected non-alpha channel. */
  readonly alpha: TerraImageDifferenceAlphaPolicy;
}

export const TERRA_IMAGE_DIFFERENCE_HEATMAP_POLICY = Object.freeze({
  scale: 'displayIntensity = clamp(linearAbsoluteError / scale, 0, 1)',
  channels: 'red/green/blue select one linear RGB component; luma uses Rec.709 linear weights; max selects maximum RGB component error',
  alpha: 'ignore excludes alpha; include max-combines linear alpha error with the selected RGB metric; alpha channel requires include',
  output: 'opaque grayscale RGBA8; grayscale byte is sRGB encoding of the normalized linear error; no resampling',
  memory: 'allocates one width*height*4 Uint8Array and two reusable four-component scratch arrays; inherits the image comparison pixel cap',
  quality: 'visualization of numeric error only; no perceptual metric or quality guarantee',
});

export class TerraImageDifferenceHeatmapError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'TerraImageDifferenceHeatmapError';
  }
}

function validateOptions(options: TerraImageDifferenceHeatmapOptions): void {
  if (options === null || typeof options !== 'object') {
    throw new TerraImageDifferenceHeatmapError('options must be an object');
  }
  if (!Number.isFinite(options.scale) || options.scale <= 0) {
    throw new TerraImageDifferenceHeatmapError('scale must be finite and greater than zero');
  }
  if (options.channel !== 'red' && options.channel !== 'green' &&
      options.channel !== 'blue' && options.channel !== 'luma' &&
      options.channel !== 'max' && options.channel !== 'alpha') {
    throw new TerraImageDifferenceHeatmapError('channel is not supported');
  }
  if (options.alpha !== 'ignore' && options.alpha !== 'include') {
    throw new TerraImageDifferenceHeatmapError('alpha must be ignore or include');
  }
  if (options.channel === 'alpha' && options.alpha !== 'include') {
    throw new TerraImageDifferenceHeatmapError('alpha channel requires alpha: include');
  }
}

function linearToSrgb(value: number): number {
  return value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055;
}

function selectedError(
  reference: Float64Array,
  candidate: Float64Array,
  options: TerraImageDifferenceHeatmapOptions,
): number {
  let error: number;
  switch (options.channel) {
    case 'red': error = Math.abs(reference[0]! - candidate[0]!); break;
    case 'green': error = Math.abs(reference[1]! - candidate[1]!); break;
    case 'blue': error = Math.abs(reference[2]! - candidate[2]!); break;
    case 'luma': {
      const left = 0.2126 * reference[0]! + 0.7152 * reference[1]! + 0.0722 * reference[2]!;
      const right = 0.2126 * candidate[0]! + 0.7152 * candidate[1]! + 0.0722 * candidate[2]!;
      error = Math.abs(left - right);
      break;
    }
    case 'max':
      error = Math.max(
        Math.abs(reference[0]! - candidate[0]!),
        Math.abs(reference[1]! - candidate[1]!),
        Math.abs(reference[2]! - candidate[2]!),
      );
      break;
    case 'alpha':
      error = Math.abs(reference[3]! - candidate[3]!);
      break;
  }
  if (options.alpha === 'include' && options.channel !== 'alpha') {
    error = Math.max(error, Math.abs(reference[3]! - candidate[3]!));
  }
  return error;
}

/**
 * Create a bounded diagnostic heatmap from two aligned RGBA images.
 *
 * Source RGB and alpha are decoded with the exact same rules as image-comparison:
 * linear-light RGB, alpha handling, zero-alpha convention, and validation. The
 * output is grayscale RGBA8 with opaque alpha; RGB bytes are sRGB encoded from
 * the normalized linear error.
 */
export function createTerraRgbaDifferenceHeatmap(
  reference: TerraRgbaImageView,
  candidate: TerraRgbaImageView,
  options: TerraImageDifferenceHeatmapOptions,
): Uint8Array {
  validateOptions(options);
  try {
    const referenceReader = createTerraLinearRgbaImageReader(reference, 'reference');
    const candidateReader = createTerraLinearRgbaImageReader(candidate, 'candidate');
    if (candidateReader.width !== referenceReader.width || candidateReader.height !== referenceReader.height ||
        candidateReader.pixelCount !== referenceReader.pixelCount) {
      throw new TerraImageComparisonError('reference and candidate dimensions must match exactly');
    }
    const pixelCount = referenceReader.pixelCount;
    if (pixelCount > TERRA_IMAGE_COMPARISON_POLICY.maximumPixelCount ||
        pixelCount > Math.floor(0xffffffff / 4)) {
      throw new TerraImageDifferenceHeatmapError('heatmap pixel count exceeds the bounded output capacity');
    }
    const output = new Uint8Array(pixelCount * 4);
    const referencePixel = new Float64Array(4);
    const candidatePixel = new Float64Array(4);
    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      referenceReader.readPixel(pixel, referencePixel);
      candidateReader.readPixel(pixel, candidatePixel);
      const error = selectedError(referencePixel, candidatePixel, options);
      const normalized = Math.min(Math.max(error / options.scale, 0), 1);
      const encoded = Math.round(linearToSrgb(normalized) * 255);
      const offset = pixel * 4;
      output[offset] = encoded;
      output[offset + 1] = encoded;
      output[offset + 2] = encoded;
      output[offset + 3] = 255;
    }
    return output;
  } catch (error) {
    if (error instanceof TerraImageDifferenceHeatmapError) throw error;
    throw new TerraImageDifferenceHeatmapError(
      error instanceof Error ? error.message : String(error),
      { cause: error },
    );
  }
}
