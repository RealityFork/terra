/**
 * Convert caller-provided per-pixel motion in pixel units into normalized
 * previous-frame UVs for the temporal radiance filter.
 *
 * This does not estimate motion, reproject world positions, or validate
 * occlusion. Vectors are current-pixel-center to previous-frame displacement;
 * +X points right and +Y points down. Out-of-bounds UVs are preserved so the
 * temporal filter can reject them.
 */
export const TERRA_TEMPORAL_REPROJECTION_MAX_PIXELS = 4_194_304;

export function createTerraTemporalHistoryUvFromMotion(
  width: number,
  height: number,
  motionPixels: Float32Array,
): Float32Array {
  if (!Number.isSafeInteger(width) || width < 1 ||
      !Number.isSafeInteger(height) || height < 1) {
    throw new RangeError('width and height must be positive safe integers');
  }
  const pixelCount = width * height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_TEMPORAL_REPROJECTION_MAX_PIXELS) {
    throw new RangeError(
      'pixel count exceeds ' + TERRA_TEMPORAL_REPROJECTION_MAX_PIXELS,
    );
  }
  if (!(motionPixels instanceof Float32Array) || motionPixels.length !== pixelCount * 2) {
    throw new RangeError('motionPixels must contain two Float32 pixel displacements per pixel');
  }

  const historyUv = new Float32Array(pixelCount * 2);
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    const x = pixel % width;
    const y = Math.floor(pixel / width);
    const motionX = motionPixels[pixel * 2]!;
    const motionY = motionPixels[pixel * 2 + 1]!;
    if (!Number.isFinite(motionX) || !Number.isFinite(motionY)) {
      throw new RangeError('motionPixels must contain only finite values');
    }

    // Keep the pixel-center and arithmetic in f32, matching the Float32 UV
    // buffer consumed by the temporal GPU pass.
    const previousCenterX = Math.fround(Math.fround(x + 0.5) + motionX);
    const previousCenterY = Math.fround(Math.fround(y + 0.5) + motionY);
    const u = Math.fround(previousCenterX / width);
    const v = Math.fround(previousCenterY / height);
    if (!Number.isFinite(u) || !Number.isFinite(v)) {
      throw new RangeError('motionPixels produce a non-finite history UV');
    }
    historyUv[pixel * 2] = u;
    historyUv[pixel * 2 + 1] = v;
  }
  return historyUv;
}
