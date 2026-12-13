import { packTerraSpecularIblViewerDiffuseUniforms } from '../../lighting/environment/specular-ibl-viewer-runtime.ts';

/** Maximum absolute raw radiance SH coefficient; higher inputs fail before GPU upload. */
export const TERRA_STATIC_DIFFUSE_SH_MAX_ABS_COEFFICIENT = 65_504;

/**
 * Snapshot nine interleaved RGB raw-radiance coefficients in Terra's Y-up real
 * spherical-harmonics order and pack the existing 160-byte viewer uniform.
 * Negative coefficients are valid. null disables IBL and returns zero payload.
 * The fixed payload cap is logical and does not bound physical CPU/GPU memory.
 */
export function packTerraStaticDiffuseSh(coefficients: Float32Array | Float64Array | null): Float32Array {
  if (coefficients === null) {
    return packTerraSpecularIblViewerDiffuseUniforms(new Float32Array(27), false);
  }
  if (!(coefficients instanceof Float32Array || coefficients instanceof Float64Array) || coefficients.length !== 27) {
    throw new TypeError('Diffuse environment SH must be a Float32Array or Float64Array of exactly 27 RGB coefficients or null');
  }
  const snapshot = coefficients.slice();
  for (const value of snapshot) {
    if (!Number.isFinite(value) || Math.abs(value) > TERRA_STATIC_DIFFUSE_SH_MAX_ABS_COEFFICIENT) {
      throw new RangeError('Diffuse environment SH coefficients must be finite and within [-65504, 65504]');
    }
  }
  // Validate the original precision before rounding to the GPU f32 format.
  const rgb = new Float32Array(snapshot);
  const packed = packTerraSpecularIblViewerDiffuseUniforms(rgb, true);
  // Only L0 contributes for a constant environment. The other SH bands remain available for arbitrary probes.
  packed[37] = Number(rgb.subarray(3).every(value => value === 0));
  return packed;
}
