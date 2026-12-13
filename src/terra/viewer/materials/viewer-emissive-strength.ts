import { gltfEmissiveStrengthToF32 } from '../../gltf/materials/gltf-emissive-strength.ts';

export function packViewerEmissiveFactor(
  factor: ArrayLike<number>,
  strength: unknown,
): Float32Array {
  if (!factor || factor.length !== 3) {
    throw new Error('Viewer emissiveFactor must contain exactly three components.');
  }
  const packed = new Float32Array(4);
  for (let index = 0; index < 3; index += 1) {
    const value = factor[index];
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
      throw new Error(`Viewer emissiveFactor[${index}] must be finite and in [0, 1].`);
    }
    packed[index] = Math.fround(value);
  }
  packed[3] = gltfEmissiveStrengthToF32(strength);
  return packed;
}
