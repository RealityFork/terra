import type { GltfTextureTransformGpuInputs } from '../../gltf/materials/gltf-texture-transform.ts';

export const TERRA_VIEWER_BASE_COLOR_UV_UNIFORM_BYTES = 32;

export function packViewerBaseColorUvTransform(
  transform?: GltfTextureTransformGpuInputs | null,
  allowTexCoord1 = false,
): Float32Array {
  const offset = transform?.offset ?? [0, 0];
  const scale = transform?.scale ?? [1, 1];
  const rotation = transform?.rotation ?? 0;
  const texCoord = transform?.texCoord ?? 0;
  if (texCoord !== 0 && !(allowTexCoord1 && texCoord === 1)) {
    throw new RangeError(allowTexCoord1 ? 'viewer baseColorTexture transform supports TEXCOORD_0 or TEXCOORD_1' : 'viewer baseColorTexture transform supports TEXCOORD_0 only');
  }
  if (![offset[0], offset[1], scale[0], scale[1], rotation].every(Number.isFinite)) {
    throw new RangeError('viewer baseColorTexture transform values must be finite');
  }

  const cosine = Math.cos(rotation);
  const sine = Math.sin(rotation);
  const rows = [
    cosine * scale[0], -sine * scale[1], offset[0], texCoord,
    sine * scale[0], cosine * scale[1], offset[1], 0,
  ].map((value) => value === 0 ? 0 : value);
  const values = new Float32Array(rows);
  for (let i = 0; i < values.length; i += 1) {
    if (!Number.isFinite(values[i]!)) {
      throw new RangeError('viewer baseColorTexture transform must fit in Float32 uniforms');
    }
  }
  return values;
}
