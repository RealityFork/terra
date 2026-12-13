import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { transformGltfUv } from '../../gltf/materials/gltf-texture-transform.ts';
import type { GltfSamplerDescriptor } from '../../gltf/gltf-images.ts';

export const VIEWER_ALPHA_PICK_LIMITS = Object.freeze({
  maxTextureDimension: 8192,
  maxTexturePixels: 16 * 1024 * 1024,
  maxTriangleCount: 1_000_000,
});

export class ViewerAlphaPickingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerAlphaPickingError';
  }
}

/** CPU pixels must match the decoded image and sampler used by the material draw. */
export interface ViewerCpuAlphaTexture {
  readonly textureIndex: number;
  readonly width: number;
  readonly height: number;
  /** RGBA8 top-to-bottom rows, as returned by Canvas ImageData; only A is sampled. */
  readonly rgba: Uint8Array | Uint8ClampedArray;
  readonly sampler: GltfSamplerDescriptor;
}

export interface ViewerAlphaPickCandidate {
  /** Triangle ordinal in primitive.indices / 3 from the geometric picker. */
  readonly triangleIndex: number;
  /** Weights for that triangle's first, second and third indexed vertices. */
  readonly barycentric: readonly [number, number, number];
}

export type ViewerAlphaPickEvaluation =
  | { readonly state: 'hit'; readonly alpha: number; readonly alphaCutoff: number }
  | { readonly state: 'miss'; readonly alpha: number; readonly alphaCutoff: number; readonly reason: string }
  | { readonly state: 'unsupported'; readonly reason: string };

interface AlphaPickInput {
  readonly primitive: StaticPrimitive;
  readonly material: GltfMaterialDescriptor;
  readonly candidate: ViewerAlphaPickCandidate;
  /** CPU-decoded images keyed by glTF textures[] index. Missing pixels are unsupported. */
  readonly cpuTextures: ReadonlyMap<number, ViewerCpuAlphaTexture>;
}

class UnsupportedAlphaPick extends Error {}

function unsupported(reason: string): ViewerAlphaPickEvaluation {
  return Object.freeze({ state: 'unsupported', reason });
}

function validFinite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function component(
  values: ArrayLike<number>,
  index: number,
  label: string,
): number {
  const value = values[index];
  if (!validFinite(value)) throw new UnsupportedAlphaPick(label + ' contains a non-finite value');
  return value;
}

function validateTexture(texture: ViewerCpuAlphaTexture, expectedIndex: number): void {
  if (!texture || typeof texture !== 'object' || texture.textureIndex !== expectedIndex) {
    throw new UnsupportedAlphaPick('CPU base-color pixels do not match the material texture index');
  }
  if (!Number.isSafeInteger(texture.width) || !Number.isSafeInteger(texture.height) ||
      texture.width <= 0 || texture.height <= 0 ||
      texture.width > VIEWER_ALPHA_PICK_LIMITS.maxTextureDimension ||
      texture.height > VIEWER_ALPHA_PICK_LIMITS.maxTextureDimension) {
    throw new UnsupportedAlphaPick('CPU base-color image dimensions are invalid or exceed limits');
  }
  const pixels = texture.width * texture.height;
  if (!Number.isSafeInteger(pixels) || pixels > VIEWER_ALPHA_PICK_LIMITS.maxTexturePixels ||
      texture.rgba === null || typeof texture.rgba !== 'object' ||
      texture.rgba.byteLength !== pixels * 4) {
    throw new UnsupportedAlphaPick('CPU base-color RGBA pixels are missing, malformed, or over the pixel cap');
  }
  const effective = texture.sampler?.effective;
  if (!effective || typeof effective !== 'object' ||
      (effective.magFilter !== 9728 && effective.magFilter !== 9729) ||
      (effective.minFilter !== 9728 && effective.minFilter !== 9729) ||
      effective.magFilter !== effective.minFilter) {
    throw new UnsupportedAlphaPick('CPU alpha sampling supports only matching explicit nearest/linear non-mip filters');
  }
  if (![33071, 33648, 10497].includes(effective.wrapS) ||
      ![33071, 33648, 10497].includes(effective.wrapT)) {
    throw new UnsupportedAlphaPick('CPU alpha sampling does not support this wrap mode');
  }
}

function addressIndex(index: number, size: number, mode: number): number {
  if (mode === 33071) return Math.max(0, Math.min(size - 1, index));
  if (mode === 10497) return ((index % size) + size) % size;
  const period = size * 2;
  const mirrored = ((index % period) + period) % period;
  return mirrored < size ? mirrored : period - 1 - mirrored;
}

function sampleAlpha(texture: ViewerCpuAlphaTexture, uv: readonly [number, number]): number {
  const sampler = texture.sampler.effective;
  const sampleTexel = (x: number, y: number): number => {
    const ix = addressIndex(x, texture.width, sampler.wrapS);
    const iy = addressIndex(y, texture.height, sampler.wrapT);
    return texture.rgba[(iy * texture.width + ix) * 4 + 3]! / 255;
  };
  if (sampler.magFilter === 9728) {
    const x = sampler.wrapS === 33071
      ? Math.min(texture.width - 1, Math.floor(Math.min(1, Math.max(0, uv[0])) * texture.width))
      : Math.floor(uv[0] * texture.width);
    const y = sampler.wrapT === 33071
      ? Math.min(texture.height - 1, Math.floor(Math.min(1, Math.max(0, uv[1])) * texture.height))
      : Math.floor(uv[1] * texture.height);
    return sampleTexel(x, y);
  }

  const u = sampler.wrapS === 33071 ? Math.min(1, Math.max(0, uv[0])) : uv[0];
  const v = sampler.wrapT === 33071 ? Math.min(1, Math.max(0, uv[1])) : uv[1];
  const x = u * texture.width - 0.5;
  const y = v * texture.height - 0.5;
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const tx = x - x0, ty = y - y0;
  const top = sampleTexel(x0, y0) * (1 - tx) + sampleTexel(x0 + 1, y0) * tx;
  const bottom = sampleTexel(x0, y0 + 1) * (1 - tx) + sampleTexel(x0 + 1, y0 + 1) * tx;
  return top * (1 - ty) + bottom * ty;
}

/**
 * Evaluate one already-found geometric candidate against glTF alpha semantics.
 *
 * OPAQUE is an unconditional hit. MASK multiplies baseColorFactor.a, interpolated
 * COLOR_0 alpha (or 1 when absent), and the CPU sampled base-color texture alpha,
 * then applies alphaCutoff. BLEND is unsupported because a meaningful pick threshold
 * depends on the viewer's compositing policy. The caller must continue to farther
 * geometric candidates after state='miss'. This helper does not decode images,
 * read GPU textures back, find geometry hits, or handle skin/morph deformation.
 */
export function evaluateViewerAlphaPickCandidate(input: AlphaPickInput): ViewerAlphaPickEvaluation {
  try {
    if (input === null || typeof input !== 'object' ||
        !input.primitive || !input.material || !input.candidate ||
        !input.cpuTextures || typeof input.cpuTextures.get !== 'function') {
      throw new UnsupportedAlphaPick('primitive, material, geometric candidate, and CPU texture map are required');
    }
    const mode = input.material.parameters?.alphaMode;
    if (mode === 'OPAQUE') return Object.freeze({ state: 'hit', alpha: 1, alphaCutoff: 0 });
    if (mode !== 'MASK') {
      throw new UnsupportedAlphaPick('BLEND alpha picking requires an explicit compositing threshold policy');
    }
    const primitive = input.primitive;
    const indices = primitive.indices;
    const vertexCount = primitive.positions.length / 3;
    if (primitive.positions.length % 3 !== 0 || !Number.isSafeInteger(vertexCount) ||
        !Number.isSafeInteger(input.candidate.triangleIndex) ||
        input.candidate.triangleIndex < 0 ||
        input.candidate.triangleIndex >= indices.length / 3 ||
        indices.length % 3 !== 0 ||
        indices.length / 3 > VIEWER_ALPHA_PICK_LIMITS.maxTriangleCount) {
      throw new UnsupportedAlphaPick('primitive or candidate triangle is malformed or exceeds limits');
    }
    const weights = input.candidate.barycentric;
    if (!Array.isArray(weights) || weights.length !== 3 ||
        weights.some(value => !validFinite(value) || value < -1e-8 || value > 1 + 1e-8) ||
        Math.abs(weights[0]! + weights[1]! + weights[2]! - 1) > 1e-6) {
      throw new UnsupportedAlphaPick('candidate barycentric weights are invalid');
    }

    const indexOffset = input.candidate.triangleIndex * 3;
    const vertices = [
      component(indices, indexOffset, 'indices'),
      component(indices, indexOffset + 1, 'indices'),
      component(indices, indexOffset + 2, 'indices'),
    ];
    if (vertices.some(index => !Number.isSafeInteger(index) || index < 0 || index >= vertexCount)) {
      throw new UnsupportedAlphaPick('candidate triangle references an invalid vertex');
    }

    const color = primitive.attributes.COLOR_0;
    let vertexAlpha = 1;
    if (color) {
      if ((color.componentsPerElement !== 3 && color.componentsPerElement !== 4) ||
          color.count !== vertexCount ||
          color.values.length !== vertexCount * color.componentsPerElement) {
        throw new UnsupportedAlphaPick('COLOR_0 must be a complete VEC3 or VEC4 stream');
      }
      if (color.componentsPerElement === 4) {
        vertexAlpha = 0;
        for (let corner = 0; corner < 3; corner += 1) {
          const value = component(color.values, vertices[corner]! * 4 + 3, 'COLOR_0 alpha');
          if (value < 0 || value > 1) throw new UnsupportedAlphaPick('COLOR_0 alpha must be in [0, 1]');
          vertexAlpha += weights[corner]! * value;
        }
      }
    }

    const parameters = input.material.parameters;
    const factor = parameters.pbrMetallicRoughness.baseColorFactor[3];
    const cutoff = parameters.alphaCutoff;
    if (!validFinite(factor) || factor < 0 || factor > 1 ||
        !validFinite(cutoff) || cutoff < 0 || cutoff > 1) {
      throw new UnsupportedAlphaPick('material base-color alpha or alphaCutoff is invalid');
    }

    let textureAlpha = 1;
    const info = input.material.textures.baseColor;
    if (info) {
      const texture = input.cpuTextures.get(info.index);
      if (!texture) throw new UnsupportedAlphaPick('CPU base-color texture pixels are unavailable');
      validateTexture(texture, info.index);
      const semantic = 'TEXCOORD_' + info.texCoord;
      const uvAttribute = primitive.attributes[semantic];
      if (!uvAttribute || uvAttribute.componentsPerElement !== 2 ||
          uvAttribute.count !== vertexCount || uvAttribute.values.length !== vertexCount * 2) {
        throw new UnsupportedAlphaPick('primitive is missing the material-selected ' + semantic + ' stream');
      }
      let u = 0, v = 0;
      for (let corner = 0; corner < 3; corner += 1) {
        const vertex = vertices[corner]!;
        const weight = weights[corner]!;
        u += weight * component(uvAttribute.values, vertex * 2, semantic + ' U');
        v += weight * component(uvAttribute.values, vertex * 2 + 1, semantic + ' V');
      }
      const transform = info.textureTransform ?? {
        offset: [0, 0] as const,
        rotation: 0,
        scale: [1, 1] as const,
        texCoord: info.texCoord,
        transformed: false,
      };
      const transformedUv = transformGltfUv([u, v], transform);
      textureAlpha = sampleAlpha(texture, transformedUv);
    }

    const alpha = factor * vertexAlpha * textureAlpha;
    if (!Number.isFinite(alpha)) throw new UnsupportedAlphaPick('computed candidate alpha is not finite');
    if (alpha < cutoff) {
      return Object.freeze({ state: 'miss', alpha, alphaCutoff: cutoff, reason: 'below MASK alphaCutoff' });
    }
    return Object.freeze({ state: 'hit', alpha, alphaCutoff: cutoff });
  } catch (error) {
    return unsupported(error instanceof Error ? error.message : String(error));
  }
}
