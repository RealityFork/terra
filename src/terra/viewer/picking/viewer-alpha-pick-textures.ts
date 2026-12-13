import {
  resolveGltfMaterialDescriptors,
  type GltfMaterialDescriptor,
  type GltfMaterialDocument,
} from '../../gltf/materials/gltf-materials.ts';
import {
  GltfImageError,
  resolveGltfTextureImages,
  type GltfImageDocument,
  type GltfImageOptions,
  type GltfSamplerDescriptor,
} from '../../gltf/gltf-images.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  VIEWER_ALPHA_PICK_LIMITS,
  type ViewerCpuAlphaTexture,
} from './viewer-alpha-aware-picking.ts';

export const VIEWER_ALPHA_PICK_TEXTURE_LIMITS = Object.freeze({
  maxImageBytes: 32 * 1024 * 1024,
  maxTextureCount: 256,
});

export interface ViewerAlphaPickCanvasContext {
  drawImage(image: ImageBitmap, dx: number, dy: number): void;
  getImageData(sx: number, sy: number, sw: number, sh: number): { readonly data: Uint8ClampedArray };
}

export interface ViewerAlphaPickCanvas {
  width: number;
  height: number;
  getContext(
    contextId: '2d',
    options?: { readonly willReadFrequently?: boolean },
  ): ViewerAlphaPickCanvasContext | null;
}

export type ViewerAlphaPickCanvasFactory = () => ViewerAlphaPickCanvas;

export interface ViewerAlphaPickTextureDecodeInput {
  readonly document: GltfImageDocument & GltfMaterialDocument;
  /** Resolved embedded GLB BIN buffer in document.buffers[] order. */
  readonly buffers: readonly Uint8Array[];
  /** Imported mesh-local primitives in the same material/index convention as descriptors. */
  readonly primitives: readonly StaticPrimitive[];
}

export interface ViewerAlphaPickTextureDecodeOptions {
  readonly maxImageBytes?: number;
  readonly maxDimension?: number;
  readonly maxPixelsPerImage?: number;
  /** Aggregate cap across unique decoded base-color images; 4 bytes/pixel are retained. */
  readonly maxTotalPixels?: number;
  readonly maxTextureCount?: number;
  readonly textureTransformHandling?: 'reject' | 'external';
  readonly createImageBitmap?: GltfImageOptions['createImageBitmap'];
  readonly createCanvas?: ViewerAlphaPickCanvasFactory;
}

export interface ViewerAlphaPickTextureSet {
  /** CPU pixels keyed by original glTF textures[] index; shared-image entries share one RGBA array. */
  readonly textures: ReadonlyMap<number, ViewerCpuAlphaTexture>;
  /** Clears the returned lookup map; returned arrays must also be dropped by the caller. Idempotent. */
  dispose(): void;
}

export class ViewerAlphaPickTextureDecodeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerAlphaPickTextureDecodeError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new ViewerAlphaPickTextureDecodeError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new ViewerAlphaPickTextureDecodeError(label + ' must be an array');
  return value;
}

function checkedLimit(value: number | undefined, fallback: number, hardCap: number, label: string): number {
  const resolved = value ?? fallback;
  if (!Number.isSafeInteger(resolved) || resolved <= 0 || resolved > hardCap) {
    throw new ViewerAlphaPickTextureDecodeError(label + ' must be a positive safe integer <= ' + hardCap);
  }
  return resolved;
}

function textureSampler(
  document: GltfImageDocument & GltfMaterialDocument,
  textureIndex: number,
): GltfSamplerDescriptor {
  const textures = array(document.textures, 'textures');
  const samplers = document.samplers === undefined ? [] : array(document.samplers, 'samplers');
  const texture = object(textures[textureIndex], 'textures[' + textureIndex + ']');
  const samplerIndex = texture.sampler;
  if (samplerIndex === undefined) {
    throw new ViewerAlphaPickTextureDecodeError(
      'base-color texture ' + textureIndex + ' omits sampler filters; automatic/mip sampling is unsupported for CPU picking',
    );
  }
  if (typeof samplerIndex !== 'number' || !Number.isSafeInteger(samplerIndex) || samplerIndex < 0) {
    throw new ViewerAlphaPickTextureDecodeError('textures[' + textureIndex + '].sampler is invalid');
  }
  const sampler = object(samplers[samplerIndex], 'samplers[' + samplerIndex + ']');
  const magFilter = sampler.magFilter;
  const minFilter = sampler.minFilter;
  if ((magFilter !== 9728 && magFilter !== 9729) ||
      (minFilter !== 9728 && minFilter !== 9729) ||
      magFilter !== minFilter) {
    throw new ViewerAlphaPickTextureDecodeError(
      'base-color texture ' + textureIndex + ' requires matching explicit nearest or linear non-mip filters',
    );
  }
  const wrapS = sampler.wrapS ?? 10497;
  const wrapT = sampler.wrapT ?? 10497;
  if (![33071, 33648, 10497].includes(wrapS as number) ||
      ![33071, 33648, 10497].includes(wrapT as number)) {
    throw new ViewerAlphaPickTextureDecodeError('base-color sampler wrap mode is unsupported for CPU picking');
  }
  return {
    source: {
      magFilter: magFilter as number,
      minFilter: minFilter as number,
      ...(sampler.wrapS === undefined ? {} : { wrapS: wrapS as number }),
      ...(sampler.wrapT === undefined ? {} : { wrapT: wrapT as number }),
    },
    effective: {
      magFilter: magFilter as 9728 | 9729,
      minFilter: minFilter as 9728 | 9729,
      wrapS: wrapS as 33071 | 33648 | 10497,
      wrapT: wrapT as 33071 | 33648 | 10497,
    },
  };
}

function defaultCanvasFactory(): ViewerAlphaPickCanvas {
  if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
    throw new ViewerAlphaPickTextureDecodeError('HTML canvas is unavailable; inject a 2D canvas factory');
  }
  return document.createElement('canvas') as unknown as ViewerAlphaPickCanvas;
}

function validateMaskMaterialUvStreams(
  primitives: readonly StaticPrimitive[],
  materials: readonly GltfMaterialDescriptor[],
): Set<number> {
  const referencedTextures = new Set<number>();
  for (const primitive of primitives) {
    const material = primitive.materialIndex === undefined
      ? undefined
      : materials[primitive.materialIndex];
    if (!material || material.parameters.alphaMode !== 'MASK') continue;
    const info = material.textures.baseColor;
    if (!info) continue;
    const semantic = 'TEXCOORD_' + info.texCoord;
    const uv = primitive.attributes[semantic];
    const vertexCount = primitive.positions.length / 3;
    if (!uv || uv.componentsPerElement !== 2 || uv.count !== vertexCount ||
        uv.values.length !== vertexCount * 2) {
      throw new ViewerAlphaPickTextureDecodeError(
        'MASK primitive ' + primitive.meshIndex + '/' + primitive.primitiveIndex +
        ' is missing its effective material UV stream ' + semantic,
      );
    }
    referencedTextures.add(info.index);
  }
  return referencedTextures;
}

/**
 * Decode only embedded PNG/JPEG images used by selected MASK base-color materials.
 * No GPU texture/readback is involved. CPU RGBA arrays are capped to 64 MiB total
 * and shared when multiple glTF texture entries refer to one image. Unsupported
 * samplers, external URIs, formats, transforms, or UV streams reject before or
 * during resolution; all decoded ImageBitmaps are closed and temporary canvases
 * are reset on every exit path.
 */
export async function decodeViewerAlphaPickTextures(
  input: ViewerAlphaPickTextureDecodeInput,
  options: ViewerAlphaPickTextureDecodeOptions = {},
): Promise<ViewerAlphaPickTextureSet> {
  if (input === null || typeof input !== 'object' || options === null ||
      typeof options !== 'object' || Array.isArray(options) ||
      !Array.isArray(input.primitives) || !Array.isArray(input.buffers)) {
    throw new ViewerAlphaPickTextureDecodeError('input/options shape is invalid');
  }
  const maxImageBytes = checkedLimit(
    options.maxImageBytes,
    VIEWER_ALPHA_PICK_TEXTURE_LIMITS.maxImageBytes,
    VIEWER_ALPHA_PICK_TEXTURE_LIMITS.maxImageBytes,
    'maxImageBytes',
  );
  const maxDimension = checkedLimit(
    options.maxDimension,
    VIEWER_ALPHA_PICK_LIMITS.maxTextureDimension,
    VIEWER_ALPHA_PICK_LIMITS.maxTextureDimension,
    'maxDimension',
  );
  const maxPixelsPerImage = checkedLimit(
    options.maxPixelsPerImage,
    VIEWER_ALPHA_PICK_LIMITS.maxTexturePixels,
    VIEWER_ALPHA_PICK_LIMITS.maxTexturePixels,
    'maxPixelsPerImage',
  );
  const maxTotalPixels = checkedLimit(
    options.maxTotalPixels,
    VIEWER_ALPHA_PICK_LIMITS.maxTexturePixels,
    VIEWER_ALPHA_PICK_LIMITS.maxTexturePixels,
    'maxTotalPixels',
  );
  const maxTextureCount = checkedLimit(
    options.maxTextureCount,
    VIEWER_ALPHA_PICK_TEXTURE_LIMITS.maxTextureCount,
    VIEWER_ALPHA_PICK_TEXTURE_LIMITS.maxTextureCount,
    'maxTextureCount',
  );

  const document = object(input.document, 'glTF document');
  const descriptors = resolveGltfMaterialDescriptors(
    input.document,
    Array.isArray(document.textures) ? document.textures.length : 0,
    { textureTransformHandling: options.textureTransformHandling ?? 'external' },
  );
  const referenced = validateMaskMaterialUvStreams(input.primitives, descriptors.materials);
  if (referenced.size === 0) return { textures: new Map(), dispose() {} };
  if (referenced.size > maxTextureCount) {
    throw new ViewerAlphaPickTextureDecodeError(
      'selected MASK materials reference ' + referenced.size + ' textures, above maxTextureCount ' + maxTextureCount,
    );
  }

  const allTextures = array(document.textures, 'textures');
  const allImages = array(document.images, 'images');
  const originalTextureIndexes = [...referenced].sort((a, b) => a - b);
  const localImageBySource = new Map<number, number>();
  const originalImageIndexes: number[] = [];
  const subsetTextures = originalTextureIndexes.map(textureIndex => {
    textureSampler(input.document, textureIndex);
    const texture = object(allTextures[textureIndex], 'textures[' + textureIndex + ']');
    const imageIndex = texture.source;
    if (typeof imageIndex !== 'number' || !Number.isSafeInteger(imageIndex) ||
        imageIndex < 0 || imageIndex >= allImages.length) {
      throw new ViewerAlphaPickTextureDecodeError('textures[' + textureIndex + '].source is invalid');
    }
    let localImageIndex = localImageBySource.get(imageIndex);
    if (localImageIndex === undefined) {
      localImageIndex = originalImageIndexes.length;
      originalImageIndexes.push(imageIndex);
      localImageBySource.set(imageIndex, localImageIndex);
    }
    return { ...texture, source: localImageIndex };
  });

  const subsetDocument = {
    ...document,
    images: originalImageIndexes.map(index => allImages[index]),
    textures: subsetTextures,
  } as GltfImageDocument & GltfMaterialDocument;

  let resolution: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  const cpuTextures = new Map<number, ViewerCpuAlphaTexture>();
  try {
    resolution = await resolveGltfTextureImages(subsetDocument, input.buffers, {
      maxImageBytes,
      maxDimension,
      maxPixels: maxPixelsPerImage,
      maxTotalPixels,
      createImageBitmap: options.createImageBitmap,
    });
    const pixelsByImage = new Map<number, Uint8ClampedArray>();
    const createCanvas = options.createCanvas ?? defaultCanvasFactory;
    for (let localTextureIndex = 0; localTextureIndex < resolution.textures.length; localTextureIndex += 1) {
      const decodedTexture = resolution.textures[localTextureIndex]!;
      const originalTextureIndex = originalTextureIndexes[localTextureIndex]!;
      let rgba = pixelsByImage.get(decodedTexture.imageIndex);
      if (rgba === undefined) {
        let canvas: ViewerAlphaPickCanvas | undefined;
        try {
          canvas = createCanvas();
          canvas.width = decodedTexture.image.width;
          canvas.height = decodedTexture.image.height;
          const context = canvas.getContext('2d', { willReadFrequently: true });
          if (!context) throw new ViewerAlphaPickTextureDecodeError('2D canvas context is unavailable');
          context.drawImage(decodedTexture.image, 0, 0);
          const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
          if (!(imageData.data instanceof Uint8ClampedArray) ||
              imageData.data.byteLength !== canvas.width * canvas.height * 4) {
            throw new ViewerAlphaPickTextureDecodeError('canvas returned malformed RGBA8 pixels');
          }
          rgba = imageData.data;
          pixelsByImage.set(decodedTexture.imageIndex, rgba);
        } finally {
          if (canvas) {
            canvas.width = 0;
            canvas.height = 0;
          }
        }
      }
      cpuTextures.set(originalTextureIndex, Object.freeze({
        textureIndex: originalTextureIndex,
        width: decodedTexture.image.width,
        height: decodedTexture.image.height,
        rgba,
        sampler: decodedTexture.sampler,
      }));
    }
    let disposed = false;
    return {
      textures: cpuTextures,
      dispose() {
        if (disposed) return;
        disposed = true;
        cpuTextures.clear();
        pixelsByImage.clear();
      },
    };
  } catch (error) {
    cpuTextures.clear();
    if (error instanceof ViewerAlphaPickTextureDecodeError) throw error;
    const detail = error instanceof Error ? error.message : String(error);
    if (error instanceof GltfImageError) {
      throw new ViewerAlphaPickTextureDecodeError(detail);
    }
    throw new ViewerAlphaPickTextureDecodeError('CPU base-color image decode failed: ' + detail);
  } finally {
    resolution?.dispose();
  }
}
