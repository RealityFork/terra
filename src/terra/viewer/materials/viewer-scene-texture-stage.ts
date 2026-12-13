import { retainTextureUploadForRequest, uploadImageBitmap, uploadImageBitmapWithMipmaps, type TerraTexture } from '../../materials/texture.ts';
import type { GltfTextureImageDescriptor } from '../../gltf/gltf-images.ts';

export interface ViewerSceneTextureStageOptions {
  readonly device: GPUDevice;
  readonly getResolvedTextures: () => readonly GltfTextureImageDescriptor[] | undefined;
  readonly isCurrentRequest: () => boolean;
}
export interface ViewerSceneTextureStageFactories {
  readonly upload: typeof uploadImageBitmap;
  readonly uploadWithMipmaps: typeof uploadImageBitmapWithMipmaps;
}

function createFallbackWhiteTexture(device: GPUDevice): TerraTexture {
  const texture = device.createTexture({
    label: 'Terra white base color fallback',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'rgba8unorm-srgb',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  try {
    device.queue.writeTexture(
      { texture },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    const sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });
    let destroyed = false;
    return {
      texture,
      view: texture.createView({ baseMipLevel: 0, mipLevelCount: 1 }),
      sampler,
      format: 'rgba8unorm-srgb',
      mipLevelCount: 1,
      destroy() {
        if (destroyed) return;
        destroyed = true;
        texture.destroy();
      },
    };
  } catch (error) {
    texture.destroy();
    throw error;
  }
}

function createFallbackNormalTexture(device: GPUDevice): TerraTexture {
  const texture = device.createTexture({
    label: 'Terra neutral normal fallback',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    mipLevelCount: 1,
    sampleCount: 1,
    dimension: '2d',
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  try {
    device.queue.writeTexture(
      { texture },
      new Uint8Array([128, 128, 255, 255]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    const sampler = device.createSampler({
      magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'nearest',
      addressModeU: 'repeat', addressModeV: 'repeat',
    });
    let destroyed = false;
    return {
      texture, view: texture.createView({ baseMipLevel: 0, mipLevelCount: 1 }),
      sampler, format: 'rgba8unorm', mipLevelCount: 1,
      destroy() {
        if (destroyed) return;
        destroyed = true;
        texture.destroy();
      },
    };
  } catch (error) {
    texture.destroy();
    throw error;
  }
}

/** Stages request-owned textures. The caller commits or destroys the exposed set. */
export function createViewerSceneTextureStage(options: ViewerSceneTextureStageOptions,
  factories: ViewerSceneTextureStageFactories = { upload: uploadImageBitmap, uploadWithMipmaps: uploadImageBitmapWithMipmaps }) {
  const { device } = options;
  const pendingTextures = new Set<TerraTexture>();
  const csmMaskTextureBindings = new Map<number, TerraTexture>();
  const textureResources = new Map<string, Promise<TerraTexture>>();
  const getTexture = async (
    textureIndex: number,
    colorSpace: 'srgb' | 'linear',
  ): Promise<TerraTexture> => {
    const cacheKey = `${colorSpace}:${textureIndex}`;
    const cached = textureResources.get(cacheKey);
    if (cached) {
      const texture = await cached;
      if (colorSpace === 'srgb') csmMaskTextureBindings.set(textureIndex, texture);
      return texture;
    }
    const resolvedTextures = options.getResolvedTextures();
    if (!resolvedTextures) throw new Error('Internal viewer error: texture descriptor requested for a scene without resolved images.');
    const imageDescriptor = resolvedTextures[textureIndex];
    if (!imageDescriptor || imageDescriptor.textureIndex !== textureIndex) {
      throw new Error(`Material texture references missing resolved texture ${textureIndex}.`);
    }
    const sampler = imageDescriptor.sampler.effective;
    const settings = {
      magFilter: sampler.magFilter === 'auto' ? 9729 : sampler.magFilter,
      minFilter: sampler.minFilter === 'auto' ? 9729 : sampler.minFilter,
      wrapS: sampler.wrapS,
      wrapT: sampler.wrapT,
    };
    const minFilter = settings.minFilter;
    const generateMipmaps = minFilter === 9984 || minFilter === 9985 ||
      minFilter === 9986 || minFilter === 9987;
    const upload = generateMipmaps
      ? factories.uploadWithMipmaps(device, imageDescriptor.image, { colorSpace, sampler: settings })
      : Promise.resolve(factories.upload(device, imageDescriptor.image, { colorSpace, sampler: settings }));
    let uploadPromise: Promise<TerraTexture>;
    uploadPromise = upload.then((uploaded) => retainTextureUploadForRequest(
      uploaded,
      options.isCurrentRequest,
      pendingTextures,
    )).catch((error: unknown) => {
      if (textureResources.get(cacheKey) === uploadPromise) textureResources.delete(cacheKey);
      throw error;
    });
    textureResources.set(cacheKey, uploadPromise);
    const texture = await uploadPromise;
    if (colorSpace === 'srgb') csmMaskTextureBindings.set(textureIndex, texture);
    return texture;
  };
  return {
    textures: pendingTextures,
    maskTextures: csmMaskTextureBindings,
    getTexture,
    initializeFallbacks(): { white: TerraTexture; normal: TerraTexture } {
      const white = createFallbackWhiteTexture(device);
      pendingTextures.add(white);
      const normal = createFallbackNormalTexture(device);
      pendingTextures.add(normal);
      return { white, normal };
    },
  };
}
