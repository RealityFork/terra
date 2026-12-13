/**
 * Uploads browser ImageBitmap sources to Terra-owned 2D WebGPU textures.
 *
 * uploadImageBitmap() keeps its synchronous, one-level behavior. The additive
 * uploadImageBitmapWithMipmaps() API asynchronously renders a complete mip chain
 * on the GPU. It area-averages NPOT footprints and does the filtering in the
 * texture's sampling color space: sRGB views decode before averaging and sRGB
 * render attachments encode each generated level.
 */

export type TerraTextureColorSpace = 'srgb' | 'linear';

export interface GltfSamplerSettings {
  /** glTF 9728 (NEAREST) or 9729 (LINEAR). Omission uses Terra's linear policy. */
  magFilter?: number;
  /** glTF 9728/9729 or 9984-9987 mipmap filter combinations. */
  minFilter?: number;
  /** glTF 33071 (CLAMP_TO_EDGE), 33648 (MIRRORED_REPEAT), or 10497 (REPEAT). */
  wrapS?: number;
  /** glTF 33071 (CLAMP_TO_EDGE), 33648 (MIRRORED_REPEAT), or 10497 (REPEAT). */
  wrapT?: number;
}

export interface TerraTextureOptions {
  /** sRGB enables hardware sRGB decode while sampling; linear preserves raw sampled values. */
  colorSpace?: TerraTextureColorSpace;
  sampler?: GltfSamplerSettings;
  /** The synchronous API rejects true. Use uploadImageBitmapWithMipmaps for GPU generation. */
  generateMipmaps?: boolean;
  /** Flip the bitmap vertically during the external-image copy. Defaults to false. */
  flipY?: boolean;
}

export interface TerraMipmappedTextureOptions extends Omit<TerraTextureOptions, 'generateMipmaps'> {}

export interface TerraTexture {
  readonly texture: GPUTexture;
  /** Default binding view: base-only for non-mipmap samplers, full chain for mip filters. */
  readonly view: GPUTextureView;
  readonly sampler: GPUSampler;
  readonly format: GPUTextureFormat;
  /** Number of allocated texture levels, including the base level. */
  readonly mipLevelCount: number;
  /** Idempotently destroys the owned texture. WebGPU samplers have no destroy method. */
  destroy(): void;
}

const TEXTURE_BINDING = 0x04;
const COPY_DST = 0x02;
const RENDER_ATTACHMENT = 0x10;
const UNIFORM_BUFFER = 0x40;
const BUFFER_COPY_DST = 0x08;
const FRAGMENT_STAGE = 0x2;

const MIPMAP_SHADER = [
  'struct MipParams { sourceSize: vec2<u32>, destinationSize: vec2<u32>, }',
  '@group(0) @binding(0) var sourceTexture: texture_2d<f32>;',
  '@group(0) @binding(1) var<uniform> params: MipParams;',
  '@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {',
  '  var positions = array<vec2<f32>, 3>(',
  '    vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0),',
  '  );',
  '  return vec4<f32>(positions[index], 0.0, 1.0);',
  '}',
  '@fragment fn fragmentMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {',
  '  let destinationPixel = vec2<u32>(position.xy);',
  '  let sourceSize = vec2<f32>(params.sourceSize);',
  '  let destinationSize = vec2<f32>(params.destinationSize);',
  '  let start = vec2<f32>(destinationPixel) * sourceSize / destinationSize;',
  '  let end = vec2<f32>(destinationPixel + vec2<u32>(1u)) * sourceSize / destinationSize;',
  '  let first = vec2<i32>(floor(start));',
  '  let last = vec2<i32>(ceil(end));',
  '  var sum = vec4<f32>(0.0);',
  '  var totalWeight = 0.0;',
  '  for (var y = first.y; y < last.y; y = y + 1) {',
  '    let weightY = max(min(end.y, f32(y + 1)) - max(start.y, f32(y)), 0.0);',
  '    for (var x = first.x; x < last.x; x = x + 1) {',
  '      let weightX = max(min(end.x, f32(x + 1)) - max(start.x, f32(x)), 0.0);',
  '      let weight = weightX * weightY;',
  '      sum = sum + textureLoad(sourceTexture, vec2<i32>(x, y), 0) * weight;',
  '      totalWeight = totalWeight + weight;',
  '    }',
  '  }',
  '  return sum / max(totalWeight, 1.0e-8);',
  '}',
].join('\n');

function mapFilter(value: number | undefined, label: string, fallback: 'nearest' | 'linear'): GPUFilterMode {
  if (value === undefined) return fallback;
  if (value === 9728) return 'nearest';
  if (value === 9729) return 'linear';
  throw new RangeError('Unsupported glTF ' + label + ' ' + value + '; expected NEAREST (9728) or LINEAR (9729)');
}

/**
 * Maps glTF filters to WebGPU sampler axes.
 *
 * glTF omitted filters remain client policy; Terra selects linear min/mag and
 * nearest mip interpolation. Mipmap min filters require mipmapsAvailable=true.
 */
export function createGltfSamplerDescriptor(
  settings: GltfSamplerSettings = {},
  mipmapsAvailable = false,
): GPUSamplerDescriptor {
  if (settings === null || typeof settings !== 'object' || Array.isArray(settings)) {
    throw new TypeError('sampler must be a glTF sampler settings object');
  }
  const magFilter = mapFilter(settings.magFilter, 'magFilter', 'linear');
  let minFilter: GPUFilterMode;
  let mipmapFilter: GPUMipmapFilterMode = 'nearest';
  let samplesMipLevels = false;
  const minMode = settings.minFilter;
  if (minMode === undefined) {
    minFilter = 'linear';
  } else if (minMode === 9728) {
    minFilter = 'nearest';
  } else if (minMode === 9729) {
    minFilter = 'linear';
  } else if (minMode === 9984 || minMode === 9985 || minMode === 9986 || minMode === 9987) {
    if (!mipmapsAvailable) {
      throw new RangeError('glTF minFilter ' + minMode + ' requires mipmaps; use uploadImageBitmapWithMipmaps');
    }
    samplesMipLevels = true;
    minFilter = minMode === 9984 || minMode === 9986 ? 'nearest' : 'linear';
    mipmapFilter = minMode === 9986 || minMode === 9987 ? 'linear' : 'nearest';
  } else {
    throw new RangeError('Unsupported glTF minFilter ' + minMode + '; expected 9728, 9729, or 9984-9987');
  }

  const mapAddressMode = (value: number | undefined, label: string): GPUAddressMode => {
    const mode = value ?? 10497;
    if (mode === 33071) return 'clamp-to-edge';
    if (mode === 33648) return 'mirror-repeat';
    if (mode === 10497) return 'repeat';
    throw new RangeError('Unsupported glTF ' + label + ' ' + mode + '; expected 33071, 33648, or 10497');
  };
  return {
    magFilter,
    minFilter,
    mipmapFilter,
    // Do not clamp non-mip samplers to LOD 0: WebGPU then selects magFilter.
    // A one-level texture/view limits mip access while retaining minFilter for minification.
    addressModeU: mapAddressMode(settings.wrapS, 'wrapS'),
    addressModeV: mapAddressMode(settings.wrapT, 'wrapT'),
  };
}

function validateImageRequest(
  device: GPUDevice,
  image: ImageBitmap,
  options: TerraTextureOptions,
): { colorSpace: TerraTextureColorSpace; format: GPUTextureFormat } {
  if (!device || typeof device.createTexture !== 'function' || typeof device.createSampler !== 'function' ||
      !device.queue || typeof device.queue.copyExternalImageToTexture !== 'function') {
    throw new TypeError('A WebGPU device with texture, sampler, and external-image upload support is required');
  }
  if (!image || !Number.isSafeInteger(image.width) || !Number.isSafeInteger(image.height) ||
      image.width <= 0 || image.height <= 0) {
    throw new RangeError('ImageBitmap dimensions must be positive safe integers');
  }
  const maxDimension = device.limits.maxTextureDimension2D;
  if (image.width > maxDimension || image.height > maxDimension) {
    throw new RangeError(
      'ImageBitmap dimensions ' + image.width + 'x' + image.height +
      ' exceed maxTextureDimension2D ' + maxDimension,
    );
  }
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new TypeError('texture options must be an object');
  }
  if (options.flipY !== undefined && typeof options.flipY !== 'boolean') {
    throw new TypeError('flipY must be a boolean');
  }
  const colorSpace = options.colorSpace ?? 'srgb';
  if (colorSpace !== 'srgb' && colorSpace !== 'linear') {
    throw new RangeError('Unsupported texture colorSpace ' + String(colorSpace) + '; expected srgb or linear');
  }
  return { colorSpace, format: colorSpace === 'srgb' ? 'rgba8unorm-srgb' : 'rgba8unorm' };
}

function textureDescriptor(
  image: ImageBitmap,
  format: GPUTextureFormat,
  mipLevelCount: number,
): GPUTextureDescriptor {
  return {
    label: 'Terra ImageBitmap Texture',
    size: { width: image.width, height: image.height, depthOrArrayLayers: 1 },
    mipLevelCount,
    sampleCount: 1,
    dimension: '2d',
    format,
    // External-image copies require RENDER_ATTACHMENT in addition to COPY_DST.
    usage: TEXTURE_BINDING | COPY_DST | RENDER_ATTACHMENT,
  };
}

function copyBaseLevel(device: GPUDevice, texture: GPUTexture, image: ImageBitmap, flipY: boolean | undefined): void {
  device.queue.copyExternalImageToTexture(
    { source: image, flipY: flipY ?? false },
    {
      texture,
      // ImageBitmap is browser color-managed. sRGB preserves its encoded color data;
      // the chosen texture format controls decoding during sampling.
      colorSpace: 'srgb',
      // The mip shader averages straight-alpha samples, so retain that storage convention.
      premultipliedAlpha: false,
    },
    { width: image.width, height: image.height, depthOrArrayLayers: 1 },
  );
}

function mipLevelCount(width: number, height: number): number {
  return Math.floor(Math.log2(Math.max(width, height))) + 1;
}

function popErrorScopeSafely(device: GPUDevice): Promise<GPUError | null> {
  try {
    return device.popErrorScope();
  } catch (error) {
    return Promise.reject(error);
  }
}

/**
 * Transfers a completed upload into a request-owned resource set, or destroys
 * it immediately when a newer request has superseded its owner.
 */
export function retainTextureUploadForRequest<T extends { destroy(): void }>(
  texture: T,
  isCurrentRequest: () => boolean,
  ownedTextures: Set<T>,
): T {
  if (!isCurrentRequest()) {
    texture.destroy();
    throw new Error('Texture upload was discarded because a newer GLB request replaced it.');
  }
  ownedTextures.add(texture);
  return texture;
}

function ownedTexture(
  texture: GPUTexture,
  view: GPUTextureView,
  sampler: GPUSampler,
  format: GPUTextureFormat,
  levels: number,
): TerraTexture {
  let destroyed = false;
  return {
    texture,
    view,
    sampler,
    format,
    mipLevelCount: levels,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      texture.destroy();
    },
  };
}

/**
 * Synchronous one-level upload retained for existing users.
 * Use uploadImageBitmapWithMipmaps to create a complete GPU-rendered mip chain.
 */
export function uploadImageBitmap(
  device: GPUDevice,
  image: ImageBitmap,
  options: TerraTextureOptions = {},
): TerraTexture {
  const resolved = validateImageRequest(device, image, options);
  if (options.generateMipmaps === true) {
    throw new Error('Mipmaps are not generated by synchronous uploadImageBitmap; use uploadImageBitmapWithMipmaps');
  }
  if (options.generateMipmaps !== undefined && options.generateMipmaps !== false) {
    throw new TypeError('generateMipmaps must be a boolean');
  }
  const samplerDescriptor = createGltfSamplerDescriptor(options.sampler);
  const sampler = device.createSampler(samplerDescriptor);
  let texture: GPUTexture | undefined;
  let view: GPUTextureView | undefined;
  try {
    texture = device.createTexture(textureDescriptor(image, resolved.format, 1));
    view = texture.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    copyBaseLevel(device, texture, image, options.flipY);
  } catch (error) {
    texture?.destroy();
    throw error;
  }
  return ownedTexture(texture, view!, sampler, resolved.format, 1);
}

function encodeMipChain(
  device: GPUDevice,
  texture: GPUTexture,
  format: GPUTextureFormat,
  width: number,
  height: number,
  levels: number,
): GPUBuffer[] {
  if (levels <= 1) return [];
  // Keep all scoped GPU calls synchronous through queue.submit and popErrorScope;
  // no await here, so this validation scope cannot interleave with another scope.
  const shader = device.createShaderModule({ label: 'Terra linear-light NPOT mip generator', code: MIPMAP_SHADER });
  const bindGroupLayout = device.createBindGroupLayout({
    label: 'Terra mip generation bindings',
    entries: [
      { binding: 0, visibility: FRAGMENT_STAGE, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 1, visibility: FRAGMENT_STAGE, buffer: { type: 'uniform', minBindingSize: 16 } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  const pipeline = device.createRenderPipeline({
    label: 'Terra area-weighted mip generation',
    layout: pipelineLayout,
    vertex: { module: shader, entryPoint: 'vertexMain' },
    fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const encoder = device.createCommandEncoder({ label: 'Terra mip generation command encoder' });
  const transientBuffers: GPUBuffer[] = [];
  let sourceWidth = width;
  let sourceHeight = height;
  try {
    for (let level = 1; level < levels; level += 1) {
      const destinationWidth = Math.max(1, Math.floor(sourceWidth / 2));
      const destinationHeight = Math.max(1, Math.floor(sourceHeight / 2));
      const parameterBuffer = device.createBuffer({
        label: 'Terra mip dimensions ' + level,
        size: 16,
        usage: UNIFORM_BUFFER | BUFFER_COPY_DST,
      });
      transientBuffers.push(parameterBuffer);
      device.queue.writeBuffer(
        parameterBuffer,
        0,
        new Uint32Array([sourceWidth, sourceHeight, destinationWidth, destinationHeight]),
      );
      const bindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
          {
            binding: 0,
            resource: texture.createView({ baseMipLevel: level - 1, mipLevelCount: 1 }),
          },
          { binding: 1, resource: { buffer: parameterBuffer } },
        ],
      });
      const pass = encoder.beginRenderPass({
        label: 'Terra mip level ' + level,
        colorAttachments: [{
          view: texture.createView({ baseMipLevel: level, mipLevelCount: 1 }),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3);
      pass.end();
      sourceWidth = destinationWidth;
      sourceHeight = destinationHeight;
    }
    device.queue.submit([encoder.finish()]);
    return transientBuffers;
  } catch (error) {
    for (const buffer of transientBuffers) buffer.destroy();
    throw error;
  }
}

/**
 * Asynchronously uploads an image and renders every mip level down to 1x1.
 *
 * NPOT source footprints are area-weighted rather than dropping the final row or
 * column. Filtering happens in linear-light for sRGB textures: source sRGB views
 * decode on textureLoad, and sRGB render targets encode each generated level.
 * RGBA channels, including alpha, are averaged independently in straight-alpha
 * form; alpha coverage is not preserved. The caller retains ImageBitmap ownership.
 *
 * All scoped WebGPU work is submitted and its error scope is popped synchronously
 * before the first await. This avoids interleaving error-scope stacks with other
 * asynchronous uploads on the same device.
 */
export async function uploadImageBitmapWithMipmaps(
  device: GPUDevice,
  image: ImageBitmap,
  options: TerraMipmappedTextureOptions = {},
): Promise<TerraTexture> {
  const resolved = validateImageRequest(device, image, options);
  const samplerDescriptor = createGltfSamplerDescriptor(options.sampler, true);
  const levels = mipLevelCount(image.width, image.height);
  let texture: GPUTexture | undefined;
  let textureView: GPUTextureView | undefined;
  let sampler: GPUSampler | undefined;
  let transientBuffers: GPUBuffer[] = [];
  let validationScopeOpen = false;
  let outOfMemoryScopeOpen = false;
  let validationPromise: Promise<GPUError | null> | undefined;
  let outOfMemoryPromise: Promise<GPUError | null> | undefined;
  let completionPromise: Promise<void> | undefined;
  let uploadQueued = false;
  let capturedValidationError: GPUError | null = null;
  let capturedOutOfMemoryError: GPUError | null = null;

  try {
    device.pushErrorScope('validation');
    validationScopeOpen = true;
    device.pushErrorScope('out-of-memory');
    outOfMemoryScopeOpen = true;
    sampler = device.createSampler(samplerDescriptor);
    texture = device.createTexture(textureDescriptor(image, resolved.format, levels));
    const mipSamplingRequested = options.sampler?.minFilter === 9984 ||
      options.sampler?.minFilter === 9985 ||
      options.sampler?.minFilter === 9986 ||
      options.sampler?.minFilter === 9987;
    textureView = texture.createView({
      baseMipLevel: 0,
      mipLevelCount: mipSamplingRequested ? levels : 1,
    });
    copyBaseLevel(device, texture, image, options.flipY);
    uploadQueued = true;
    transientBuffers = encodeMipChain(
      device, texture, resolved.format, image.width, image.height, levels,
    );
    outOfMemoryScopeOpen = false;
    outOfMemoryPromise = popErrorScopeSafely(device);
    validationScopeOpen = false;
    validationPromise = popErrorScopeSafely(device);
    completionPromise = device.queue.onSubmittedWorkDone();

    const [validationResult, outOfMemoryResult, completionResult] = await Promise.allSettled([
      validationPromise,
      outOfMemoryPromise,
      completionPromise,
    ]);
    for (const buffer of transientBuffers) buffer.destroy();
    transientBuffers = [];
    if (validationResult.status === 'rejected') throw validationResult.reason;
    if (outOfMemoryResult.status === 'rejected') throw outOfMemoryResult.reason;
    if (completionResult.status === 'rejected') throw completionResult.reason;
    capturedValidationError = validationResult.value;
    capturedOutOfMemoryError = outOfMemoryResult.value;
    if (capturedValidationError || capturedOutOfMemoryError) {
      const diagnostics = [
        ...(capturedValidationError ? ['validation: ' + capturedValidationError.message] : []),
        ...(capturedOutOfMemoryError ? ['out-of-memory: ' + capturedOutOfMemoryError.message] : []),
      ];
      throw new Error('WebGPU mipmapped texture upload failed (' + diagnostics.join('; ') + ')');
    }
  } catch (error) {
    if (outOfMemoryScopeOpen) {
      outOfMemoryScopeOpen = false;
      outOfMemoryPromise = popErrorScopeSafely(device);
    }
    if (validationScopeOpen) {
      validationScopeOpen = false;
      validationPromise = popErrorScopeSafely(device);
    }
    if (uploadQueued && !completionPromise) {
      try { completionPromise = device.queue.onSubmittedWorkDone(); } catch {}
    }
    const scopePopFailures: string[] = [];
    const collectScopeResult = (
      promise: Promise<GPUError | null> | undefined,
      label: string,
    ): Promise<GPUError | null> => promise
      ? promise.then(
        (value) => value,
        (failure: unknown) => {
          scopePopFailures.push(label + ': ' + (failure instanceof Error ? failure.message : String(failure)));
          return null;
        },
      )
      : Promise.resolve(null);
    const [validationResult, outOfMemoryResult] = await Promise.all([
      collectScopeResult(validationPromise, 'validation'),
      collectScopeResult(outOfMemoryPromise, 'out-of-memory'),
      completionPromise?.catch(() => undefined) ?? Promise.resolve(undefined),
    ]);
    if (validationResult) capturedValidationError = validationResult;
    if (outOfMemoryResult) capturedOutOfMemoryError = outOfMemoryResult;
    for (const buffer of transientBuffers) {
      try { buffer.destroy(); } catch {}
    }
    try { texture?.destroy(); } catch {}
    const diagnostics = [
      ...(capturedValidationError && !(error instanceof Error && error.message.includes(capturedValidationError.message))
        ? ['validation: ' + capturedValidationError.message] : []),
      ...(capturedOutOfMemoryError && !(error instanceof Error && error.message.includes(capturedOutOfMemoryError.message))
        ? ['out-of-memory: ' + capturedOutOfMemoryError.message] : []),
      ...scopePopFailures
        .filter((failure) => !(error instanceof Error && error.message.includes(failure.slice(failure.indexOf(': ') + 2))))
        .map((failure) => 'error-scope pop: ' + failure),
    ];
    if (diagnostics.length > 0) {
      throw new Error((error instanceof Error ? error.message : String(error)) +
        ' (WebGPU ' + diagnostics.join('; WebGPU ') + ')');
    }
    throw error;
  }
  return ownedTexture(texture!, textureView!, sampler!, resolved.format, levels);
}
