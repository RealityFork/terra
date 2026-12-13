/**
 * Resolve core metallic-roughness, normal, and occlusion texture descriptors
 * into bounded linear GPU textures for an external material shader.
 *
 * This helper owns only its uploaded textures. The caller retains ownership of
 * GltfMaterialImageResolution and must dispose that result after uploads.
 * It does not create bind groups or prescribe a shader ABI.
 */
import type {
  GltfMaterialDescriptor,
  GltfNormalTextureDescriptor,
  GltfOcclusionTextureDescriptor,
  GltfTextureInfoDescriptor,
} from './gltf-materials.ts';
import type {
  GltfMaterialImageResolution,
  GltfMaterialTextureImageDescriptor,
  GltfTextureImageDescriptor,
} from '../gltf-images.ts';
import type { StaticPrimitive } from '../gltf-static-mesh.ts';
import { estimateKtx2TextureBytes, uploadKtx2BasisTexture } from '../../materials/ktx2.ts';
import {
  createGltfSamplerDescriptor,
  uploadImageBitmap,
  uploadImageBitmapWithMipmaps,
  type TerraTexture,
} from '../../materials/texture.ts';

export const TERRA_GLTF_PBR_TEXTURE_GPU_DEFAULT_MAX_BYTES = 64 * 1024 * 1024;

export class GltfPbrTextureGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'GltfPbrTextureGpuError';
  }
}

export interface GltfPbrTextureGpuOptions {
  /** The same imported primitive as the material; required when any map is present. */
  readonly primitive?: StaticPrimitive;
  /** Aggregate allocated texture storage estimate. Defaults to 64 MiB. */
  readonly maxTextureBytes?: number;
  /** Estimation only: enabled compression features used to select Basis texture storage. */
  readonly textureFeatures?: Pick<GPUSupportedFeatures, 'has'>;
  /** Estimation only: permit any structurally valid UV set for an unused material. Never affects texture creation. */
  readonly estimateUnusedTexCoords?: true;
  /** Internal upload-only contract: the caller has resolved AO's effective selector to UV1. */
  readonly occlusionOnlyUsesUv1?: true;
}

export interface GltfPbrTextureBinding {
  readonly textureIndex: number;
  readonly texCoord: 0;
  readonly colorSpace: 'linear';
  readonly texture: TerraTexture;
}

export interface GltfPbrMaterialTextureSet {
  readonly sourceMaterialIndex: number | null;
  readonly byteSize: number;
  readonly metallicRoughness: {
    readonly binding: GltfPbrTextureBinding;
    readonly metallicChannel: 'b';
    readonly roughnessChannel: 'g';
  } | null;
  readonly normal: {
    readonly binding: GltfPbrTextureBinding;
    readonly channels: 'rgb';
    readonly coordinateSpace: 'tangent';
    readonly scale: number;
  } | null;
  readonly occlusion: {
    readonly binding: GltfPbrTextureBinding;
    readonly channel: 'r';
    readonly strength: number;
  } | null;
  /** Waits for queued GPU uploads before destroying owned texture storage. Idempotent. */
  dispose(): Promise<void>;
}

export interface GltfPbrTextureSamples {
  readonly metallicRoughnessRgb?: readonly [number, number, number];
  readonly normalRgb?: readonly [number, number, number];
  readonly occlusionR?: number;
}

export interface GltfPbrEffectiveTextureParameters {
  readonly metallic: number | null;
  readonly roughness: number | null;
  readonly tangentNormal: readonly [number, number, number] | null;
  readonly occlusion: number | null;
}

interface TexturePlan {
  readonly index: number;
  readonly source: GltfMaterialTextureImageDescriptor;
  readonly byteSize: number;
}

function fail(label: string, detail: string): never {
  throw new GltfPbrTextureGpuError(label + ' ' + detail);
}

function safeTextureDescriptor(
  value: GltfTextureInfoDescriptor | GltfNormalTextureDescriptor | GltfOcclusionTextureDescriptor | null,
  label: string,
  textureCount: number,
  estimateUnusedTexCoords = false,
): GltfTextureInfoDescriptor | GltfNormalTextureDescriptor | GltfOcclusionTextureDescriptor | null {
  if (value === null) return null;
  if (value === undefined || typeof value !== 'object') fail(label, 'must be a validated glTF texture descriptor');
  if (!Number.isSafeInteger(value.index) || value.index < 0 || value.index >= textureCount) {
    fail(label + '.index', 'is outside the available glTF textures array');
  }
  if (!Number.isSafeInteger(value.texCoord) || value.texCoord < 0 || (!estimateUnusedTexCoords && value.texCoord !== 0)) fail(label + '.texCoord', 'is unsupported; only TEXCOORD_0 is handled');
  if (value.textureTransform !== undefined) {
    fail(label, 'KHR_texture_transform is unsupported by this UV0-only adapter');
  }
  if (value.colorSpace !== 'linear') fail(label + '.colorSpace', 'must be linear');
  return value;
}

function finiteUnit(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    fail(label, 'must be finite and in [0, 1]');
  }
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) fail(label, 'cannot be represented as finite Float32');
  return rounded;
}

function finiteScale(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) fail(label, 'must be finite');
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) fail(label, 'cannot be represented as finite Float32');
  return rounded;
}

function fullMipBytes(width: number, height: number): number {
  let totalPixels = 0;
  let w = width;
  let h = height;
  for (;;) {
    totalPixels += w * h;
    if (!Number.isSafeInteger(totalPixels)) return Number.POSITIVE_INFINITY;
    if (w === 1 && h === 1) break;
    w = Math.max(1, Math.floor(w / 2));
    h = Math.max(1, Math.floor(h / 2));
  }
  const bytes = totalPixels * 4;
  return Number.isSafeInteger(bytes) ? bytes : Number.POSITIVE_INFINITY;
}

function mipRequested(source: GltfMaterialTextureImageDescriptor): boolean {
  const minFilter = source.sampler?.source?.minFilter;
  return minFilter === 9984 || minFilter === 9985 || minFilter === 9986 || minFilter === 9987;
}

function validateSampler(source: GltfMaterialTextureImageDescriptor, label: string): void {
  try {
    createGltfSamplerDescriptor(source.sampler.source, source.basis !== undefined || mipRequested(source));
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    fail(label + '.sampler', detail);
  }
}

function validateTexCoord0(primitive: StaticPrimitive | undefined, materialIndex: number | null): void {
  if (!primitive || typeof primitive !== 'object') {
    fail('primitive', 'from the same imported material primitive is required for texture sampling');
  }
  if (primitive.materialIndex !== materialIndex) {
    fail('primitive.materialIndex', 'must match the material descriptor sourceIndex');
  }
  const uv = primitive.attributes?.TEXCOORD_0;
  const vertexCount = primitive.positions.length / 3;
  if (!Number.isSafeInteger(vertexCount) || vertexCount <= 0 ||
      !uv || uv.componentsPerElement !== 2 || uv.count !== vertexCount ||
      uv.values.length !== vertexCount * 2) {
    fail('primitive.TEXCOORD_0', 'must be a VEC2 stream with one element per position');
  }
  const validFormat = (uv.componentType === 5126 && !uv.normalized) ||
    ((uv.componentType === 5121 || uv.componentType === 5123) && uv.normalized);
  if (!validFormat) {
    fail('primitive.TEXCOORD_0', 'must be FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT');
  }
}

function validateTextureCoordinates(material: GltfMaterialDescriptor, options: GltfPbrTextureGpuOptions): void {
  if (options.occlusionOnlyUsesUv1 !== undefined && options.occlusionOnlyUsesUv1 !== true) {
    throw new GltfPbrTextureGpuError('occlusionOnlyUsesUv1 must be true when present');
  }
  if (options.occlusionOnlyUsesUv1 !== true) {
    validateTexCoord0(options.primitive, material.sourceIndex);
    return;
  }
  if (options.estimateUnusedTexCoords === true || material.textures.baseColor !== null ||
      material.textures.metallicRoughness !== null || material.textures.normal !== null ||
      material.textures.emissive !== null || material.textures.occlusion === null) {
    throw new GltfPbrTextureGpuError('occlusionOnlyUsesUv1 requires only an occlusion texture on a selected material');
  }
  const primitive = options.primitive;
  if (!primitive || typeof primitive !== 'object') fail('primitive', 'from the same imported material primitive is required for texture sampling');
  if (primitive.materialIndex !== material.sourceIndex) fail('primitive.materialIndex', 'must match the material descriptor sourceIndex');
  const uv = primitive.attributes?.TEXCOORD_1;
  const count = primitive.positions.length / 3;
  if (!Number.isSafeInteger(count) || count <= 0 || !uv || uv.componentsPerElement !== 2 ||
      uv.count !== count || uv.values.length !== count * 2) {
    fail('primitive.TEXCOORD_1', 'must be a VEC2 stream with one element per position');
  }
  const float = uv.componentType === 5126 && !uv.normalized;
  const unsigned = (uv.componentType === 5121 || uv.componentType === 5123) && uv.normalized;
  if (!float && !unsigned) fail('primitive.TEXCOORD_1', 'must be FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT');
  for (const value of uv.values) {
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value)) || (unsigned && (value < 0 || value > 1))) {
      fail('primitive.TEXCOORD_1', 'contains an invalid decoded coordinate');
    }
  }
}

function uploadNoMipScoped(
  device: GPUDevice,
  source: GltfTextureImageDescriptor,
): Promise<TerraTexture> {
  let validationOpen = false;
  let oomOpen = false;
  let texture: TerraTexture | undefined;
  let uploadQueued = false;
  let validationPromise: Promise<GPUError | null> | undefined;
  let oomPromise: Promise<GPUError | null> | undefined;
  let fencePromise: Promise<void> | undefined;

  const pop = (): Promise<GPUError | null> => {
    try {
      return device.popErrorScope();
    } catch (error) {
      return Promise.reject(error);
    }
  };
  const popOwnedScopes = (): void => {
    if (oomOpen) {
      oomOpen = false;
      oomPromise = pop();
    }
    if (validationOpen) {
      validationOpen = false;
      validationPromise = pop();
    }
  };

  return (async () => {
    try {
      device.pushErrorScope('validation');
      validationOpen = true;
      device.pushErrorScope('out-of-memory');
      oomOpen = true;
      texture = uploadImageBitmap(device, source.image, {
        colorSpace: 'linear',
        sampler: source.sampler.source,
      });
      uploadQueued = true;
      popOwnedScopes();
      fencePromise = device.queue.onSubmittedWorkDone();
      const [validation, oom, fence] = await Promise.allSettled([
        validationPromise!,
        oomPromise!,
        fencePromise,
      ]);
      if (validation.status === 'rejected') throw validation.reason;
      if (oom.status === 'rejected') throw oom.reason;
      if (fence.status === 'rejected') throw fence.reason;
      if (validation.value || oom.value) {
        const diagnostics = [
          ...(validation.value ? ['validation: ' + validation.value.message] : []),
          ...(oom.value ? ['out-of-memory: ' + oom.value.message] : []),
        ];
        throw new Error('GPU texture upload failed (' + diagnostics.join('; ') + ')');
      }
      return texture;
    } catch (error) {
      popOwnedScopes();
      if (uploadQueued && !fencePromise) {
        try { fencePromise = device.queue.onSubmittedWorkDone(); } catch { /* device may already be lost */ }
      }
      const pending = [
        ...(validationPromise ? [validationPromise.catch(() => null)] : []),
        ...(oomPromise ? [oomPromise.catch(() => null)] : []),
        ...(fencePromise ? [fencePromise.catch(() => undefined)] : []),
      ];
      await Promise.allSettled(pending);
      texture?.destroy();
      throw error;
    }
  })();
}

/** Validate resolved storage shared by core PBR and extension data textures. */
export function planGltfLinearTexture(
  imageResolution: GltfMaterialImageResolution,
  index: number,
  maxDimension = Infinity,
  textureFeatures?: Pick<GPUSupportedFeatures, 'has'>,
): TexturePlan {
  const label = 'textures[' + index + ']';
  const source = imageResolution.textures[index];
  if (!source || source.textureIndex !== index) {
    fail(label, 'has no matching resolved image/sampler descriptor');
  }
  const image = source.basis ?? source.image;
  if (!image || !Number.isSafeInteger(image.width) || !Number.isSafeInteger(image.height) ||
      image.width <= 0 || image.height <= 0) {
    fail(label + '.image', 'must have positive safe dimensions');
  }
  const { width, height } = image;
  if (width > maxDimension || height > maxDimension) {
    fail(label + '.image', 'exceeds device maxTextureDimension2D');
  }
  validateSampler(source, label);
  let byteSize: number;
  try {
    byteSize = source.basis
      ? estimateKtx2TextureBytes(source.basis, textureFeatures, source.sampler.source, 'linear')
      : mipRequested(source) ? fullMipBytes(width, height) : width * height * 4;
  } catch (error) {
    throw new GltfPbrTextureGpuError(label + '.image ' + (error instanceof Error ? error.message : String(error)), { cause: error });
  }
  if (!Number.isSafeInteger(byteSize) || byteSize <= 0) {
    fail(label, 'byte size is not a positive safe integer');
  }
  return { index, source, byteSize };
}

export function uploadGltfLinearTexture(device: GPUDevice, source: GltfMaterialTextureImageDescriptor): Promise<TerraTexture> {
  if (source.basis !== undefined) {
    return uploadKtx2BasisTexture(device, source.basis, {
      colorSpace: 'linear',
      sampler: source.sampler.source,
      transcoder: source.transcoder,
    });
  }
  return mipRequested(source)
    ? uploadImageBitmapWithMipmaps(device, source.image, { colorSpace: 'linear', sampler: source.sampler.source })
    : uploadNoMipScoped(device, source);
}

/**
 * Return the exact linear texture storage estimate used by this adapter.
 * Repeated references to a texture index within one material are counted once.
 */
export function estimateGltfPbrMaterialTextureSetBytes(
  material: GltfMaterialDescriptor,
  imageResolution: GltfMaterialImageResolution,
  options: GltfPbrTextureGpuOptions = {},
): number {
  if (material === null || typeof material !== 'object' || material.textures === null ||
      typeof material.textures !== 'object' || material.parameters === null ||
      typeof material.parameters !== 'object') {
    throw new GltfPbrTextureGpuError('material must be a validated GltfMaterialDescriptor');
  }
  if (imageResolution === null || typeof imageResolution !== 'object' ||
      !Array.isArray(imageResolution.textures)) {
    throw new GltfPbrTextureGpuError('imageResolution must be a resolved glTF image set');
  }
  const maxBytes = options.maxTextureBytes ?? TERRA_GLTF_PBR_TEXTURE_GPU_DEFAULT_MAX_BYTES;
  if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0) {
    throw new GltfPbrTextureGpuError('maxTextureBytes must be a positive safe integer');
  }
  const textureCount = imageResolution.textures.length;
  const descriptors = [
    safeTextureDescriptor(material.textures.metallicRoughness, 'metallicRoughnessTexture', textureCount, options.estimateUnusedTexCoords === true),
    safeTextureDescriptor(material.textures.normal, 'normalTexture', textureCount, options.estimateUnusedTexCoords === true),
    safeTextureDescriptor(material.textures.occlusion, 'occlusionTexture', textureCount, options.estimateUnusedTexCoords === true),
  ];
  if (options.occlusionOnlyUsesUv1 === true || (options.estimateUnusedTexCoords !== true && descriptors.some((descriptor) => descriptor !== null))) {
    validateTextureCoordinates(material, options);
  }
  let byteSize = 0;
  const referenced = new Set<number>();
  for (const descriptor of descriptors) if (descriptor !== null) referenced.add(descriptor.index);
  for (const index of referenced) {
    byteSize += planGltfLinearTexture(imageResolution, index, undefined, options.textureFeatures).byteSize;
    if (!Number.isSafeInteger(byteSize) || byteSize > maxBytes) {
      fail('material texture set', 'exceeds maxTextureBytes (' + maxBytes + ')');
    }
  }
  return byteSize;
}

/**
 * Create only the linear maps referenced by the material descriptor. A separate
 * GPU texture and sampler are created for each distinct glTF texture index, so
 * slots with distinct sampler definitions remain independent. Repeated use of
 * one texture index shares its exact uploaded resource.
 */
export async function createGltfPbrMaterialTextureSet(
  device: GPUDevice,
  material: GltfMaterialDescriptor,
  imageResolution: GltfMaterialImageResolution,
  options: GltfPbrTextureGpuOptions = {},
): Promise<GltfPbrMaterialTextureSet> {
  if (!device || typeof device.createTexture !== 'function' || typeof device.pushErrorScope !== 'function') {
    throw new GltfPbrTextureGpuError('device must be a WebGPU device with texture and error-scope support');
  }
  if (material === null || typeof material !== 'object' || material.textures === null ||
      typeof material.textures !== 'object' || material.parameters === null ||
      typeof material.parameters !== 'object') {
    throw new GltfPbrTextureGpuError('material must be a validated GltfMaterialDescriptor');
  }
  if (imageResolution === null || typeof imageResolution !== 'object' ||
      !Array.isArray(imageResolution.textures)) {
    throw new GltfPbrTextureGpuError('imageResolution must be a resolved glTF image set');
  }
  const maxBytes = options.maxTextureBytes ?? TERRA_GLTF_PBR_TEXTURE_GPU_DEFAULT_MAX_BYTES;
  if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0) {
    throw new GltfPbrTextureGpuError('maxTextureBytes must be a positive safe integer');
  }
  const textureCount = imageResolution.textures.length;
  const descriptors = {
    metallicRoughness: safeTextureDescriptor(material.textures.metallicRoughness, 'metallicRoughnessTexture', textureCount),
    normal: safeTextureDescriptor(material.textures.normal, 'normalTexture', textureCount),
    occlusion: safeTextureDescriptor(material.textures.occlusion, 'occlusionTexture', textureCount),
  } as const;
  const normalScale = descriptors.normal
    ? finiteScale((descriptors.normal as GltfNormalTextureDescriptor).scale, 'normalTexture.scale')
    : 1;
  const occlusionStrength = descriptors.occlusion
    ? finiteUnit((descriptors.occlusion as GltfOcclusionTextureDescriptor).strength, 'occlusionTexture.strength')
    : 1;
  const metallicFactor = finiteUnit(material.parameters.pbrMetallicRoughness.metallicFactor, 'metallicFactor');
  const roughnessFactor = finiteUnit(material.parameters.pbrMetallicRoughness.roughnessFactor, 'roughnessFactor');

  const referenced = new Set<number>();
  for (const descriptor of Object.values(descriptors)) if (descriptor !== null) referenced.add(descriptor.index);
  if (options.occlusionOnlyUsesUv1 === true || referenced.size > 0) validateTextureCoordinates(material, options);
  const plans: TexturePlan[] = [];
  let byteSize = 0;
  for (const index of referenced) {
    const plan = planGltfLinearTexture(imageResolution, index, device.limits.maxTextureDimension2D, device.features);
    byteSize += plan.byteSize;
    if (!Number.isSafeInteger(byteSize) || byteSize > maxBytes) {
      fail('material texture set', 'exceeds maxTextureBytes (' + maxBytes + ')');
    }
    plans.push(plan);
  }

  const lostState = { lost: false, reason: '' };
  void device.lost.then((info) => {
    lostState.lost = true;
    lostState.reason = info.message || 'device lost';
  }, () => {
    lostState.lost = true;
    lostState.reason = 'device loss state rejected';
  });
  const assertAlive = (): void => {
    if (lostState.lost) throw new GltfPbrTextureGpuError('device was lost during texture preparation: ' + lostState.reason);
  };
  const uploaded = new Map<number, TerraTexture>();
  let disposed = false;
  let disposePromise: Promise<void> | undefined;
  const disposeOwned = async (): Promise<void> => {
    if (disposed) return;
    disposed = true;
    try { await device.queue.onSubmittedWorkDone(); } catch { /* destruction is still required after loss */ }
    for (const texture of new Set(uploaded.values())) texture.destroy();
    uploaded.clear();
  };

  try {
    // Give an already-resolved device.lost promise one microtask to latch before allocations.
    await Promise.resolve();
    assertAlive();
    for (const plan of plans) {
      assertAlive();
      const texture = await uploadGltfLinearTexture(device, plan.source);
      if (lostState.lost) {
        texture.destroy();
        assertAlive();
      }
      uploaded.set(plan.index, texture);
    }
    assertAlive();

    const binding = (
      descriptor: GltfTextureInfoDescriptor | GltfNormalTextureDescriptor | GltfOcclusionTextureDescriptor | null,
    ): GltfPbrTextureBinding | null => descriptor === null
      ? null
      : Object.freeze({
          textureIndex: descriptor.index,
          texCoord: 0 as const,
          colorSpace: 'linear' as const,
          texture: uploaded.get(descriptor.index)!,
        });
    const mr = descriptors.metallicRoughness;
    const normal = descriptors.normal;
    const occlusion = descriptors.occlusion;

    return Object.freeze({
      sourceMaterialIndex: material.sourceIndex,
      byteSize,
      metallicRoughness: mr === null ? null : Object.freeze({
        binding: binding(mr)!,
        metallicChannel: 'b' as const,
        roughnessChannel: 'g' as const,
      }),
      normal: normal === null ? null : Object.freeze({
        binding: binding(normal)!,
        channels: 'rgb' as const,
        coordinateSpace: 'tangent' as const,
        scale: normalScale,
      }),
      occlusion: occlusion === null ? null : Object.freeze({
        binding: binding(occlusion)!,
        channel: 'r' as const,
        strength: occlusionStrength,
      }),
      dispose(): Promise<void> {
        if (!disposePromise) disposePromise = disposeOwned();
        return disposePromise;
      },
    });
  } catch (error) {
    await disposeOwned();
    if (error instanceof GltfPbrTextureGpuError) throw error;
    throw new GltfPbrTextureGpuError(
      'Could not create material texture set: ' + (error instanceof Error ? error.message : String(error)),
      { cause: error },
    );
  }
}

function sampleUnit(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new GltfPbrTextureGpuError(label + ' must be finite and in [0, 1]');
  }
  return Math.fround(value);
}

/** Resolve glTF factors/channels and tangent-space normal scale as an independent CPU oracle. */
export function resolveGltfPbrEffectiveTextureParameters(
  material: GltfMaterialDescriptor,
  samples: GltfPbrTextureSamples,
): GltfPbrEffectiveTextureParameters {
  if (material === null || typeof material !== 'object' || !material.parameters ||
      !material.parameters.pbrMetallicRoughness) {
    throw new GltfPbrTextureGpuError('material must be a validated GltfMaterialDescriptor');
  }
  const mr = material.textures.metallicRoughness;
  const normal = material.textures.normal;
  const occlusion = material.textures.occlusion;
  const mrSample = samples.metallicRoughnessRgb;
  const normalSample = samples.normalRgb;
  const occlusionSample = samples.occlusionR;
  if ((mr === null) !== (mrSample === undefined)) {
    throw new GltfPbrTextureGpuError('metallicRoughnessRgb must be supplied exactly when metallicRoughnessTexture exists');
  }
  if ((normal === null) !== (normalSample === undefined)) {
    throw new GltfPbrTextureGpuError('normalRgb must be supplied exactly when normalTexture exists');
  }
  if ((occlusion === null) !== (occlusionSample === undefined)) {
    throw new GltfPbrTextureGpuError('occlusionR must be supplied exactly when occlusionTexture exists');
  }
  const pbr = material.parameters.pbrMetallicRoughness;
  const metallicFactor = finiteUnit(pbr.metallicFactor, 'metallicFactor');
  const roughnessFactor = finiteUnit(pbr.roughnessFactor, 'roughnessFactor');
  const metallicRoughness = mrSample === undefined ? undefined : [
    sampleUnit(mrSample[0], 'metallicRoughnessRgb.r'),
    sampleUnit(mrSample[1], 'metallicRoughnessRgb.g'),
    sampleUnit(mrSample[2], 'metallicRoughnessRgb.b'),
  ] as const;
  let tangentNormal: readonly [number, number, number] | null = null;
  if (normalSample !== undefined && normal !== null) {
    const scale = finiteScale(normal.scale, 'normalTexture.scale');
    const x = Math.fround((sampleUnit(normalSample[0], 'normalRgb.r') * 2 - 1) * scale);
    const y = Math.fround((sampleUnit(normalSample[1], 'normalRgb.g') * 2 - 1) * scale);
    const z = Math.fround(sampleUnit(normalSample[2], 'normalRgb.b') * 2 - 1);
    const length = Math.hypot(x, y, z);
    if (!Number.isFinite(length) || length === 0) {
      throw new GltfPbrTextureGpuError('decoded tangent normal cannot be normalized');
    }
    tangentNormal = Object.freeze([
      Math.fround(x / length), Math.fround(y / length), Math.fround(z / length),
    ] as const);
  }
  const strength = occlusion === null ? 0 : finiteUnit(occlusion.strength, 'occlusionTexture.strength');
  const occlusionFactor = occlusionSample === undefined
    ? null
    : Math.fround(1 + strength * (sampleUnit(occlusionSample, 'occlusionR') - 1));
  return Object.freeze({
    metallic: metallicRoughness === undefined ? null : Math.fround(metallicFactor * metallicRoughness[2]),
    roughness: metallicRoughness === undefined ? null : Math.fround(roughnessFactor * metallicRoughness[1]),
    tangentNormal,
    occlusion: occlusionFactor,
  });
}
