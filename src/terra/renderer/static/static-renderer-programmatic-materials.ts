import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { StaticMaterial, StaticPrimitive, StaticTextureInfos } from '../../gltf/gltf-static-mesh.ts';
import { normalizeGltfMaterialParameters, type GltfMaterialParameters, type GltfMaterialParametersInput } from '../../materials/pbr.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { packMaterial } from './static-renderer-material-rows.ts';
import type { BaseColorTextureBinding, RendererLayouts } from './static-renderer-state.ts';
import { packViewerNormalOcclusionUvRows } from '../../viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { packTerraViewerNormalOcclusionMaterialPayload } from '../../viewer/materials/viewer-material-uniform-owner.ts';

export const programmaticTextureSlots = ['baseColor', 'metallicRoughness', 'emissive', 'normal', 'occlusion'] as const;
export type TerraProgrammaticTextureSlot = typeof programmaticTextureSlots[number];

/** Borrowed, tightly packed RGBA8 rows. Terra snapshots the bytes when an operation is accepted. */
export interface TerraProgrammaticTexture {
  readonly width: number;
  readonly height: number;
  readonly pixels: Uint8Array | Uint8ClampedArray;
  readonly filter?: GPUFilterMode;
  readonly wrapU?: GPUAddressMode;
  readonly wrapV?: GPUAddressMode;
}

/** Each slot uses UV0. Base color and emissive are sRGB. The other three slots are linear. */
export type TerraProgrammaticTextures = Readonly<Partial<Record<TerraProgrammaticTextureSlot, TerraProgrammaticTexture | null>>>;

export interface TerraProgrammaticMaterial extends GltfMaterialParametersInput {
  readonly textures?: TerraProgrammaticTextures;
  readonly normalScale?: number;
  readonly occlusionStrength?: number;
}

export interface TerraPbrMaterialOptions {
  readonly baseColorFactor?: readonly number[];
  readonly metallicFactor?: number;
  readonly roughnessFactor?: number;
  readonly emissiveFactor?: readonly number[];
  readonly textures?: TerraProgrammaticTextures;
  readonly normalScale?: number;
  readonly occlusionStrength?: number;
  readonly doubleSided?: boolean;
}

export interface TerraProgrammaticMaterialChanges extends Omit<TerraPbrMaterialOptions, 'doubleSided'> {
  readonly materialIndex: number;
}

export interface TerraProgrammaticMaterialUpdate {
  readonly sceneGeneration: number;
  /** An omitted slot keeps its current texture. Null clears a slot. */
  readonly materials: readonly TerraProgrammaticMaterialChanges[];
}

interface TextureSnapshot extends Omit<TerraProgrammaticTexture, 'pixels'> {
  readonly pixels: Uint8Array<ArrayBuffer>;
}

type TextureSnapshots = Partial<Record<TerraProgrammaticTextureSlot, TextureSnapshot | null>>;

export interface ProgrammaticMaterialParameters {
  readonly parameters: GltfMaterialParameters;
  readonly normalScale: number;
  readonly occlusionStrength: number;
}

export interface ProgrammaticMaterialSnapshot extends ProgrammaticMaterialParameters {
  readonly textures: TextureSnapshots;
}

export interface ProgrammaticBoundTexture extends BaseColorTextureBinding {
  readonly texture: GPUTexture;
  readonly bytes: number;
}

export type ProgrammaticBoundTextures = Partial<Record<TerraProgrammaticTextureSlot, ProgrammaticBoundTexture>>;

export interface ProgrammaticGpuMaterial extends ProgrammaticMaterialParameters {
  readonly textures: ProgrammaticBoundTextures;
  readonly buffer: GPUBuffer;
  readonly group: GPUBindGroup;
}

function fail(message: string): never {
  throw new TerraStaticGlbRendererError(message);
}

function fields(value: unknown, allowed: readonly string[], label: string): void {
  if (!value || typeof value !== 'object' || Array.isArray(value) || Object.keys(value).some(key => !allowed.includes(key))) {
    fail('Invalid or unsupported programmatic ' + label);
  }
}

function color(value: readonly number[] | undefined, size: number, label: string): readonly number[] | undefined {
  if (value === undefined) return undefined;
  if (!Array.isArray(value) || value.length !== size ||
      !Array.from(value).every(c => Number.isFinite(c) && c >= 0 && c <= 1)) fail('Invalid material ' + label);
  return Array.from(value);
}

function factor(value: number, min: number, max: number, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(Math.fround(value)) || value < min || value > max) fail('Invalid material ' + label);
  return value;
}

function snapshotTextures(input: TerraProgrammaticTextures | undefined, charge: (bytes: number) => void): TextureSnapshots {
  const result: TextureSnapshots = {};
  if (input === undefined) return result;
  fields(input, programmaticTextureSlots, 'texture slots');
  for (const slot of programmaticTextureSlots) {
    const data = input[slot];
    if (data === null) { result[slot] = null; continue; }
    if (data === undefined) continue;
    fields(data, ['width', 'height', 'pixels', 'filter', 'wrapU', 'wrapV'], 'texture');
    const { width, height, pixels, filter, wrapU, wrapV } = data;
    const bytes = width * height * 4;
    if (![width, height, bytes].every(value => Number.isSafeInteger(value) && value > 0) ||
        (!(pixels instanceof Uint8Array) && !(pixels instanceof Uint8ClampedArray)) ||
        !(pixels.buffer instanceof ArrayBuffer) || (pixels.buffer as ArrayBuffer & { resizable?: boolean }).resizable === true ||
        pixels.byteLength !== bytes || (filter !== undefined && filter !== 'linear' && filter !== 'nearest') ||
        [wrapU, wrapV].some(wrap => wrap !== undefined && !['repeat', 'clamp-to-edge', 'mirror-repeat'].includes(wrap))) {
      fail('Invalid programmatic RGBA8 texture for ' + slot);
    }
    charge(bytes);
    result[slot] = { width, height, pixels: new Uint8Array(pixels), filter, wrapU, wrapV };
  }
  return result;
}

/** Construct an OPAQUE metallic-roughness material from flat factors and UV0 texture slots. */
export function createTerraPbrMaterial(options: TerraPbrMaterialOptions = {}): TerraProgrammaticMaterial {
  const { baseColorFactor, metallicFactor = 0, roughnessFactor, emissiveFactor, doubleSided, textures,
    normalScale, occlusionStrength } = options;
  const parameters = normalizeGltfMaterialParameters({
    pbrMetallicRoughness: { baseColorFactor: color(baseColorFactor, 4, 'baseColorFactor'), metallicFactor, roughnessFactor },
    emissiveFactor: color(emissiveFactor, 3, 'emissiveFactor'), doubleSided,
  });
  return { ...parameters, textures, normalScale, occlusionStrength };
}

export function snapshotProgrammaticMaterial(input: TerraProgrammaticMaterial, charge: (bytes: number) => void): ProgrammaticMaterialSnapshot {
  fields(input, ['pbrMetallicRoughness', 'emissiveFactor', 'alphaMode', 'alphaCutoff', 'doubleSided',
    'textures', 'normalScale', 'occlusionStrength'], 'material');
  const pbr = input.pbrMetallicRoughness;
  if (pbr !== undefined) fields(pbr, ['baseColorFactor', 'metallicFactor', 'roughnessFactor'], 'PBR factors');
  const parameters = normalizeGltfMaterialParameters({
    ...input, pbrMetallicRoughness: { ...pbr, baseColorFactor: color(pbr?.baseColorFactor, 4, 'baseColorFactor') },
    emissiveFactor: color(input.emissiveFactor, 3, 'emissiveFactor'),
  });
  if (parameters.alphaMode !== 'OPAQUE') fail('Programmatic materials require OPAQUE');
  return {
    parameters, normalScale: factor(input.normalScale ?? 1, -65504, 65504, 'normalScale'),
    occlusionStrength: factor(input.occlusionStrength ?? 1, 0, 1, 'occlusionStrength'),
    textures: snapshotTextures(input.textures, charge),
  };
}

function safeIndex(value: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 0) fail('Invalid programmatic ' + label);
}

export function snapshotProgrammaticMaterialUpdate(input: TerraProgrammaticMaterialUpdate, limit: number) {
  fields(input, ['sceneGeneration', 'materials'], 'material update');
  safeIndex(input.sceneGeneration, 'scene generation');
  if (!Array.isArray(input.materials) || input.materials.length > 1024) fail('Invalid programmatic material update count');
  let inputBytes = input.materials.length * 192, uploadBytes = 0;
  const checkBudget = () => {
    if (inputBytes > limit) fail('Programmatic material update exceeds pending snapshot budget');
  };
  checkBudget();
  const indexes = new Set<number>();
  const materials = Array.from(input.materials).map(entry => {
    fields(entry, ['materialIndex', 'baseColorFactor', 'metallicFactor', 'roughnessFactor', 'emissiveFactor',
      'normalScale', 'occlusionStrength', 'textures'], 'material changes');
    const { materialIndex, metallicFactor, roughnessFactor, normalScale, occlusionStrength, baseColorFactor, emissiveFactor } = entry;
    safeIndex(materialIndex, 'material index');
    if (indexes.has(materialIndex)) fail('Duplicate programmatic material update');
    indexes.add(materialIndex);
    return {
      materialIndex, baseColorFactor: color(baseColorFactor, 4, 'baseColorFactor'), emissiveFactor: color(emissiveFactor, 3, 'emissiveFactor'),
      metallicFactor: metallicFactor === undefined ? undefined : factor(metallicFactor, 0, 1, 'metallicFactor'),
      roughnessFactor: roughnessFactor === undefined ? undefined : factor(roughnessFactor, 0, 1, 'roughnessFactor'),
      normalScale: normalScale === undefined ? undefined : factor(normalScale, -65504, 65504, 'normalScale'),
      occlusionStrength: occlusionStrength === undefined ? undefined : factor(occlusionStrength, 0, 1, 'occlusionStrength'),
      textures: snapshotTextures(entry.textures, bytes => { inputBytes += bytes; uploadBytes += bytes; checkBudget(); }),
    };
  });
  return { sceneGeneration: input.sceneGeneration, materials, inputBytes, uploadBytes };
}

type MaterialPatch = ReturnType<typeof snapshotProgrammaticMaterialUpdate>['materials'][number];

export function applyProgrammaticMaterialFactors(prior: ProgrammaticMaterialParameters, patch: MaterialPatch): ProgrammaticMaterialParameters {
  const { parameters } = prior, pbr = parameters.pbrMetallicRoughness;
  return {
    parameters: normalizeGltfMaterialParameters({
      ...parameters, emissiveFactor: patch.emissiveFactor ?? parameters.emissiveFactor,
      pbrMetallicRoughness: {
        baseColorFactor: patch.baseColorFactor ?? pbr.baseColorFactor,
        metallicFactor: patch.metallicFactor ?? pbr.metallicFactor,
        roughnessFactor: patch.roughnessFactor ?? pbr.roughnessFactor,
      },
    }),
    normalScale: patch.normalScale ?? prior.normalScale, occlusionStrength: patch.occlusionStrength ?? prior.occlusionStrength,
  };
}

type TexturePresence = Partial<Record<TerraProgrammaticTextureSlot, unknown>>;

export function validateProgrammaticMaterialGeometry(primitive: StaticPrimitive, textures: TexturePresence): void {
  if (programmaticTextureSlots.some(slot => textures[slot]) && !primitive.attributes.TEXCOORD_0) {
    fail('Textured programmatic materials require TEXCOORD_0');
  }
  if (textures.normal && !primitive.attributes.TANGENT) fail('Programmatic normal maps require tangents');
}

export function describeProgrammaticMaterial(material: ProgrammaticMaterialParameters, textures: TextureSnapshots | ProgrammaticBoundTextures, index: number) {
  const { parameters, normalScale, occlusionStrength } = material;
  const info = (slot: TerraProgrammaticTextureSlot) => textures[slot] ? {
    index: index * programmaticTextureSlots.length + programmaticTextureSlots.indexOf(slot), texCoord: 0,
    colorSpace: slot === 'baseColor' || slot === 'emissive' ? 'srgb' as const : 'linear' as const,
  } : null;
  const normal = info('normal'), occlusion = info('occlusion');
  const descriptions = {
    baseColor: info('baseColor'), metallicRoughness: info('metallicRoughness'), emissive: info('emissive'),
    normal: normal ? { ...normal, scale: normalScale } : null,
    occlusion: occlusion ? { ...occlusion, strength: occlusionStrength } : null,
  };
  const pbr = parameters.pbrMetallicRoughness;
  const materialInfo: StaticMaterial = {
    baseColorFactor: Float32Array.from(pbr.baseColorFactor), metallicFactor: pbr.metallicFactor,
    roughnessFactor: pbr.roughnessFactor, emissiveFactor: Float32Array.from(parameters.emissiveFactor),
    alphaMode: 'OPAQUE', alphaCutoff: parameters.alphaCutoff, doubleSided: parameters.doubleSided,
    ...(programmaticTextureSlots.some(slot => textures[slot]) ? { textureInfos: descriptions satisfies StaticTextureInfos } : {}),
  };
  const descriptor: GltfMaterialDescriptor = { sourceIndex: index, parameters, textures: descriptions };
  return { materialInfo, descriptor };
}

export function stageProgrammaticTextures(device: GPUDevice, prior: ProgrammaticBoundTextures, patch: TextureSnapshots, owned: GPUTexture[]) {
  const textures = { ...prior };
  for (const slot of programmaticTextureSlots) {
    const input = patch[slot];
    if (input === undefined) continue;
    if (input === null) { delete textures[slot]; continue; }
    const { width, height, filter = 'linear', wrapU = 'repeat', wrapV = 'repeat', pixels } = input;
    if (width > device.limits.maxTextureDimension2D || height > device.limits.maxTextureDimension2D) fail('Programmatic texture exceeds device dimensions');
    const sampler = device.createSampler({ magFilter: filter, minFilter: filter, addressModeU: wrapU, addressModeV: wrapV });
    const format = slot === 'baseColor' || slot === 'emissive' ? 'rgba8unorm-srgb' : 'rgba8unorm';
    const texture = device.createTexture({
      label: 'Terra programmatic ' + slot, size: [width, height], format,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    owned.push(texture);
    device.queue.writeTexture({ texture }, pixels, { bytesPerRow: width * 4, rowsPerImage: height }, [width, height]);
    textures[slot] = { texture, view: texture.createView(), sampler, bytes: pixels.byteLength };
  }
  return textures;
}

export function packProgrammaticMaterial(material: ProgrammaticMaterialParameters, description: StaticMaterial, normalOcclusion: boolean) {
  const packed = packMaterial(description);
  packed[11] = material.normalScale;
  packed[14] = material.occlusionStrength;
  return normalOcclusion ? packTerraViewerNormalOcclusionMaterialPayload(packed, packViewerNormalOcclusionUvRows({})) : packed;
}

type PbrTextureBindings = Partial<Record<TerraProgrammaticTextureSlot, BaseColorTextureBinding>>;

/** Shared bind-group ABI for glTF and programmatic metallic-roughness materials. */
export function staticPbrMaterialBindings(layouts: RendererLayouts, buffer: GPUBuffer, bytes: number, textures: PbrTextureBindings): GPUBindGroupEntry[] {
  const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer, offset: 0, size: bytes } }];
  const fallback = [0, 1, 2, 3, 0] as const;
  for (const [i, slot] of programmaticTextureSlots.entries()) {
    const texture = textures[slot];
    entries.push(
      { binding: 2 * i + 1, resource: texture?.view ?? layouts.fallbacks[fallback[i]!]!.createView() },
      { binding: 2 * i + 2, resource: texture?.sampler ?? layouts.sampler },
    );
  }
  return entries;
}

export function createProgrammaticMaterialGroup(device: GPUDevice, layouts: RendererLayouts, buffer: GPUBuffer,
  bytes: number, textures: ProgrammaticBoundTextures, index: number): GPUBindGroup {
  return device.createBindGroup({
    label: 'Terra static material bind group ' + index, layout: layouts.material,
    entries: staticPbrMaterialBindings(layouts, buffer, bytes, textures),
  });
}

export function disposeProgrammaticTextures(owned: Iterable<GPUTexture>): void {
  for (const texture of owned) {
    try { texture.destroy(); } catch { /* Device loss can invalidate allocations. */ }
  }
}
