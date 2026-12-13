/**
 * Extract core glTF 2.0 material parameters and texture references.
 *
 * This produces CPU-side descriptors only. It does not resolve texture images,
 * check that a mesh has the requested UV attribute, bind GPU resources, or draw.
 */
import {
  normalizeGltfMaterialParameters,
  type GltfMaterialParameters,
} from '../../materials/pbr.ts';
import {
  KHR_TEXTURE_TRANSFORM,
  prepareGltfTextureTransformGpuInputs,
  resolveGltfTextureTransform,
  type GltfTextureTransformDescriptor,
} from './gltf-texture-transform.ts';
import {
  KHR_MATERIALS_EMISSIVE_STRENGTH,
  resolveGltfEmissiveStrengthDescriptors,
} from './gltf-emissive-strength.ts';
import { KHR_MATERIALS_UNLIT } from './gltf-unlit-materials.ts';
import { KHR_MATERIALS_IOR, resolveGltfIorMaterialDescriptors } from './gltf-ior-materials.ts';
import { KHR_MATERIALS_CLEARCOAT, resolveGltfClearcoatMaterialDescriptors } from './gltf-clearcoat-materials.ts';
import { prepareGltfClearcoatTextureMaterials } from './gltf-clearcoat-texture-pbr.ts';
import { KHR_MATERIALS_SPECULAR } from './gltf-specular-materials.ts';
import { KHR_MATERIALS_SHEEN, resolveGltfSheenMaterialDescriptors, type GltfSheenMaterialDescriptor } from './gltf-sheen-materials.ts';
import {
  KHR_MATERIALS_TRANSMISSION,
  KHR_MATERIALS_VOLUME,
  resolveGltfTransmissionMaterialDescriptors,
  type GltfTransmissionMaterialDescriptor,
} from './gltf-transmission-materials.ts';
import { resolveGltfIorSpecularMaterialDescriptors, type GltfIorSpecularMaterialDescriptor } from './gltf-ior-specular-pbr.ts';
import { resolveTerraViewerIorSpecularClearcoatDescriptors } from '../../viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';

export type GltfMaterialTextureColorSpace = 'srgb' | 'linear';
export type GltfIorClearcoatHandling = 'reject' | 'external' | 'textured-external';
export type GltfIorSpecularHandling = 'reject' | 'external' | 'textured-external';

export const KHR_MATERIALS_ANISOTROPY = 'KHR_materials_anisotropy';
export const KHR_MATERIALS_IRIDESCENCE = 'KHR_materials_iridescence';

export const GLTF_LAYERED_MATERIAL_EXTENSIONS: ReadonlySet<string> = new Set([
  KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT, KHR_MATERIALS_SHEEN,
]);

/** Validate shared layer capabilities before projecting their individual descriptors. */
export function validateGltfLayeredMaterialExtensions(document: GltfMaterialDocument): void {
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  for (const [index, value] of materials.entries()) {
    const label = `materials[${index}].extensions`;
    const material = object(value, `materials[${index}]`);
    if (material.extensions === undefined) continue;
    const extensions = object(material.extensions, label);
    const names = Object.keys(extensions);
    if (!names.some((name) => GLTF_LAYERED_MATERIAL_EXTENSIONS.has(name))) continue;
    const hasTransmission = Object.hasOwn(extensions, KHR_MATERIALS_TRANSMISSION);
    const hasSurfaceLayer = names.some((name) =>
      name !== KHR_MATERIALS_IOR && GLTF_LAYERED_MATERIAL_EXTENSIONS.has(name));
    if (hasTransmission && !hasSurfaceLayer) continue;
    const unsupported = names.filter((name) =>
      !GLTF_LAYERED_MATERIAL_EXTENSIONS.has(name) && name !== KHR_MATERIALS_EMISSIVE_STRENGTH);
    if (unsupported.length > 0) {
      throw new GltfMaterialError(`${label} combines layered materials with unsupported material extension(s): ${unsupported.join(', ')}`);
    }
  }
}

export interface GltfTextureInfoDescriptor {
  /** Index into the glTF textures[] array. */
  index: number;
  /** Effective glTF TEXCOORD_n set after any extension override. */
  texCoord: number;
  /** Present only when KHR_texture_transform was explicitly enabled. */
  textureTransform?: GltfTextureTransformDescriptor;
  /** glTF transfer-function semantics for this material texture channel. */
  colorSpace: GltfMaterialTextureColorSpace;
}

export interface GltfNormalTextureDescriptor extends GltfTextureInfoDescriptor {
  /** glTF normal scale; any finite number is retained. */
  scale: number;
}

export interface GltfOcclusionTextureDescriptor extends GltfTextureInfoDescriptor {
  /** glTF occlusion strength in the inclusive range [0, 1]. */
  strength: number;
}

export interface GltfMaterialTextures {
  baseColor: GltfTextureInfoDescriptor | null;
  metallicRoughness: GltfTextureInfoDescriptor | null;
  normal: GltfNormalTextureDescriptor | null;
  occlusion: GltfOcclusionTextureDescriptor | null;
  emissive: GltfTextureInfoDescriptor | null;
}

export interface GltfMaterialDescriptor {
  /** Original materials[] index, or null for the implicit glTF default material. */
  sourceIndex: number | null;
  name?: string;
  parameters: GltfMaterialParameters;
  textures: GltfMaterialTextures;
  transmission?: GltfTransmissionMaterialDescriptor;
}

export interface GltfMaterialDocument {
  materials?: unknown;
  textures?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

/**
 * Parse IOR and textured clearcoat from a document whose required extensions
 * have already been validated by the enclosing static importer.
 */
export function resolveGltfTexturedIorClearcoatDescriptors(document: GltfMaterialDocument) {
  const handled = new Set<string>([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]);
  const required = Array.isArray(document.extensionsRequired)
    ? document.extensionsRequired.filter((name) => handled.has(name as string))
    : document.extensionsRequired;
  const materials = Array.isArray(document.materials) ? document.materials.map((value, index) => {
    const material = object(value, `materials[${index}]`);
    if (material.extensions === undefined) return material;
    const extensions = object(material.extensions, `materials[${index}].extensions`);
    return { ...material, extensions: Object.fromEntries(Object.entries(extensions).filter(([name]) => handled.has(name))) };
  }) : document.materials;
  const view = {
    ...document, materials,
    extensionsRequired: Array.isArray(required) && required.length === 0 ? undefined : required,
  };
  return {
    ior: resolveGltfIorMaterialDescriptors(view).materials,
    clearcoat: prepareGltfClearcoatTextureMaterials(view, { enabled: true }).materials,
  };
}

interface GltfTexturedIorSpecularDescriptor {
  readonly factors: GltfIorSpecularMaterialDescriptor;
  readonly colorTexture: GltfTextureInfoDescriptor | null;
  readonly strengthTexture: GltfTextureInfoDescriptor | null;
}

/** Resolve specular slots and reuse factor validation on an extension-only document view. */
export function resolveGltfTexturedIorSpecularDescriptors(
  document: GltfMaterialDocument,
  textureCount = document.textures === undefined ? 0 : array(document.textures, 'textures').length,
): readonly GltfTexturedIorSpecularDescriptor[] {
  const textureDocument = {
    textures: document.textures,
    extensionsUsed: document.extensionsUsed,
  };
  const slots: Omit<GltfTexturedIorSpecularDescriptor, 'factors'>[] = [];
  const materials = (document.materials === undefined ? [] : array(document.materials, 'materials')).map((value, index) => {
    const label = `materials[${index}]`;
    const material = object(value, label);
    const extensions = material.extensions === undefined ? {} : object(material.extensions, `${label}.extensions`);
    const factorExtensions: Record<string, unknown> = {};
    if (Object.hasOwn(extensions, KHR_MATERIALS_IOR)) {
      factorExtensions[KHR_MATERIALS_IOR] = extensions[KHR_MATERIALS_IOR];
    }
    const specularLabel = `${label}.extensions.${KHR_MATERIALS_SPECULAR}`;
    let colorTexture = null;
    let strengthTexture = null;
    if (Object.hasOwn(extensions, KHR_MATERIALS_SPECULAR)) {
      const payload = object(extensions[KHR_MATERIALS_SPECULAR], specularLabel);
      const { specularColorTexture, specularTexture, ...factors } = payload;
      factorExtensions[KHR_MATERIALS_SPECULAR] = factors;
      colorTexture = textureInfo(specularColorTexture, `${specularLabel}.specularColorTexture`, textureDocument, textureCount, 'srgb', 'external', true);
      strengthTexture = textureInfo(specularTexture, `${specularLabel}.specularTexture`, textureDocument, textureCount, 'linear', 'external', true);
      for (const info of [colorTexture, strengthTexture]) {
        if (info?.textureTransform) {
          try {
            prepareGltfTextureTransformGpuInputs(info.textureTransform);
          } catch (error) {
            const detail = error instanceof Error ? error.message : String(error);
            throw new GltfMaterialError(`${specularLabel} texture transform is invalid: ${detail}`);
          }
        }
      }
    }
    slots.push({ colorTexture, strengthTexture });
    return { extensions: factorExtensions };
  });
  try {
    const { materials: factors } = resolveGltfIorSpecularMaterialDescriptors({
      materials,
      extensionsUsed: document.extensionsUsed,
    });
    return factors.map((factor, index) => ({ factors: factor, ...slots[index]! }));
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new GltfMaterialError(detail);
  }
}

/** Keep triple rows available to the legacy combined descriptor parser. */
export function projectGltfFactorOnlyTripleMaterials<T extends GltfMaterialDocument>(document: T): T {
  if (!Array.isArray(document.materials)) return document;
  const names = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT];
  const required = Array.isArray(document.extensionsRequired)
    ? document.extensionsRequired.filter((name) => names.includes(name))
    : document.extensionsRequired;
  const materials = document.materials.map((value, index) => {
    const label = `materials[${index}]`;
    const material = object(value, label);
    const extensions = material.extensions === undefined ? {} : object(material.extensions, `${label}.extensions`);
    return Object.hasOwn(extensions, KHR_MATERIALS_SPECULAR) && Object.hasOwn(extensions, KHR_MATERIALS_CLEARCOAT)
      ? material : {};
  });
  return { ...document, materials, extensionsRequired: required };
}

/**
 * Resolve the static sheen subset after the caller has checked the document's
 * required extensions. Other materials retain their original source indices.
 */
export function resolveGltfStaticSheenDescriptors(
  document: GltfMaterialDocument,
  layeredMaterialsHandling: 'reject' | 'external' = 'reject',
): ReadonlyMap<number, GltfSheenMaterialDescriptor> {
  const sheenIndices: number[] = [];
  const materials = (document.materials === undefined ? [] : array(document.materials, 'materials')).map((value, index) => {
    const label = `materials[${index}].extensions`;
    const material = object(value, `materials[${index}]`);
    if (material.extensions === undefined) return {};
    const extensions = object(material.extensions, label);
    if (!Object.hasOwn(extensions, KHR_MATERIALS_SHEEN)) return {};
    const unsupported = Object.keys(extensions).filter((name) =>
      name !== KHR_MATERIALS_SHEEN && name !== KHR_MATERIALS_EMISSIVE_STRENGTH &&
      (layeredMaterialsHandling !== 'external' || !GLTF_LAYERED_MATERIAL_EXTENSIONS.has(name)));
    if (unsupported.length > 0) {
      throw new GltfMaterialError(`${label} combines KHR_materials_sheen with unsupported material extension(s): ${unsupported.join(', ')}`);
    }
    sheenIndices.push(index);
    return { extensions: { [KHR_MATERIALS_SHEEN]: extensions[KHR_MATERIALS_SHEEN] } };
  });

  if (sheenIndices.length === 0) return new Map();
  const required = Array.isArray(document.extensionsRequired)
    ? document.extensionsRequired.filter((name) => name === KHR_MATERIALS_SHEEN)
    : document.extensionsRequired;
  const descriptors = resolveGltfSheenMaterialDescriptors({
    materials,
    textures: document.textures,
    extensionsUsed: document.extensionsUsed,
    extensionsRequired: Array.isArray(required) && required.length === 0 ? undefined : required,
  });
  return new Map(sheenIndices.map((index) => [index, descriptors.materials[index]!]));
}

export interface GltfMaterialResolverOptions {
  /** KHR_lights_punctual is validated and consumed by a separate scene-light owner. */
  punctualLightsHandling?: 'reject' | 'external';
  /** Validate and expose KHR_texture_transform for an external UV consumer. Defaults to reject. */
  textureTransformHandling?: 'reject' | 'external';
  /** Preserve structurally valid texture coordinate indices for a separate feature validator. */
  textureCoordinateHandling?: 'strict' | 'external';
  /** Validate and allow KHR_materials_emissive_strength for an external shader. Defaults to reject. */
  emissiveStrengthHandling?: 'reject' | 'external';
  /** Allow KHR_materials_unlit only when a separate unlit descriptor/shader handles it. Defaults to reject. */
  unlitHandling?: 'reject' | 'external';
  /** Validate IOR and clearcoat for an external shader. Only textured-external accepts clearcoat UV transforms. */
  iorClearcoatHandling?: GltfIorClearcoatHandling;
  /** Validate IOR and specular for an external shader. The textured mode accepts specular TextureInfo. */
  iorSpecularHandling?: GltfIorSpecularHandling;
  /** Validate factor-only KHR_materials_ior + KHR_materials_specular + KHR_materials_clearcoat for a combined external shader. Defaults to reject. */
  iorSpecularClearcoatHandling?: 'reject' | 'external';
  /** Compose the textured dielectric and sheen extensions in one external material. */
  layeredMaterialsHandling?: 'reject' | 'external';
  /** Validate transmission, volume, and their IOR data for an external glass shader. */
  transmissionHandling?: 'reject' | 'external';
  /** Validate KHR_materials_sheen for an external static material shader. */
  sheenHandling?: 'external';
  /** Validate KHR_materials_anisotropy for an external static material shader. */
  anisotropyHandling?: 'external';
  /** Validate KHR_materials_iridescence for an external static material shader. */
  iridescenceHandling?: 'external';
  /** Delegate KHR_texture_basisu image resolution to the asset consumer. */
  basisTextureHandling?: 'external';
}

export interface GltfMaterialDescriptors {
  /** Entries corresponding to glTF materials[] in source order. */
  materials: readonly GltfMaterialDescriptor[];
  /** Use when a primitive omits its material property. */
  defaultMaterial: GltfMaterialDescriptor;
}

export class GltfMaterialError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMaterialError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfMaterialError(`${label} must be an object`);
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfMaterialError(`${label} must be an array`);
  return value;
}

function rejectExtensions(value: unknown, label: string): void {
  if (value === undefined) return;
  const extensions = object(value, label);
  const names = Object.keys(extensions);
  if (names.length > 0) {
    throw new GltfMaterialError(`${label} are unsupported: ${names.join(', ')}`);
  }
}

function indexValue(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfMaterialError(`${label} must be a non-negative safe integer`);
  }
  return value;
}

function textureInfoCore(
  value: unknown,
  label: string,
  document: GltfMaterialDocument,
  textureCount: number,
  textureTransformHandling: 'reject' | 'external',
  preserveTexCoord: boolean,
): { index: number; texCoord: number; textureTransform?: GltfTextureTransformDescriptor } {
  const info = object(value, label);
  const index = indexValue(info.index, `${label}.index`);
  if (index >= textureCount) {
    throw new GltfMaterialError(`${label}.index ${index} references missing texture; textures length is ${textureCount}`);
  }

  if (textureTransformHandling === 'external') {
    try {
      const transform = resolveGltfTextureTransform(document, info);
      return {
        index,
        texCoord: transform.texCoord,
        ...(transform.transformed ? { textureTransform: transform } : {}),
      };
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(`${label} is invalid: ${detail}`);
    }
  }

  rejectExtensions(info.extensions, `${label}.extensions`);
  const texCoord = info.texCoord === undefined ? 0 : indexValue(info.texCoord, `${label}.texCoord`);
  if (texCoord !== 0 && !preserveTexCoord) {
    throw new GltfMaterialError(
      `${label}.texCoord ${texCoord} is unsupported; Terra material descriptors support only TEXCOORD_0`,
    );
  }
  return { index, texCoord };
}

function textureInfo(
  value: unknown,
  label: string,
  document: GltfMaterialDocument,
  textureCount: number,
  colorSpace: GltfMaterialTextureColorSpace,
  textureTransformHandling: 'reject' | 'external',
  preserveTexCoord: boolean,
): GltfTextureInfoDescriptor | null {
  if (value === undefined) return null;
  return { ...textureInfoCore(value, label, document, textureCount, textureTransformHandling, preserveTexCoord), colorSpace };
}

function standaloneMaterialExtension(
  value: unknown,
  index: number,
  document: GltfMaterialDocument,
  extensionName: string,
  fields: readonly string[],
): { label: string; payload: JsonObject } | undefined {
  const materialLabel = `materials[${index}]`;
  const material = object(value, materialLabel);
  if (material.extensions === undefined) return;
  const extensions = object(material.extensions, `${materialLabel}.extensions`);
  if (!Object.hasOwn(extensions, extensionName)) return;
  if (!Array.isArray(document.extensionsUsed) || !document.extensionsUsed.includes(extensionName)) {
    throw new GltfMaterialError(`${materialLabel} uses ${extensionName} without declaring it in extensionsUsed`);
  }
  const incompatible = Object.keys(extensions).filter((name) =>
    name !== extensionName && name !== KHR_MATERIALS_EMISSIVE_STRENGTH);
  if (incompatible.length > 0) {
    throw new GltfMaterialError(`${materialLabel} combines ${extensionName} with unsupported material extension(s): ${incompatible.join(', ')}`);
  }
  const label = `${materialLabel}.extensions.${extensionName}`;
  const payload = object(extensions[extensionName], label);
  const unsupported = Object.keys(payload).find((name) =>
    !fields.includes(name) && name !== 'extensions' && name !== 'extras');
  if (unsupported) throw new GltfMaterialError(`${label} has unsupported property "${unsupported}"`);
  rejectExtensions(payload.extensions, `${label}.extensions`);
  return { label, payload };
}

function linearUv0TextureInfo(
  value: unknown,
  label: string,
  textureDocument: GltfMaterialDocument,
  textureCount: number,
): GltfTextureInfoDescriptor | null {
  const texture = textureInfo(value, label, textureDocument, textureCount, 'linear', 'external', true);
  if (texture && texture.texCoord !== 0) {
    throw new GltfMaterialError(`${label} supports only TEXCOORD_0`);
  }
  if (texture?.textureTransform) {
    try {
      prepareGltfTextureTransformGpuInputs(texture.textureTransform);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(`${label} transform is invalid: ${detail}`);
    }
  }
  return texture;
}

export interface GltfAnisotropyMaterialDescriptor {
  readonly strength: number;
  readonly rotation: number;
  readonly texture: GltfTextureInfoDescriptor | null;
}

/** Resolve the static authored anisotropy parameters and linear texture slot. */
export function resolveGltfAnisotropyMaterialDescriptors(
  document: GltfMaterialDocument,
  textureCount = document.textures === undefined ? 0 : array(document.textures, 'textures').length,
): ReadonlyMap<number, GltfAnisotropyMaterialDescriptor> {
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  const descriptors = new Map<number, GltfAnisotropyMaterialDescriptor>();
  const textureDocument = { extensionsUsed: document.extensionsUsed };
  for (const [index, value] of materials.entries()) {
    const extension = standaloneMaterialExtension(value, index, document, KHR_MATERIALS_ANISOTROPY, [
      'anisotropyStrength', 'anisotropyRotation', 'anisotropyTexture',
    ]);
    if (!extension) continue;
    const { label, payload } = extension;
    const strength = payload.anisotropyStrength === undefined ? 0 : payload.anisotropyStrength;
    if (typeof strength !== 'number' || !Number.isFinite(strength) || strength < 0 || strength > 1) {
      throw new GltfMaterialError(`${label}.anisotropyStrength must be finite and between 0 and 1`);
    }
    const rotation = payload.anisotropyRotation === undefined ? 0 : payload.anisotropyRotation;
    if (typeof rotation !== 'number' || !Number.isFinite(rotation)) {
      throw new GltfMaterialError(`${label}.anisotropyRotation must be finite`);
    }
    const texture = linearUv0TextureInfo(payload.anisotropyTexture, `${label}.anisotropyTexture`, textureDocument, textureCount);
    descriptors.set(index, { strength, rotation, texture });
  }
  return descriptors;
}

export interface GltfIridescenceMaterialDescriptor {
  readonly factor: number;
  readonly ior: number;
  readonly thicknessMinimum: number;
  readonly thicknessMaximum: number;
  readonly factorTexture: GltfTextureInfoDescriptor | null;
  readonly thicknessTexture: GltfTextureInfoDescriptor | null;
}

function iridescenceNumber(
  payload: JsonObject,
  property: string,
  label: string,
  fallback: number,
  minimum: number,
  maximum = Infinity,
): number {
  const value = payload[property] === undefined ? fallback : payload[property];
  if (typeof value !== 'number' || !Number.isFinite(Math.fround(value)) || value < minimum || value > maximum) {
    const range = Number.isFinite(maximum) ? `between ${minimum} and ${maximum}` : `at least ${minimum}`;
    throw new GltfMaterialError(`${label}.${property} must be a finite Float32 value ${range}`);
  }
  return value;
}

/** Resolve a standalone thin-film material and its two independent linear UV0 slots. */
export function resolveGltfIridescenceMaterialDescriptors(
  document: GltfMaterialDocument,
  textureCount = document.textures === undefined ? 0 : array(document.textures, 'textures').length,
): ReadonlyMap<number, GltfIridescenceMaterialDescriptor> {
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  const descriptors = new Map<number, GltfIridescenceMaterialDescriptor>();
  const textureDocument = { extensionsUsed: document.extensionsUsed };
  for (const [index, value] of materials.entries()) {
    const extension = standaloneMaterialExtension(value, index, document, KHR_MATERIALS_IRIDESCENCE, [
      'iridescenceFactor', 'iridescenceIor', 'iridescenceThicknessMinimum', 'iridescenceThicknessMaximum',
      'iridescenceTexture', 'iridescenceThicknessTexture',
    ]);
    if (!extension) continue;
    const { label, payload } = extension;
    descriptors.set(index, {
      factor: iridescenceNumber(payload, 'iridescenceFactor', label, 0, 0, 1),
      ior: iridescenceNumber(payload, 'iridescenceIor', label, 1.3, 1),
      thicknessMinimum: iridescenceNumber(payload, 'iridescenceThicknessMinimum', label, 100, 0),
      thicknessMaximum: iridescenceNumber(payload, 'iridescenceThicknessMaximum', label, 400, 0),
      factorTexture: linearUv0TextureInfo(payload.iridescenceTexture, `${label}.iridescenceTexture`, textureDocument, textureCount),
      thicknessTexture: linearUv0TextureInfo(payload.iridescenceThicknessTexture, `${label}.iridescenceThicknessTexture`, textureDocument, textureCount),
    });
  }
  return descriptors;
}

function normalTextureInfo(
  value: unknown,
  label: string,
  document: GltfMaterialDocument,
  textureCount: number,
  textureTransformHandling: 'reject' | 'external',
  preserveTexCoord: boolean,
): GltfNormalTextureDescriptor | null {
  if (value === undefined) return null;
  const info = object(value, label);
  const core = textureInfoCore(info, label, document, textureCount, textureTransformHandling, preserveTexCoord);
  const scale = info.scale === undefined ? 1 : info.scale;
  if (typeof scale !== 'number' || !Number.isFinite(scale)) {
    throw new GltfMaterialError(`${label}.scale must be a finite number`);
  }
  return { ...core, colorSpace: 'linear', scale };
}

function occlusionTextureInfo(
  value: unknown,
  label: string,
  document: GltfMaterialDocument,
  textureCount: number,
  textureTransformHandling: 'reject' | 'external',
  preserveTexCoord: boolean,
): GltfOcclusionTextureDescriptor | null {
  if (value === undefined) return null;
  const info = object(value, label);
  const core = textureInfoCore(info, label, document, textureCount, textureTransformHandling, preserveTexCoord);
  const strength = info.strength === undefined ? 1 : info.strength;
  if (typeof strength !== 'number' || !Number.isFinite(strength)) {
    throw new GltfMaterialError(`${label}.strength must be a finite number`);
  }
  if (strength < 0 || strength > 1) {
    throw new GltfMaterialError(`${label}.strength must be between 0 and 1`);
  }
  return { ...core, colorSpace: 'linear', strength };
}

function defaultTextures(): GltfMaterialTextures {
  return {
    baseColor: null,
    metallicRoughness: null,
    normal: null,
    occlusion: null,
    emissive: null,
  };
}

function defaultMaterial(): GltfMaterialDescriptor {
  return {
    sourceIndex: null,
    parameters: normalizeGltfMaterialParameters(),
    textures: defaultTextures(),
  };
}

function materialDescriptor(
  value: unknown,
  materialIndex: number,
  document: GltfMaterialDocument,
  textureCount: number,
  textureTransformHandling: 'reject' | 'external',
  preserveTexCoord: boolean,
  emissiveStrengthHandling: 'reject' | 'external',
  unlitHandling: 'reject' | 'external',
  iorClearcoatHandling: GltfIorClearcoatHandling,
  iorSpecularHandling: GltfIorSpecularHandling,
  iorSpecularClearcoatHandling: 'reject' | 'external',
  sheenExternal: boolean,
  layeredMaterialsHandling: 'reject' | 'external',
  anisotropyExternal: boolean,
  iridescenceExternal: boolean,
  transmission: GltfTransmissionMaterialDescriptor | null | undefined,
): GltfMaterialDescriptor {
  const label = `materials[${materialIndex}]`;
  const material = object(value, label);
  if (material.extensions !== undefined) {
    const extensions = object(material.extensions, `${label}.extensions`);
    const unsupported = Object.keys(extensions).filter((name) =>
      (name !== KHR_MATERIALS_EMISSIVE_STRENGTH || emissiveStrengthHandling !== 'external') &&
      (name !== KHR_MATERIALS_UNLIT || unlitHandling !== 'external') &&
      (name !== KHR_MATERIALS_SHEEN || !sheenExternal) &&
      (name !== KHR_MATERIALS_ANISOTROPY || !anisotropyExternal) &&
      (name !== KHR_MATERIALS_IRIDESCENCE || !iridescenceExternal) &&
      (name !== KHR_MATERIALS_IOR || (iorClearcoatHandling === 'reject' && iorSpecularHandling === 'reject' && iorSpecularClearcoatHandling !== 'external' && !transmission)) &&
      ((name !== KHR_MATERIALS_TRANSMISSION && name !== KHR_MATERIALS_VOLUME) || !transmission) &&
      (name !== KHR_MATERIALS_CLEARCOAT || (iorClearcoatHandling === 'reject' && iorSpecularClearcoatHandling !== 'external')) &&
      (name !== KHR_MATERIALS_SPECULAR || (iorSpecularHandling === 'reject' && iorSpecularClearcoatHandling !== 'external')));
    if (iorSpecularHandling !== 'reject' && iorClearcoatHandling !== 'reject' &&
        iorSpecularClearcoatHandling !== 'external' && layeredMaterialsHandling !== 'external' &&
        Object.hasOwn(extensions, KHR_MATERIALS_SPECULAR) && Object.hasOwn(extensions, KHR_MATERIALS_CLEARCOAT)) {
      throw new GltfMaterialError(`${label} combines IOR+specular with clearcoat, which this resolver does not support together`);
    }
    if (unsupported.length > 0) {
      throw new GltfMaterialError(`${label}.extensions are unsupported: ${unsupported.join(', ')}`);
    }
  }
  if (material.name !== undefined && typeof material.name !== 'string') {
    throw new GltfMaterialError(`${label}.name must be a string`);
  }

  const pbrValue = material.pbrMetallicRoughness === undefined
    ? {}
    : object(material.pbrMetallicRoughness, `${label}.pbrMetallicRoughness`);
  rejectExtensions(pbrValue.extensions, `${label}.pbrMetallicRoughness.extensions`);

  let parameters: GltfMaterialParameters;
  try {
    parameters = normalizeGltfMaterialParameters(material);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new GltfMaterialError(`${label} has invalid core material parameters: ${detail}`);
  }

  return {
    sourceIndex: materialIndex,
    ...(transmission ? { transmission } : {}),
    ...(material.name === undefined ? {} : { name: material.name }),
    parameters,
    textures: {
      baseColor: textureInfo(
        pbrValue.baseColorTexture,
        `${label}.pbrMetallicRoughness.baseColorTexture`,
        document,
        textureCount,
        'srgb',
        textureTransformHandling,
        preserveTexCoord,
      ),
      metallicRoughness: textureInfo(
        pbrValue.metallicRoughnessTexture,
        `${label}.pbrMetallicRoughness.metallicRoughnessTexture`,
        document,
        textureCount,
        'linear',
        textureTransformHandling,
        preserveTexCoord,
      ),
      normal: normalTextureInfo(material.normalTexture, `${label}.normalTexture`, document, textureCount, textureTransformHandling, preserveTexCoord),
      occlusion: occlusionTextureInfo(material.occlusionTexture, `${label}.occlusionTexture`, document, textureCount, textureTransformHandling, preserveTexCoord),
      emissive: textureInfo(material.emissiveTexture, `${label}.emissiveTexture`, document, textureCount, 'srgb', textureTransformHandling, preserveTexCoord),
    },
  };
}

/**
 * Normalize core material factors and extract core textureInfo links.
 *
 * textureCount is the length of the already parsed glTF textures[] array. Texture
 * indexes are bounds-checked here, but this function does not resolve those
 * indexes to image pixels or GPU objects.
 */
export function resolveGltfMaterialDescriptors(
  documentValue: GltfMaterialDocument,
  textureCount: number,
  options: GltfMaterialResolverOptions = {},
): GltfMaterialDescriptors {
  if (!Number.isSafeInteger(textureCount) || textureCount < 0) {
    throw new GltfMaterialError('textureCount must be a non-negative safe integer');
  }
  const document = object(documentValue, 'glTF document');
  const textureTransformHandling = options.textureTransformHandling ?? 'reject';
  if (textureTransformHandling !== 'reject' && textureTransformHandling !== 'external') {
    throw new GltfMaterialError('textureTransformHandling must be reject or external');
  }
  const textureCoordinateHandling = options.textureCoordinateHandling ?? 'strict';
  if (textureCoordinateHandling !== 'strict' && textureCoordinateHandling !== 'external') {
    throw new GltfMaterialError('textureCoordinateHandling must be strict or external');
  }
  const emissiveStrengthHandling = options.emissiveStrengthHandling ?? 'reject';
  if (emissiveStrengthHandling !== 'reject' && emissiveStrengthHandling !== 'external') {
    throw new GltfMaterialError('emissiveStrengthHandling must be reject or external');
  }
  const unlitHandling = options.unlitHandling ?? 'reject';
  if (unlitHandling !== 'reject' && unlitHandling !== 'external') {
    throw new GltfMaterialError('unlitHandling must be reject or external');
  }
  const iorClearcoatHandling = options.iorClearcoatHandling ?? 'reject';
  if (iorClearcoatHandling !== 'reject' && iorClearcoatHandling !== 'external' && iorClearcoatHandling !== 'textured-external') {
    throw new GltfMaterialError('iorClearcoatHandling must be reject, external, or textured-external');
  }
  const iorSpecularHandling = options.iorSpecularHandling ?? 'reject';
  if (iorSpecularHandling !== 'reject' && iorSpecularHandling !== 'external' && iorSpecularHandling !== 'textured-external') {
    throw new GltfMaterialError('iorSpecularHandling must be reject, external, or textured-external');
  }
  const iorSpecularClearcoatHandling = options.iorSpecularClearcoatHandling ?? 'reject';
  if (iorSpecularClearcoatHandling !== 'reject' && iorSpecularClearcoatHandling !== 'external') {
    throw new GltfMaterialError('iorSpecularClearcoatHandling must be reject or external');
  }
  const transmissionHandling = options.transmissionHandling ?? 'reject';
  if (transmissionHandling !== 'reject' && transmissionHandling !== 'external') {
    throw new GltfMaterialError('transmissionHandling must be reject or external');
  }
  const layeredMaterialsHandling = options.layeredMaterialsHandling ?? 'reject';
  if (layeredMaterialsHandling !== 'reject' && layeredMaterialsHandling !== 'external') {
    throw new GltfMaterialError('layeredMaterialsHandling must be reject or external');
  }
  const sheenExternal = options.sheenHandling === 'external';
  const anisotropyExternal = options.anisotropyHandling === 'external';
  const iridescenceExternal = options.iridescenceHandling === 'external';
  const sheenRequired = sheenExternal && Array.isArray(document.extensionsRequired) &&
    document.extensionsRequired.includes(KHR_MATERIALS_SHEEN);
  const punctualLightsHandling = options.punctualLightsHandling ?? 'reject';
  if (punctualLightsHandling !== 'reject' && punctualLightsHandling !== 'external') {
    throw new GltfMaterialError('punctualLightsHandling must be reject or external');
  }
  const enabledExternalExtensions = new Set<string>([
    ...(punctualLightsHandling === 'external' ? ['KHR_lights_punctual'] : []),
    ...(textureTransformHandling === 'external' || iorClearcoatHandling === 'textured-external' ||
      iorSpecularHandling === 'textured-external' || anisotropyExternal || iridescenceExternal ? [KHR_TEXTURE_TRANSFORM] : []),
    ...(emissiveStrengthHandling === 'external' ? [KHR_MATERIALS_EMISSIVE_STRENGTH] : []),
    ...(unlitHandling === 'external' ? [KHR_MATERIALS_UNLIT] : []),
    ...(sheenExternal ? [KHR_MATERIALS_SHEEN] : []),
    ...(anisotropyExternal ? [KHR_MATERIALS_ANISOTROPY] : []),
    ...(iridescenceExternal ? [KHR_MATERIALS_IRIDESCENCE] : []),
    ...(iorClearcoatHandling !== 'reject' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT] : []),
    ...(iorSpecularHandling !== 'reject' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR] : []),
    ...(iorSpecularClearcoatHandling === 'external' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT] : []),
    ...(transmissionHandling === 'external' ? [KHR_MATERIALS_TRANSMISSION, KHR_MATERIALS_VOLUME, KHR_MATERIALS_IOR] : []),
    ...(options.basisTextureHandling === 'external' ? ['KHR_texture_basisu'] : []),
  ]);
  if (enabledExternalExtensions.size > 0 && document.extensionsRequired !== undefined) {
    const required = array(document.extensionsRequired, 'extensionsRequired');
    const used = array(document.extensionsUsed, 'extensionsUsed');
    const seen = new Set<string>();
    for (let index = 0; index < required.length; index += 1) {
      const name = required[index];
      if (typeof name !== 'string' || name.length === 0 || seen.has(name)) {
        throw new GltfMaterialError('extensionsRequired entries must be unique non-empty strings');
      }
      seen.add(name);
      if (!used.includes(name)) {
        throw new GltfMaterialError(`extensionsRequired extension "${name}" must also be listed in extensionsUsed`);
      }
      if (!enabledExternalExtensions.has(name)) {
        throw new GltfMaterialError(`Unsupported required glTF extension "${name}"`);
      }
    }
  }
  if (layeredMaterialsHandling === 'external') validateGltfLayeredMaterialExtensions(document);
  if (anisotropyExternal) resolveGltfAnisotropyMaterialDescriptors(document, textureCount);
  if (iridescenceExternal) resolveGltfIridescenceMaterialDescriptors(document, textureCount);
  if (sheenExternal) {
    try {
      resolveGltfStaticSheenDescriptors(document, layeredMaterialsHandling);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(detail);
    }
  }
  const resolverView = (allowedNames: ReadonlySet<string>): GltfMaterialDocument & Record<string, unknown> => {
    const copy: Record<string, unknown> = { ...document };
    for (const key of ['extensionsUsed', 'extensionsRequired'] as const) {
      const value = document[key];
      if (Array.isArray(value)) {
        const filtered = value.filter((entry) => typeof entry === 'string' && allowedNames.has(entry));
        if (filtered.length > 0) copy[key] = filtered;
        else delete copy[key];
      }
    }
    if (Array.isArray(document.materials)) {
      copy.materials = document.materials.map((value) => {
        if (value === null || typeof value !== 'object' || Array.isArray(value)) return value;
        const material = value as Record<string, unknown>;
        if (material.extensions === null || typeof material.extensions !== 'object' || Array.isArray(material.extensions)) return value;
        const extensions = material.extensions as Record<string, unknown>;
        const filtered = Object.fromEntries(Object.entries(extensions).filter(([name]) => allowedNames.has(name)));
        const materialCopy: Record<string, unknown> = { ...material };
        if (Object.keys(filtered).length > 0) materialCopy.extensions = filtered;
        else delete materialCopy.extensions;
        return materialCopy;
      });
    }
    return copy as GltfMaterialDocument & Record<string, unknown>;
  };
  if (iorSpecularHandling === 'external') {
    try {
      resolveGltfIorSpecularMaterialDescriptors(resolverView(new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR])));
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(detail);
    }
  } else if (iorSpecularHandling === 'textured-external') {
    resolveGltfTexturedIorSpecularDescriptors(document, textureCount);
  }
  if (iorClearcoatHandling !== 'reject') {
    try {
      if (iorClearcoatHandling === 'textured-external') {
        resolveGltfTexturedIorClearcoatDescriptors(document);
      } else {
        const view = resolverView(new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]));
        resolveGltfIorMaterialDescriptors(view);
        resolveGltfClearcoatMaterialDescriptors(view);
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(detail);
    }
  }
  if (iorSpecularClearcoatHandling === 'external') {
    try {
      const combined = resolverView(new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT]));
      resolveTerraViewerIorSpecularClearcoatDescriptors(iorSpecularHandling === 'textured-external'
        ? projectGltfFactorOnlyTripleMaterials(combined) : combined);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(detail);
    }
  }
  if (emissiveStrengthHandling === 'external') {
    try {
      resolveGltfEmissiveStrengthDescriptors(resolverView(new Set([KHR_MATERIALS_EMISSIVE_STRENGTH])));
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(detail);
    }
  }
  let transmissionDescriptors: ReturnType<typeof resolveGltfTransmissionMaterialDescriptors> | undefined;
  if (transmissionHandling === 'external') {
    try {
      transmissionDescriptors = resolveGltfTransmissionMaterialDescriptors(document, { textureTransformHandling });
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new GltfMaterialError(detail);
    }
  }
  const textureDocument = transmissionHandling === 'external' || iorClearcoatHandling === 'textured-external' ||
    iorSpecularHandling === 'textured-external' || sheenRequired || anisotropyExternal || iridescenceExternal
    ? resolverView(new Set([KHR_TEXTURE_TRANSFORM])) : document;
  const sourceMaterials = document.materials === undefined ? [] : array(document.materials, 'materials');
  return {
    materials: sourceMaterials.map((material, index) =>
      materialDescriptor(material, index, textureDocument, textureCount, textureTransformHandling, textureCoordinateHandling === 'external', emissiveStrengthHandling, unlitHandling, iorClearcoatHandling, iorSpecularHandling, iorSpecularClearcoatHandling, sheenExternal, layeredMaterialsHandling, anisotropyExternal, iridescenceExternal, transmissionDescriptors?.[index])),
    defaultMaterial: defaultMaterial(),
  };
}
