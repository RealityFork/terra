/**
 * Parse CPU-side descriptors for the KHR_materials_clearcoat material extension.
 *
 * This reads and validates extension factors and texture references only. It
 * does not resolve images, sample maps, implement clearcoat shading, or make a
 * claim that a renderer supports the extension.
 */
import { KHR_MATERIALS_IOR } from './gltf-ior-materials.ts';

export const KHR_MATERIALS_CLEARCOAT = 'KHR_materials_clearcoat' as const;

export interface GltfClearcoatTextureDescriptor {
  /** Index into textures[]. */
  readonly index: number;
  /** This parser currently supports only the base TEXCOORD_0 set. */
  readonly texCoord: 0;
  /** Clearcoat maps are linear data textures. */
  readonly colorSpace: 'linear';
}

export interface GltfClearcoatNormalTextureDescriptor extends GltfClearcoatTextureDescriptor {
  /** glTF normalTextureInfo scale; defaults to 1. */
  readonly scale: number;
}

export interface GltfClearcoatMaterialDescriptor {
  /** Index into materials[]. */
  readonly sourceIndex: number;
  /** Layer intensity; defaults to 0. */
  readonly clearcoatFactor: number;
  /** Layer roughness; defaults to 0. */
  readonly clearcoatRoughnessFactor: number;
  /** Sample the R channel; null means the extension omitted this texture. */
  readonly clearcoatTexture: GltfClearcoatTextureDescriptor | null;
  /** Sample the G channel; null means the extension omitted this texture. */
  readonly clearcoatRoughnessTexture: GltfClearcoatTextureDescriptor | null;
  readonly clearcoatNormalTexture: GltfClearcoatNormalTextureDescriptor | null;
}

export interface GltfClearcoatMaterialDocument {
  materials?: unknown;
  textures?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfClearcoatMaterialDescriptors {
  /** One descriptor per source materials[] entry in source order. */
  readonly materials: readonly GltfClearcoatMaterialDescriptor[];
  /** Defaults used for a primitive without a source clearcoat material. */
  readonly defaultMaterial: Omit<GltfClearcoatMaterialDescriptor, 'sourceIndex'> & { readonly sourceIndex: null };
}

export class GltfClearcoatMaterialError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfClearcoatMaterialError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfClearcoatMaterialError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) {
    throw new GltfClearcoatMaterialError(label + ' must be an array');
  }
  return value;
}

function extensionNames(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  const entries = array(value, label);
  if (entries.length === 0) {
    throw new GltfClearcoatMaterialError(label + ' must not be empty when present');
  }
  const names: string[] = [];
  const seen = new Set<string>();
  for (let index = 0; index < entries.length; index += 1) {
    const name = entries[index];
    if (typeof name !== 'string' || name.length === 0) {
      throw new GltfClearcoatMaterialError(label + '[' + index + '] must be a non-empty string');
    }
    if (seen.has(name)) {
      throw new GltfClearcoatMaterialError(label + ' entries must be unique');
    }
    seen.add(name);
    names.push(name);
  }
  return names;
}

function factor(value: unknown, label: string, fallback: number): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isFinite(resolved) || resolved < 0 || resolved > 1) {
    throw new GltfClearcoatMaterialError(label + ' must be a finite number in [0, 1]');
  }
  return resolved;
}

function rejectNonemptyExtensions(value: unknown, label: string): void {
  if (value === undefined) return;
  const extensions = object(value, label);
  const names = Object.keys(extensions);
  if (names.length > 0) {
    throw new GltfClearcoatMaterialError(label + ' are unsupported here: ' + names.join(', '));
  }
}

function textureInfo(
  value: unknown,
  label: string,
  textureCount: number,
): GltfClearcoatTextureDescriptor | null {
  if (value === undefined) return null;
  const info = object(value, label);
  rejectNonemptyExtensions(info.extensions, label + '.extensions');
  const index = info.index;
  if (typeof index !== 'number' || !Number.isSafeInteger(index) || index < 0 || index >= textureCount) {
    throw new GltfClearcoatMaterialError(
      label + '.index must reference an existing textures[] entry in [0, ' + textureCount + ')',
    );
  }
  const texCoord = info.texCoord === undefined ? 0 : info.texCoord;
  if (typeof texCoord !== 'number' || !Number.isSafeInteger(texCoord) || texCoord < 0) {
    throw new GltfClearcoatMaterialError(label + '.texCoord must be a non-negative safe integer');
  }
  if (texCoord !== 0) {
    throw new GltfClearcoatMaterialError(label + '.texCoord ' + texCoord + ' is unsupported; only TEXCOORD_0 is handled');
  }
  return { index, texCoord: 0, colorSpace: 'linear' };
}

function normalTextureInfo(
  value: unknown,
  label: string,
  textureCount: number,
): GltfClearcoatNormalTextureDescriptor | null {
  if (value === undefined) return null;
  const core = textureInfo(value, label, textureCount)!;
  const info = value as JsonObject;
  const scale = info.scale === undefined ? 1 : info.scale;
  if (typeof scale !== 'number' || !Number.isFinite(scale)) {
    throw new GltfClearcoatMaterialError(label + '.scale must be finite');
  }
  return { ...core, scale };
}

function clearcoatDescriptor(
  value: unknown,
  sourceIndex: number,
  textureCount: number,
): GltfClearcoatMaterialDescriptor {
  const label = 'materials[' + sourceIndex + ']';
  const material = object(value, label);
  const extensions = material.extensions === undefined ? {} : object(material.extensions, label + '.extensions');
  if (Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_unlit') ||
      Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_pbrSpecularGlossiness')) {
    throw new GltfClearcoatMaterialError(
      label + ' combines KHR_materials_clearcoat with an extension that forbids clearcoat',
    );
  }
  const clearcoatValue = extensions[KHR_MATERIALS_CLEARCOAT];
  for (const name of Object.keys(extensions)) {
    if (name !== KHR_MATERIALS_CLEARCOAT && name !== KHR_MATERIALS_IOR) {
      throw new GltfClearcoatMaterialError(label + '.extensions contains unsupported material extension "' + name + '"');
    }
  }

  const clearcoat = clearcoatValue === undefined
    ? {}
    : object(clearcoatValue, label + '.extensions.' + KHR_MATERIALS_CLEARCOAT);
  const allowed = new Set([
    'clearcoatFactor',
    'clearcoatTexture',
    'clearcoatRoughnessFactor',
    'clearcoatRoughnessTexture',
    'clearcoatNormalTexture',
    'extensions',
    'extras',
  ]);
  for (const name of Object.keys(clearcoat)) {
    if (!allowed.has(name)) {
      throw new GltfClearcoatMaterialError(label + '.' + KHR_MATERIALS_CLEARCOAT + ' has unsupported property "' + name + '"');
    }
  }
  rejectNonemptyExtensions(clearcoat.extensions, label + '.' + KHR_MATERIALS_CLEARCOAT + '.extensions');

  const extensionLabel = label + '.extensions.' + KHR_MATERIALS_CLEARCOAT;
  return {
    sourceIndex,
    clearcoatFactor: factor(clearcoat.clearcoatFactor, extensionLabel + '.clearcoatFactor', 0),
    clearcoatRoughnessFactor: factor(
      clearcoat.clearcoatRoughnessFactor,
      extensionLabel + '.clearcoatRoughnessFactor',
      0,
    ),
    clearcoatTexture: textureInfo(clearcoat.clearcoatTexture, extensionLabel + '.clearcoatTexture', textureCount),
    clearcoatRoughnessTexture: textureInfo(
      clearcoat.clearcoatRoughnessTexture,
      extensionLabel + '.clearcoatRoughnessTexture',
      textureCount,
    ),
    clearcoatNormalTexture: normalTextureInfo(
      clearcoat.clearcoatNormalTexture,
      extensionLabel + '.clearcoatNormalTexture',
      textureCount,
    ),
  };
}

/** Parse every material's KHR_materials_clearcoat descriptor in source order. */
export function resolveGltfClearcoatMaterialDescriptors(
  documentValue: GltfClearcoatMaterialDocument,
): GltfClearcoatMaterialDescriptors {
  const document = object(documentValue, 'glTF document');
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  const textures = document.textures === undefined ? [] : array(document.textures, 'textures');
  const used = extensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = extensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfClearcoatMaterialError('extensionsRequired extension "' + name + '" must also be listed in extensionsUsed');
    }
    if (name !== KHR_MATERIALS_CLEARCOAT && name !== KHR_MATERIALS_IOR) {
      throw new GltfClearcoatMaterialError('Unsupported required glTF extension "' + name + '"');
    }
  }
  const descriptors = materials.map((material, index) =>
    clearcoatDescriptor(material, index, textures.length));
  const hasClearcoat = descriptors.some((descriptor, index) => {
    const source = object(materials[index], 'materials[' + index + ']');
    const extensions = source.extensions === undefined ? {} : object(source.extensions, 'materials[' + index + '].extensions');
    return Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_CLEARCOAT);
  });
  if (hasClearcoat && !used.includes(KHR_MATERIALS_CLEARCOAT)) {
    throw new GltfClearcoatMaterialError('materials using KHR_materials_clearcoat must declare it in extensionsUsed');
  }

  return {
    materials: descriptors,
    defaultMaterial: {
      sourceIndex: null,
      clearcoatFactor: 0,
      clearcoatRoughnessFactor: 0,
      clearcoatTexture: null,
      clearcoatRoughnessTexture: null,
      clearcoatNormalTexture: null,
    },
  };
}
