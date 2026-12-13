/**
 * CPU-side descriptor parsing for glTF KHR_materials_sheen.
 *
 * This validates material factors, extension declarations and texture indices.
 * It does not decode images, sample textures, implement renderer bindings, or
 * claim viewer support. Fields/channels follow the Khronos extension:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_sheen
 */
export const KHR_MATERIALS_SHEEN = 'KHR_materials_sheen' as const;

export interface GltfSheenTextureDescriptor {
  readonly index: number;
  /** This subset can bind only the base TEXCOORD_0 set. */
  readonly texCoord: 0;
  /** Color is sRGB encoded; roughness is linear alpha data. */
  readonly colorSpace: 'srgb' | 'linear';
}

export interface GltfSheenMaterialDescriptor {
  readonly sourceIndex: number;
  /** Linear RGB factor, default [0, 0, 0]. */
  readonly sheenColorFactor: readonly [number, number, number];
  /** Default 0. */
  readonly sheenRoughnessFactor: number;
  /** RGB sRGB texture, decoded to linear before multiplication. */
  readonly sheenColorTexture: GltfSheenTextureDescriptor | null;
  /** Alpha channel texture; no color transfer function is applied. */
  readonly sheenRoughnessTexture: GltfSheenTextureDescriptor | null;
}

export interface GltfSheenMaterialDocument {
  materials?: unknown;
  textures?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfSheenMaterialDescriptors {
  readonly materials: readonly GltfSheenMaterialDescriptor[];
  readonly defaultMaterial: Omit<GltfSheenMaterialDescriptor, 'sourceIndex'> & { readonly sourceIndex: null };
}

export class GltfSheenMaterialError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSheenMaterialError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfSheenMaterialError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfSheenMaterialError(label + ' must be an array');
  return value;
}

function names(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  const items = array(value, label);
  if (items.length === 0) throw new GltfSheenMaterialError(label + ' must not be empty when present');
  const seen = new Set<string>();
  const result: string[] = [];
  for (let i = 0; i < items.length; i += 1) {
    const name = items[i];
    if (typeof name !== 'string' || name.length === 0) {
      throw new GltfSheenMaterialError(label + '[' + i + '] must be a non-empty string');
    }
    if (seen.has(name)) throw new GltfSheenMaterialError(label + ' entries must be unique');
    seen.add(name);
    result.push(name);
  }
  return result;
}

function factor(value: unknown, label: string, fallback: number): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isFinite(result) || result < 0 || result > 1) {
    throw new GltfSheenMaterialError(label + ' must be finite and in [0, 1]');
  }
  return result;
}

function colorFactor(value: unknown, label: string): readonly [number, number, number] {
  const raw = value === undefined ? [0, 0, 0] : value;
  if (!Array.isArray(raw) || raw.length !== 3) {
    throw new GltfSheenMaterialError(label + ' must be an RGB array');
  }
  const result = raw.map((component, index) => {
    if (typeof component !== 'number' || !Number.isFinite(component) || component < 0 || component > 1) {
      throw new GltfSheenMaterialError(label + '[' + index + '] must be finite and in [0, 1]');
    }
    return component;
  });
  return Object.freeze([result[0]!, result[1]!, result[2]!] as const);
}

function rejectNonemptyExtensions(value: unknown, label: string): void {
  if (value === undefined) return;
  const ext = object(value, label);
  const keys = Object.keys(ext);
  if (keys.length > 0) throw new GltfSheenMaterialError(label + ' are unsupported here: ' + keys.join(', '));
}

function textureInfo(
  value: unknown,
  label: string,
  textureCount: number,
  colorSpace: 'srgb' | 'linear',
): GltfSheenTextureDescriptor | null {
  if (value === undefined) return null;
  const info = object(value, label);
  rejectNonemptyExtensions(info.extensions, label + '.extensions');
  const index = info.index;
  if (typeof index !== 'number' || !Number.isSafeInteger(index) || index < 0 || index >= textureCount) {
    throw new GltfSheenMaterialError(label + '.index must reference an existing textures[] entry in [0, ' + textureCount + ')');
  }
  const texCoord = info.texCoord === undefined ? 0 : info.texCoord;
  if (typeof texCoord !== 'number' || !Number.isSafeInteger(texCoord) || texCoord < 0) {
    throw new GltfSheenMaterialError(label + '.texCoord must be a non-negative safe integer');
  }
  if (texCoord !== 0) {
    throw new GltfSheenMaterialError(label + '.texCoord ' + texCoord + ' is unsupported; only TEXCOORD_0 is handled');
  }
  return Object.freeze({ index, texCoord: 0, colorSpace });
}

function materialDescriptor(value: unknown, sourceIndex: number, textureCount: number): GltfSheenMaterialDescriptor {
  const label = 'materials[' + sourceIndex + ']';
  const material = object(value, label);
  const extensions = material.extensions === undefined ? {} : object(material.extensions, label + '.extensions');
  if (Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_unlit') ||
      Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_pbrSpecularGlossiness')) {
    throw new GltfSheenMaterialError(label + ' combines KHR_materials_sheen with incompatible material extension');
  }
  for (const name of Object.keys(extensions)) {
    // Clearcoat is explicitly compatible: it is layered above sheen.
    if (name !== KHR_MATERIALS_SHEEN && name !== 'KHR_materials_clearcoat') {
      throw new GltfSheenMaterialError(label + '.extensions contains unsupported material extension "' + name + '"');
    }
  }
  const raw = extensions[KHR_MATERIALS_SHEEN];
  const sheen = raw === undefined ? {} : object(raw, label + '.extensions.' + KHR_MATERIALS_SHEEN);
  const allowed = new Set([
    'sheenColorFactor', 'sheenColorTexture', 'sheenRoughnessFactor',
    'sheenRoughnessTexture', 'extensions', 'extras',
  ]);
  for (const name of Object.keys(sheen)) {
    if (!allowed.has(name)) {
      throw new GltfSheenMaterialError(label + '.' + KHR_MATERIALS_SHEEN + ' has unsupported property "' + name + '"');
    }
  }
  rejectNonemptyExtensions(sheen.extensions, label + '.' + KHR_MATERIALS_SHEEN + '.extensions');

  const extLabel = label + '.extensions.' + KHR_MATERIALS_SHEEN;
  return Object.freeze({
    sourceIndex,
    sheenColorFactor: colorFactor(sheen.sheenColorFactor, extLabel + '.sheenColorFactor'),
    sheenRoughnessFactor: factor(sheen.sheenRoughnessFactor, extLabel + '.sheenRoughnessFactor', 0),
    sheenColorTexture: textureInfo(sheen.sheenColorTexture, extLabel + '.sheenColorTexture', textureCount, 'srgb'),
    sheenRoughnessTexture: textureInfo(sheen.sheenRoughnessTexture, extLabel + '.sheenRoughnessTexture', textureCount, 'linear'),
  });
}

/** Parse all sheen descriptors in source order and validate extension declarations. */
export function resolveGltfSheenMaterialDescriptors(
  documentValue: GltfSheenMaterialDocument,
): GltfSheenMaterialDescriptors {
  const document = object(documentValue, 'glTF document');
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  const textures = document.textures === undefined ? [] : array(document.textures, 'textures');
  const used = names(document.extensionsUsed, 'extensionsUsed');
  const required = names(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfSheenMaterialError('extensionsRequired extension "' + name + '" must also be listed in extensionsUsed');
    }
    if (name !== KHR_MATERIALS_SHEEN) {
      throw new GltfSheenMaterialError('Unsupported required glTF extension "' + name + '"');
    }
  }
  const descriptors = materials.map((material, index) => materialDescriptor(material, index, textures.length));
  const hasSheen = materials.some((materialValue) => {
    const material = object(materialValue, 'material');
    const ext = material.extensions === undefined ? {} : object(material.extensions, 'material.extensions');
    return Object.prototype.hasOwnProperty.call(ext, KHR_MATERIALS_SHEEN);
  });
  if (hasSheen && !used.includes(KHR_MATERIALS_SHEEN)) {
    throw new GltfSheenMaterialError('materials using KHR_materials_sheen must declare it in extensionsUsed');
  }
  const defaultMaterial = Object.freeze({
    sourceIndex: null,
    sheenColorFactor: Object.freeze([0, 0, 0] as const),
    sheenRoughnessFactor: 0,
    sheenColorTexture: null,
    sheenRoughnessTexture: null,
  });
  return Object.freeze({ materials: Object.freeze(descriptors), defaultMaterial });
}
