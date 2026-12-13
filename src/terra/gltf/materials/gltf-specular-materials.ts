/**
 * Factor-only parser for KHR_materials_specular.
 *
 * Khronos defines specularFactor as a [0,1] dielectric reflection weight and
 * specularColorFactor as a non-negative linear RGB multiplier for dielectric F0.
 * Texture sampling and combinations with other material extensions are outside
 * this standalone subset and fail closed.
 *
 * Primary source:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_specular
 */
export const KHR_MATERIALS_SPECULAR = 'KHR_materials_specular' as const;

export interface GltfSpecularMaterialDocument {
  materials?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfSpecularMaterialDescriptor {
  readonly sourceIndex: number;
  readonly specularFactor: number;
  /** Linear, non-negative RGB. Khronos allows components above 1. */
  readonly specularColorFactor: readonly [number, number, number];
}

export interface GltfSpecularMaterialDescriptors {
  readonly materials: readonly GltfSpecularMaterialDescriptor[];
  readonly defaultMaterial: Omit<GltfSpecularMaterialDescriptor, 'sourceIndex'> & { readonly sourceIndex: null };
}

export class GltfSpecularMaterialError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSpecularMaterialError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfSpecularMaterialError(label + ' must be an object');
  }
  return value as JsonObject;
}

function stringList(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new GltfSpecularMaterialError(label + ' must be an array');
  const seen = new Set<string>();
  const result: string[] = [];
  for (let i = 0; i < value.length; i += 1) {
    const entry = value[i];
    if (typeof entry !== 'string' || entry.length === 0) {
      throw new GltfSpecularMaterialError(label + '[' + i + '] must be a non-empty string');
    }
    if (seen.has(entry)) throw new GltfSpecularMaterialError(label + ' entries must be unique');
    seen.add(entry);
    result.push(entry);
  }
  return result;
}

function float32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
    throw new GltfSpecularMaterialError(label + ' must be finite and representable as Float32');
  }
  return Math.fround(value);
}

function descriptor(value: unknown, sourceIndex: number): GltfSpecularMaterialDescriptor {
  const material = object(value, 'materials[' + sourceIndex + ']');
  if (material.extensions === undefined) {
    return Object.freeze({ sourceIndex, specularFactor: 1, specularColorFactor: [1, 1, 1] as const });
  }
  const extensions = object(material.extensions, 'materials[' + sourceIndex + '].extensions');
  if (!Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_SPECULAR)) {
    return Object.freeze({ sourceIndex, specularFactor: 1, specularColorFactor: [1, 1, 1] as const });
  }

  const label = 'materials[' + sourceIndex + '].extensions.' + KHR_MATERIALS_SPECULAR;
  const extension = object(extensions[KHR_MATERIALS_SPECULAR], label);
  const extensionNames = Object.keys(extensions);
  const other = extensionNames.filter((name) => name !== KHR_MATERIALS_SPECULAR);
  if (other.length > 0) {
    throw new GltfSpecularMaterialError(label + ' cannot be combined in this factor-only subset with: ' + other.join(', '));
  }

  for (const name of Object.keys(extension)) {
    if (!['specularFactor', 'specularColorFactor', 'specularTexture', 'specularColorTexture', 'extensions', 'extras'].includes(name)) {
      throw new GltfSpecularMaterialError(label + ' has unsupported property "' + name + '"');
    }
  }
  if (extension.extensions !== undefined && Object.keys(object(extension.extensions, label + '.extensions')).length > 0) {
    throw new GltfSpecularMaterialError(label + '.extensions are unsupported');
  }
  if (extension.specularTexture !== undefined || extension.specularColorTexture !== undefined) {
    throw new GltfSpecularMaterialError(label + ' textures are unsupported by the factor-only path');
  }

  const rawSpecularFactor = extension.specularFactor === undefined ? 1 : extension.specularFactor;
  if (typeof rawSpecularFactor !== 'number' || !Number.isFinite(rawSpecularFactor) || rawSpecularFactor < 0 || rawSpecularFactor > 1) {
    throw new GltfSpecularMaterialError(label + '.specularFactor must be in [0, 1]');
  }
  const specularFactor = Math.fround(rawSpecularFactor);
  if (!Number.isFinite(specularFactor)) throw new GltfSpecularMaterialError(label + '.specularFactor must be Float32-representable');
  const rawColor = extension.specularColorFactor === undefined ? [1, 1, 1] : extension.specularColorFactor;
  if (!Array.isArray(rawColor) || rawColor.length !== 3) {
    throw new GltfSpecularMaterialError(label + '.specularColorFactor must contain exactly three channels');
  }
  const color = rawColor.map((channel, index) => {
    if (typeof channel !== 'number' || channel < 0) {
      throw new GltfSpecularMaterialError(label + '.specularColorFactor channels must be non-negative');
    }
    return float32(channel, label + '.specularColorFactor[' + index + ']');
  }) as [number, number, number];

  if (material.alphaMode !== undefined && material.alphaMode !== 'OPAQUE') {
    throw new GltfSpecularMaterialError(label + ' factor-only path supports OPAQUE materials only');
  }
  if (material.doubleSided === true) {
    throw new GltfSpecularMaterialError(label + ' factor-only path does not support double-sided materials');
  }

  // This implementation is factor-only: it cannot silently ignore the base
  // metallic-roughness material's texture channels either.
  const pbr = material.pbrMetallicRoughness === undefined
    ? {}
    : object(material.pbrMetallicRoughness, 'materials[' + sourceIndex + '].pbrMetallicRoughness');
  const textured = pbr.baseColorTexture !== undefined || pbr.metallicRoughnessTexture !== undefined ||
    material.normalTexture !== undefined || material.occlusionTexture !== undefined || material.emissiveTexture !== undefined;
  if (textured) {
    throw new GltfSpecularMaterialError(label + ' factor-only path does not support core material textures');
  }

  return Object.freeze({ sourceIndex, specularFactor, specularColorFactor: Object.freeze(color) });
}

/** Parse factor-only specular descriptors and enforce extension declarations. */
export function resolveGltfSpecularMaterialDescriptors(
  documentValue: GltfSpecularMaterialDocument,
): GltfSpecularMaterialDescriptors {
  const document = object(documentValue, 'glTF document');
  const used = stringList(document.extensionsUsed, 'extensionsUsed');
  const required = stringList(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfSpecularMaterialError('extensionsRequired extension "' + name + '" must also be listed in extensionsUsed');
    }
    if (name !== KHR_MATERIALS_SPECULAR) {
      throw new GltfSpecularMaterialError('unsupported required glTF extension "' + name + '"');
    }
  }

  const rawMaterials = document.materials === undefined ? [] : document.materials;
  if (!Array.isArray(rawMaterials)) throw new GltfSpecularMaterialError('materials must be an array');
  const materials = rawMaterials.map((material, index) => descriptor(material, index));
  const usesSpecular = rawMaterials.some((materialValue) => {
    const material = object(materialValue, 'material');
    if (material.extensions === undefined) return false;
    const extensions = object(material.extensions, 'material.extensions');
    return Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_SPECULAR);
  });
  if (usesSpecular && !used.includes(KHR_MATERIALS_SPECULAR)) {
    throw new GltfSpecularMaterialError('materials using KHR_materials_specular must declare it in extensionsUsed');
  }

  return Object.freeze({
    materials: Object.freeze(materials),
    defaultMaterial: Object.freeze({
      sourceIndex: null,
      specularFactor: 1,
      specularColorFactor: [1, 1, 1] as const,
    }),
  });
}
