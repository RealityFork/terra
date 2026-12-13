/**
 * CPU descriptor parsing and dielectric F0 conversion for KHR_materials_ior.
 *
 * This module computes only the scalar Fresnel reflectance at normal incidence.
 * It does not implement transmission, refraction, volume, specular extension
 * scaling, or viewer integration.
 *
 * Khronos source:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_ior
 */
export const KHR_MATERIALS_IOR = 'KHR_materials_ior' as const;

export interface GltfIorMaterialDescriptor {
  /** Source materials[] index, or null for the implicit glTF default material. */
  readonly sourceIndex: number | null;
  /** Effective glTF IOR. Omitted extension/property resolves to 1.5. */
  readonly ior: number;
  /** Float32 dielectric reflectance at normal incidence. */
  readonly dielectricF0: number;
  /** IOR=0 compatibility mode: Fresnel is 1 at every angle. */
  readonly specularGlossinessCompatibility: boolean;
}

export interface GltfIorMaterialDocument {
  materials?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfIorMaterialDescriptors {
  readonly materials: readonly GltfIorMaterialDescriptor[];
  readonly defaultMaterial: GltfIorMaterialDescriptor;
}

export class GltfIorMaterialError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfIorMaterialError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfIorMaterialError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) {
    throw new GltfIorMaterialError(label + ' must be an array');
  }
  return value;
}

function extensionNames(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  const entries = array(value, label);
  if (entries.length === 0) {
    throw new GltfIorMaterialError(label + ' must not be empty when present');
  }
  const names: string[] = [];
  const seen = new Set<string>();
  for (let index = 0; index < entries.length; index += 1) {
    const name = entries[index];
    if (typeof name !== 'string' || name.length === 0) {
      throw new GltfIorMaterialError(label + '[' + index + '] must be a non-empty string');
    }
    if (seen.has(name)) {
      throw new GltfIorMaterialError(label + ' entries must be unique');
    }
    seen.add(name);
    names.push(name);
  }
  return names;
}

/** Convert a valid glTF IOR to Float32 dielectric F0; IOR=0 maps to F0=1. */
export function gltfDielectricF0FromIor(iorValue: unknown): number {
  if (typeof iorValue !== 'number' || !Number.isFinite(iorValue) ||
      (iorValue !== 0 && iorValue < 1)) {
    throw new GltfIorMaterialError('ior must be finite and either exactly 0 or at least 1');
  }
  const ratio = (iorValue - 1) / (iorValue + 1);
  const f0 = Math.fround(ratio * ratio);
  if (!Number.isFinite(f0)) {
    throw new GltfIorMaterialError('dielectric F0 is not representable as finite Float32');
  }
  return f0;
}

function descriptor(value: unknown, sourceIndex: number): GltfIorMaterialDescriptor {
  const label = 'materials[' + sourceIndex + ']';
  const material = object(value, label);
  const extensions = material.extensions === undefined
    ? {}
    : object(material.extensions, label + '.extensions');

  if (Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_unlit') ||
      Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_pbrSpecularGlossiness')) {
    if (Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_IOR)) {
      throw new GltfIorMaterialError(
        label + ' combines KHR_materials_ior with an explicitly incompatible material extension',
      );
    }
  }

  const rawIorExtension = extensions[KHR_MATERIALS_IOR];
  let ior = 1.5;
  if (rawIorExtension !== undefined) {
    const iorExtension = object(rawIorExtension, label + '.extensions.' + KHR_MATERIALS_IOR);
    for (const name of Object.keys(iorExtension)) {
      if (name !== 'ior' && name !== 'extensions' && name !== 'extras') {
        throw new GltfIorMaterialError(
          label + '.' + KHR_MATERIALS_IOR + ' has unsupported property "' + name + '"',
        );
      }
    }
    if (iorExtension.extensions !== undefined) {
      const nested = object(iorExtension.extensions, label + '.' + KHR_MATERIALS_IOR + '.extensions');
      if (Object.keys(nested).length > 0) {
        throw new GltfIorMaterialError(
          label + '.' + KHR_MATERIALS_IOR + '.extensions are unsupported: ' + Object.keys(nested).join(', '),
        );
      }
    }
    const value = iorExtension.ior;
    if (value !== undefined) {
      if (typeof value !== 'number' || !Number.isFinite(value) || (value !== 0 && value < 1)) {
        throw new GltfIorMaterialError(
          label + '.' + KHR_MATERIALS_IOR + '.ior must be finite and either exactly 0 or at least 1',
        );
      }
      ior = value;
    }
  }

  return Object.freeze({
    sourceIndex,
    ior,
    dielectricF0: gltfDielectricF0FromIor(ior),
    specularGlossinessCompatibility: ior === 0,
  });
}

/**
 * Parse effective IOR values and validate extension declarations.
 * Compatible material extensions are left to their respective parsers.
 */
export function resolveGltfIorMaterialDescriptors(
  documentValue: GltfIorMaterialDocument,
): GltfIorMaterialDescriptors {
  const document = object(documentValue, 'glTF document');
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  const used = extensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = extensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfIorMaterialError(
        'extensionsRequired extension "' + name + '" must also be listed in extensionsUsed',
      );
    }
    if (name !== KHR_MATERIALS_IOR && name !== 'KHR_materials_clearcoat') {
      throw new GltfIorMaterialError('Unsupported required glTF extension "' + name + '"');
    }
  }

  const descriptors = materials.map((material, index) => descriptor(material, index));
  const usesIor = materials.some((materialValue) => {
    const material = object(materialValue, 'material');
    const extensions = material.extensions === undefined ? {} : object(material.extensions, 'material.extensions');
    return Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_IOR);
  });
  if (usesIor && !used.includes(KHR_MATERIALS_IOR)) {
    throw new GltfIorMaterialError('materials using KHR_materials_ior must declare it in extensionsUsed');
  }

  const defaultMaterial = Object.freeze({
    sourceIndex: null,
    ior: 1.5,
    dielectricF0: Math.fround(0.04),
    specularGlossinessCompatibility: false,
  } as const);
  return Object.freeze({
    materials: Object.freeze(descriptors),
    defaultMaterial,
  });
}

/** WGSL equivalent of gltfDielectricF0FromIor; no Fresnel angle or refraction is evaluated. */
export const TERRA_GLTF_IOR_WGSL = [
  'fn terraGltfDielectricF0FromIor(ior: f32) -> f32 {',
  '  let ratio = 1.0 - 2.0 / (ior + 1.0);',
  '  return ratio * ratio;',
  '}',
].join('\n');
