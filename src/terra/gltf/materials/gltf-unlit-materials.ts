/**
 * CPU-side KHR_materials_unlit material descriptors.
 *
 * This module parses only unlit material factors, base-color texture references,
 * alpha coverage and double-sided state. It does not load images or select a
 * renderer pipeline. Unsupported material/texture extensions fail closed.
 * Semantics follow the Khronos KHR_materials_unlit extension and glTF 2.0 core:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_unlit
 * https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
 */
import { normalizeGltfMaterialParameters, type GltfAlphaMode } from '../../materials/pbr.ts';

export const KHR_MATERIALS_UNLIT = 'KHR_materials_unlit' as const;

export interface GltfUnlitTextureDescriptor {
  readonly index: number;
  readonly texCoord: 0;
  /** baseColorTexture RGB must be sampled through an sRGB view; alpha is linear. */
  readonly colorSpace: 'srgb';
}

export interface GltfUnlitMaterialDescriptor {
  readonly sourceIndex: number;
  readonly name?: string;
  readonly baseColorFactor: readonly [number, number, number, number];
  readonly baseColorTexture: GltfUnlitTextureDescriptor | null;
  readonly alphaMode: GltfAlphaMode;
  readonly alphaCutoff: number;
  /** Renderer pipeline should disable back-face culling when true. */
  readonly doubleSided: boolean;
}

export interface GltfUnlitMaterialDocument {
  materials?: unknown;
  textures?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfUnlitMaterialDescriptors {
  /** Index-preserving mapping: null means the source material is not unlit. */
  readonly materials: readonly (GltfUnlitMaterialDescriptor | null)[];
}

export class GltfUnlitMaterialError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfUnlitMaterialError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfUnlitMaterialError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfUnlitMaterialError(label + ' must be an array');
  return value;
}

function extensionNames(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  const entries = array(value, label);
  const seen = new Set<string>();
  const result: string[] = [];
  for (let i = 0; i < entries.length; i += 1) {
    const name = entries[i];
    if (typeof name !== 'string' || name.length === 0) {
      throw new GltfUnlitMaterialError(label + '[' + i + '] must be a non-empty string');
    }
    if (seen.has(name)) throw new GltfUnlitMaterialError(label + ' entries must be unique');
    seen.add(name);
    result.push(name);
  }
  return result;
}

function rejectNonemptyExtensions(value: unknown, label: string): void {
  if (value === undefined) return;
  const extensions = object(value, label);
  const names = Object.keys(extensions);
  if (names.length > 0) {
    throw new GltfUnlitMaterialError(label + ' are unsupported: ' + names.join(', '));
  }
}

function baseColorTexture(
  value: unknown,
  textureCount: number,
  label: string,
): GltfUnlitTextureDescriptor | null {
  if (value === undefined) return null;
  const texture = object(value, label);
  rejectNonemptyExtensions(texture.extensions, label + '.extensions');
  const index = texture.index;
  if (typeof index !== 'number' || !Number.isSafeInteger(index) || index < 0 || index >= textureCount) {
    throw new GltfUnlitMaterialError(label + '.index must reference an existing textures[] entry');
  }
  const texCoord = texture.texCoord === undefined ? 0 : texture.texCoord;
  if (typeof texCoord !== 'number' || !Number.isSafeInteger(texCoord) || texCoord < 0) {
    throw new GltfUnlitMaterialError(label + '.texCoord must be a non-negative safe integer');
  }
  if (texCoord !== 0) {
    throw new GltfUnlitMaterialError(label + '.texCoord ' + texCoord + ' is unsupported; only TEXCOORD_0 is handled');
  }
  return Object.freeze({ index, texCoord: 0, colorSpace: 'srgb' });
}

function unlitMaterial(
  value: unknown,
  sourceIndex: number,
  textureCount: number,
): GltfUnlitMaterialDescriptor | null {
  const label = 'materials[' + sourceIndex + ']';
  const material = object(value, label);
  const extensions = material.extensions === undefined ? {} : object(material.extensions, label + '.extensions');
  if (!Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_UNLIT)) return null;

  for (const name of Object.keys(extensions)) {
    if (name !== KHR_MATERIALS_UNLIT) {
      throw new GltfUnlitMaterialError(
        label + ' combines KHR_materials_unlit with unsupported or incompatible material extension "' + name + '"',
      );
    }
  }

  const unlit = object(extensions[KHR_MATERIALS_UNLIT], label + '.extensions.' + KHR_MATERIALS_UNLIT);
  // The ratified extension defines no properties. Be strict here rather than
  // silently accepting future/foreign parameters with unknown rendering effect.
  for (const name of Object.keys(unlit)) {
    if (name !== 'extras' && name !== 'extensions') {
      throw new GltfUnlitMaterialError(
        label + '.extensions.' + KHR_MATERIALS_UNLIT + ' has unsupported property "' + name + '"',
      );
    }
  }
  rejectNonemptyExtensions(unlit.extensions, label + '.extensions.' + KHR_MATERIALS_UNLIT + '.extensions');
  if (material.name !== undefined && typeof material.name !== 'string') {
    throw new GltfUnlitMaterialError(label + '.name must be a string');
  }

  let core;
  try {
    core = normalizeGltfMaterialParameters(material);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new GltfUnlitMaterialError(label + ' has invalid core material parameters: ' + detail);
  }
  const pbr = material.pbrMetallicRoughness === undefined
    ? {}
    : object(material.pbrMetallicRoughness, label + '.pbrMetallicRoughness');

  const baseColorFactor = Object.freeze([
    core.pbrMetallicRoughness.baseColorFactor[0],
    core.pbrMetallicRoughness.baseColorFactor[1],
    core.pbrMetallicRoughness.baseColorFactor[2],
    core.pbrMetallicRoughness.baseColorFactor[3],
  ] as const);

  return Object.freeze({
    sourceIndex,
    ...(material.name === undefined ? {} : { name: material.name }),
    baseColorFactor,
    baseColorTexture: baseColorTexture(
      pbr.baseColorTexture,
      textureCount,
      label + '.pbrMetallicRoughness.baseColorTexture',
    ),
    alphaMode: core.alphaMode,
    alphaCutoff: core.alphaCutoff,
    doubleSided: core.doubleSided,
  });
}

/**
 * Parse all unlit materials from a glTF JSON document. The returned array
 * preserves source material indices; null entries are ordinary non-unlit
 * materials and must continue through the caller's regular material path.
 */
export function resolveGltfUnlitMaterialDescriptors(
  documentValue: GltfUnlitMaterialDocument,
): GltfUnlitMaterialDescriptors {
  const document = object(documentValue, 'glTF document');
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  const textures = document.textures === undefined ? [] : array(document.textures, 'textures');
  const used = extensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = extensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfUnlitMaterialError('extensionsRequired extension "' + name + '" must also be listed in extensionsUsed');
    }
    if (name !== KHR_MATERIALS_UNLIT) {
      throw new GltfUnlitMaterialError('Unsupported required glTF extension "' + name + '"');
    }
  }

  const descriptors = materials.map((material, index) => unlitMaterial(material, index, textures.length));
  const hasUnlit = descriptors.some((descriptor) => descriptor !== null);
  if (hasUnlit && !used.includes(KHR_MATERIALS_UNLIT)) {
    throw new GltfUnlitMaterialError('materials using KHR_materials_unlit must declare it in extensionsUsed');
  }
  return Object.freeze({ materials: Object.freeze(descriptors) });
}
