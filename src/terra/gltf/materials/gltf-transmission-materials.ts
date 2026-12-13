import type { GltfTextureInfoDescriptor } from './gltf-materials.ts';
import { KHR_MATERIALS_IOR, resolveGltfIorMaterialDescriptors, type GltfIorMaterialDescriptor } from './gltf-ior-materials.ts';
import { KHR_TEXTURE_TRANSFORM, resolveGltfTextureTransform } from './gltf-texture-transform.ts';

export const KHR_MATERIALS_TRANSMISSION = 'KHR_materials_transmission' as const;
export const KHR_MATERIALS_VOLUME = 'KHR_materials_volume' as const;

export interface GltfTransmissionMaterialDocument {
  materials?: unknown;
  textures?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfTransmissionMaterialDescriptor {
  readonly sourceIndex: number;
  readonly transmissionFactor: number;
  /** Linear red channel, or null for an implicit value of one. */
  readonly transmissionTexture: GltfTextureInfoDescriptor | null;
  readonly thicknessFactor: number;
  /** Linear green channel, or null for an implicit value of one. */
  readonly thicknessTexture: GltfTextureInfoDescriptor | null;
  /** World-space distance. Infinity means the medium does not absorb light. */
  readonly attenuationDistance: number;
  readonly attenuationColor: readonly [number, number, number];
  readonly ior: GltfIorMaterialDescriptor;
}

export class GltfTransmissionMaterialError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfTransmissionMaterialError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfTransmissionMaterialError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new GltfTransmissionMaterialError(label + ' must be an array');
  return value;
}

function extensionNames(value: unknown, label: string): string[] {
  const entries = array(value, label);
  if (value !== undefined && (entries.length === 0 || new Set(entries).size !== entries.length ||
      entries.some((entry) => typeof entry !== 'string' || entry.length === 0))) {
    throw new GltfTransmissionMaterialError(label + ' must contain unique non-empty strings');
  }
  return entries as string[];
}

function extension(value: unknown, label: string, fields: readonly string[]): JsonObject {
  const payload = object(value, label);
  const unexpected = Object.keys(payload).find((name) => name !== 'extras' && name !== 'extensions' && !fields.includes(name));
  if (unexpected !== undefined) {
    throw new GltfTransmissionMaterialError(label + ' has unsupported property "' + unexpected + '"');
  }
  if (payload.extensions !== undefined && Object.keys(object(payload.extensions, label + '.extensions')).length > 0) {
    throw new GltfTransmissionMaterialError(label + '.extensions is unsupported');
  }
  return payload;
}

function numberInRange(value: unknown, label: string, maximum = Infinity): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > maximum) {
    throw new GltfTransmissionMaterialError(label + ' must be a finite number in the allowed range');
  }
  return value;
}

function texture(
  value: unknown,
  label: string,
  document: GltfTransmissionMaterialDocument,
  textureCount: number,
  allowTransforms: boolean,
): GltfTextureInfoDescriptor | null {
  if (value === undefined) return null;
  const info = object(value, label);
  const index = info.index;
  if (typeof index !== 'number' || !Number.isSafeInteger(index) || index < 0 || index >= textureCount) {
    throw new GltfTransmissionMaterialError(label + '.index must reference an existing textures[] entry');
  }
  if (!allowTransforms && info.extensions !== undefined && Object.keys(object(info.extensions, label + '.extensions')).length > 0) {
    throw new GltfTransmissionMaterialError(label + '.extensions requires external texture transform handling');
  }
  try {
    const requiresTransform = Array.isArray(document.extensionsRequired) && document.extensionsRequired.includes(KHR_TEXTURE_TRANSFORM);
    const transform = resolveGltfTextureTransform({
      textures: document.textures,
      extensionsUsed: document.extensionsUsed,
      extensionsRequired: requiresTransform ? [KHR_TEXTURE_TRANSFORM] : undefined,
    }, info);
    return Object.freeze({
      index,
      texCoord: transform.texCoord,
      colorSpace: 'linear' as const,
      ...(transform.transformed ? { textureTransform: transform } : {}),
    });
  } catch (error) {
    throw new GltfTransmissionMaterialError(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
}

/** Each authored transmissive material has a descriptor. Other materials occupy a null row. */
export function resolveGltfTransmissionMaterialDescriptors(
  documentValue: GltfTransmissionMaterialDocument,
  options: { readonly textureTransformHandling?: 'reject' | 'external' } = {},
): readonly (GltfTransmissionMaterialDescriptor | null)[] {
  const document = object(documentValue, 'glTF document');
  const materials = array(document.materials, 'materials');
  const textureCount = array(document.textures, 'textures').length;
  const used = extensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = extensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfTransmissionMaterialError('extensionsRequired extension "' + name + '" must also be listed in extensionsUsed');
    }
  }
  return Object.freeze(materials.map((value, sourceIndex) => {
    const label = 'materials[' + sourceIndex + '].extensions';
    const material = object(value, 'materials[' + sourceIndex + ']');
    const extensions = material.extensions === undefined ? {} : object(material.extensions, label);
    const hasTransmission = Object.hasOwn(extensions, KHR_MATERIALS_TRANSMISSION);
    const hasVolume = Object.hasOwn(extensions, KHR_MATERIALS_VOLUME);
    if (!hasTransmission && !hasVolume) return null;
    if (!hasTransmission) {
      throw new GltfTransmissionMaterialError(label + '.' + KHR_MATERIALS_VOLUME + ' requires ' + KHR_MATERIALS_TRANSMISSION + ' on the same material');
    }
    if (Object.hasOwn(extensions, 'KHR_materials_unlit') || Object.hasOwn(extensions, 'KHR_materials_pbrSpecularGlossiness')) {
      throw new GltfTransmissionMaterialError(label + ' combines transmission with an incompatible unlit or specular-glossiness extension');
    }
    for (const name of [KHR_MATERIALS_TRANSMISSION, KHR_MATERIALS_VOLUME, KHR_MATERIALS_IOR]) {
      if (Object.hasOwn(extensions, name) && !used.includes(name)) {
        throw new GltfTransmissionMaterialError(label + '.' + name + ' must be listed in extensionsUsed');
      }
    }

    const transmissionLabel = label + '.' + KHR_MATERIALS_TRANSMISSION;
    const volumeLabel = label + '.' + KHR_MATERIALS_VOLUME;
    const transmission = extension(extensions[KHR_MATERIALS_TRANSMISSION], transmissionLabel, ['transmissionFactor', 'transmissionTexture']);
    const volume = hasVolume
      ? extension(extensions[KHR_MATERIALS_VOLUME], volumeLabel, ['thicknessFactor', 'thicknessTexture', 'attenuationDistance', 'attenuationColor'])
      : {};
    const attenuationDistance = volume.attenuationDistance === undefined ? Infinity
      : numberInRange(volume.attenuationDistance, volumeLabel + '.attenuationDistance');
    if (attenuationDistance <= 0) {
      throw new GltfTransmissionMaterialError(volumeLabel + '.attenuationDistance must be positive');
    }
    const rawColor = volume.attenuationColor === undefined ? [1, 1, 1] : array(volume.attenuationColor, volumeLabel + '.attenuationColor');
    if (rawColor.length !== 3) {
      throw new GltfTransmissionMaterialError(volumeLabel + '.attenuationColor must contain three components');
    }
    const attenuationColor = Object.freeze(rawColor.map((channel, index) => numberInRange(channel, volumeLabel + '.attenuationColor[' + index + ']', 1))) as readonly [number, number, number];
    const iorSource = Object.hasOwn(extensions, KHR_MATERIALS_IOR)
      ? { extensions: { [KHR_MATERIALS_IOR]: extensions[KHR_MATERIALS_IOR] } }
      : {};
    const ior = resolveGltfIorMaterialDescriptors({ materials: [iorSource], extensionsUsed: [KHR_MATERIALS_IOR] }).materials[0]!;
    const allowTransforms = options.textureTransformHandling === 'external';
    return Object.freeze({
      sourceIndex,
      transmissionFactor: numberInRange(transmission.transmissionFactor === undefined ? 0 : transmission.transmissionFactor, transmissionLabel + '.transmissionFactor', 1),
      transmissionTexture: texture(transmission.transmissionTexture, transmissionLabel + '.transmissionTexture', document, textureCount, allowTransforms),
      thicknessFactor: numberInRange(volume.thicknessFactor === undefined ? 0 : volume.thicknessFactor, volumeLabel + '.thicknessFactor'),
      thicknessTexture: texture(volume.thicknessTexture, volumeLabel + '.thicknessTexture', document, textureCount, allowTransforms),
      attenuationDistance,
      attenuationColor,
      ior: Object.freeze({ ...ior, sourceIndex }),
    });
  }));
}
