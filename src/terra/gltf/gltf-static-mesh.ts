/**
 * Import core static triangle mesh data from a self-contained glTF 2.0 GLB.
 *
 * Skinning and morph targets are rejected. Required extensions are rejected,
 * except KHR_texture_transform, KHR_materials_emissive_strength, KHR_materials_unlit,
 * KHR_materials_ior, KHR_materials_clearcoat, KHR_materials_specular, and KHR_lights_punctual
 * when their explicit external handling options are enabled.
 * Animation is rejected by default; when animationHandling is "external" the caller owns
 * animation evaluation. By default node transforms are rejected; when
 * sceneHandling is "external" the caller must evaluate them and all instances.
 * Material textures and material extensions are rejected by default. With textureHandling
 * set to "external", core textureInfo references are accepted for a separate resolver.
 */
import { parseGLB, type GLB } from './glb.ts';
import { registerValidatedQuantizedPosition, registerValidatedQuantizedTangent } from './gltf-quantized-position-provenance.ts';
import { AccessorError, readAccessor, type AccessorData } from './gltf-accessor.ts';
import { normalizeGltfMaterialParameters } from '../materials/pbr.ts';
import {
  KHR_MATERIALS_ANISOTROPY,
  KHR_MATERIALS_IRIDESCENCE,
  projectGltfFactorOnlyTripleMaterials,
  resolveGltfAnisotropyMaterialDescriptors,
  resolveGltfIridescenceMaterialDescriptors,
  resolveGltfStaticSheenDescriptors,
  resolveGltfTexturedIorClearcoatDescriptors,
  resolveGltfTexturedIorSpecularDescriptors,
  validateGltfLayeredMaterialExtensions,
  type GltfIorClearcoatHandling,
  type GltfIorSpecularHandling,
} from './materials/gltf-materials.ts';
import { validateGltfAssetVersion } from './gltf-asset-version.ts';
import { gltfVertexAttributeLayoutError } from './gltf-vertex-layout.ts';
import {
  KHR_TEXTURE_TRANSFORM,
  resolveGltfTextureTransform,
} from './materials/gltf-texture-transform.ts';
import {
  KHR_MATERIALS_EMISSIVE_STRENGTH,
  resolveGltfEmissiveStrengthDescriptors,
} from './materials/gltf-emissive-strength.ts';
import { KHR_LIGHTS_PUNCTUAL } from './lighting/gltf-punctual-lights.ts';
import { KHR_MATERIALS_UNLIT, resolveGltfUnlitMaterialDescriptors } from './materials/gltf-unlit-materials.ts';
import { KHR_MATERIALS_IOR, resolveGltfIorMaterialDescriptors } from './materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_CLEARCOAT, resolveGltfClearcoatMaterialDescriptors } from './materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_SPECULAR } from './materials/gltf-specular-materials.ts';
import { KHR_MATERIALS_SHEEN } from './materials/gltf-sheen-materials.ts';
import {
  KHR_MATERIALS_TRANSMISSION,
  KHR_MATERIALS_VOLUME,
  resolveGltfTransmissionMaterialDescriptors,
  type GltfTransmissionMaterialDescriptor,
} from './materials/gltf-transmission-materials.ts';
import {
  resolveGltfIorSpecularMaterialDescriptors,
  type GltfIorSpecularMaterialDescriptor,
} from './materials/gltf-ior-specular-pbr.ts';
import { resolveTerraViewerIorSpecularClearcoatDescriptors } from '../viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';

export interface StaticAttribute {
  values: Float64Array;
  count: number;
  componentsPerElement: number;
  componentType: number;
  normalized: boolean;
}

export interface StaticTextureInfos {
  /** Raw source TextureInfo records; transform fields are validated in opt-in external mode. */
  baseColor: Readonly<Record<string, unknown>> | null;
  metallicRoughness: Readonly<Record<string, unknown>> | null;
  normal: Readonly<Record<string, unknown>> | null;
  occlusion: Readonly<Record<string, unknown>> | null;
  emissive: Readonly<Record<string, unknown>> | null;
}

export interface StaticMaterial {
  name?: string;
  /** Preserved TextureInfo records when textureHandling is external. */
  textureInfos?: StaticTextureInfos;
  baseColorFactor: Float32Array;
  metallicFactor: number;
  roughnessFactor: number;
  emissiveFactor: Float32Array;
  /** Present when emissiveStrengthHandling is "external"; otherwise glTF default 1 applies. */
  emissiveStrength?: number;
  /** Present when iorSpecularHandling is "external"; resolved combined factor-only dielectric data. */
  iorSpecular?: GltfIorSpecularMaterialDescriptor;
  /** Present for authored transmissive materials when transmissionHandling is external. */
  transmission?: GltfTransmissionMaterialDescriptor;
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff: number;
  doubleSided: boolean;
}

export interface StaticPrimitive {
  meshIndex: number;
  primitiveIndex: number;
  /** The source mesh name, preserved exactly when present. */
  name?: string;
  /** Normalized output primitive mode; source TRIANGLES/STRIP/FAN are returned as a triangle list. */
  mode: 4;
  /** Position values in XYZ order. */
  positions: Float32Array;
  /** Normal values in XYZ order, or null if the primitive has no NORMAL. */
  normals: Float32Array | null;
  /** Triangle list indices, generated sequentially when the source omits indices. */
  indices: Uint32Array;
  /** All source vertex attributes, flattened per vertex. */
  attributes: Record<string, StaticAttribute>;
  /** Index into the returned materials array, when the source assigns one. */
  materialIndex?: number;
}

export interface StaticMeshGLB {
  primitives: StaticPrimitive[];
  materials: StaticMaterial[];
}

export interface StaticMeshOptions {
  /** Decode the static POSITION/NORMAL subset of required KHR_mesh_quantization. Defaults to reject. */
  meshQuantizationHandling?: 'reject' | 'decode';
  /**
   * "external" allows node transforms while returning mesh-local coordinates.
   * The caller MUST evaluate and apply the scene graph and its instances.
   * The default "reject" prevents silently ignoring transforms.
   */
  sceneHandling?: 'reject' | 'external';
  /** Permit animation metadata for an external evaluator. Defaults to reject. */
  animationHandling?: 'reject' | 'external';
  /** Accept core material textureInfo records for a separate data-only resolver. Defaults to reject. */
  textureHandling?: 'reject' | 'external';
  /** Delegate KHR_texture_basisu image resolution to the asset consumer. */
  basisTextureHandling?: 'external';
  /**
   * Validate and preserve KHR_texture_transform for an external UV binding adapter.
   * Defaults to reject and requires textureHandling:'external'. The importer does not
   * apply UV transforms itself; the caller must use the preserved TextureInfo.
   */
  textureTransformHandling?: 'reject' | 'external';
  /** Validate KHR_materials_emissive_strength for an external shader. Defaults to reject. */
  emissiveStrengthHandling?: 'reject' | 'external';
  /** Validate KHR_materials_unlit for a separate unlit renderer. Defaults to reject. */
  unlitHandling?: 'reject' | 'external';
  /** Validate IOR and clearcoat for an external shader. Only textured-external accepts clearcoat UV transforms. */
  iorClearcoatHandling?: GltfIorClearcoatHandling;
  /** Validate IOR and specular for an external shader. The textured mode accepts specular TextureInfo. */
  iorSpecularHandling?: GltfIorSpecularHandling;
  /** Validate factor-only IOR+specular+clearcoat together for a separate external shader. Defaults to reject. */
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
  /** Validate KHR_lights_punctual separately and permit it as externally handled, including when required. Defaults to reject. */
  punctualLightsHandling?: 'reject' | 'external';
  /** Allow morph metadata while returning only base geometry for an external fail-closed deformer. Defaults to reject. */
  morphHandling?: 'reject' | 'external';
}

export class StaticMeshError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StaticMeshError';
  }
}

/** Maximum expanded Uint32 triangle-list index output per primitive (64 MiB). */
export const MAX_TRIANGLE_LIST_INDEX_BYTES = 64 * 1024 * 1024;

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new StaticMeshError(`${label} must be an object`);
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new StaticMeshError(`${label} must be an array`);
  return value;
}

function indexValue(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new StaticMeshError(`${label} must be a non-negative safe integer`);
  }
  return value;
}

function isObjectArray(value: unknown, label: string): JsonObject[] {
  return array(value, label).map((item, index) => object(item, `${label}[${index}]`));
}

function validateVertexAttributeLayouts(document: JsonObject, meshes: readonly JsonObject[]): void {
  const error = gltfVertexAttributeLayoutError(document, meshes);
  if (error !== null) throw new StaticMeshError(error);
}

function validateExtensionNames(value: unknown, label: 'extensionsUsed' | 'extensionsRequired'): string[] {
  if (value === undefined) return [];
  const entries = array(value, label);
  if (entries.length === 0) {
    throw new StaticMeshError(`${label} must contain at least one extension when present`);
  }
  const names: string[] = [];
  const seen = new Set<string>();
  for (let index = 0; index < entries.length; index += 1) {
    const entry = entries[index];
    if (typeof entry !== 'string' || entry.length === 0) {
      throw new StaticMeshError(`${label}[${index}] must be a non-empty string`);
    }
    if (seen.has(entry)) throw new StaticMeshError(`${label} entries must be unique; duplicate "${entry}"`);
    seen.add(entry);
    names.push(entry);
  }
  return names;
}

function checkNoUnsupportedFeatures(
  document: JsonObject,
  sceneHandling: 'reject' | 'external',
  animationHandling: 'reject' | 'external',
  morphHandling: 'reject' | 'external',
  textureTransformHandling: 'reject' | 'external',
  emissiveStrengthHandling: 'reject' | 'external',
  unlitHandling: 'reject' | 'external',
  punctualLightsHandling: 'reject' | 'external',
  iorClearcoatHandling: GltfIorClearcoatHandling,
  iorSpecularHandling: GltfIorSpecularHandling,
  iorSpecularClearcoatHandling: 'reject' | 'external',
  transmissionHandling: 'reject' | 'external',
  sheenExternal: boolean,
  anisotropyExternal: boolean,
  iridescenceExternal: boolean,
  meshQuantizationEnabled: boolean,
  basisTextureExternal: boolean,
): void {
  const used = validateExtensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = validateExtensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const extension of required) {
    if (!used.includes(extension)) {
      throw new StaticMeshError(`extensionsRequired extension "${extension}" must also be listed in extensionsUsed`);
    }
  }
  const unsupportedRequired = required.filter((extension) =>
    (extension !== 'KHR_mesh_quantization' || !meshQuantizationEnabled) &&
    (extension !== 'KHR_texture_basisu' || !basisTextureExternal) &&
    (extension !== KHR_TEXTURE_TRANSFORM || (textureTransformHandling !== 'external' &&
      iorClearcoatHandling !== 'textured-external' && iorSpecularHandling !== 'textured-external' &&
      !anisotropyExternal && !iridescenceExternal)) &&
    (extension !== KHR_MATERIALS_EMISSIVE_STRENGTH || emissiveStrengthHandling !== 'external') &&
    (extension !== KHR_MATERIALS_UNLIT || unlitHandling !== 'external') &&
    (extension !== KHR_MATERIALS_SHEEN || !sheenExternal) &&
    (extension !== KHR_MATERIALS_ANISOTROPY || !anisotropyExternal) &&
    (extension !== KHR_MATERIALS_IRIDESCENCE || !iridescenceExternal) &&
    (extension !== KHR_LIGHTS_PUNCTUAL || punctualLightsHandling !== 'external') &&
    (extension !== KHR_MATERIALS_IOR || (iorClearcoatHandling === 'reject' && iorSpecularHandling === 'reject' && iorSpecularClearcoatHandling !== 'external' && transmissionHandling !== 'external')) &&
    ((extension !== KHR_MATERIALS_TRANSMISSION && extension !== KHR_MATERIALS_VOLUME) || transmissionHandling !== 'external') &&
    (extension !== KHR_MATERIALS_CLEARCOAT || (iorClearcoatHandling === 'reject' && iorSpecularClearcoatHandling !== 'external')) &&
    (extension !== KHR_MATERIALS_SPECULAR || (iorSpecularHandling === 'reject' && iorSpecularClearcoatHandling !== 'external')));
  if (unsupportedRequired.length > 0) {
    throw new StaticMeshError(`Unsupported required glTF extension(s): ${unsupportedRequired.join(', ')}`);
  }

  const animations = document.animations;
  if (animations !== undefined && array(animations, 'animations').length > 0 &&
      animationHandling === 'reject') {
    throw new StaticMeshError('animations are unsupported by the static mesh importer');
  }
  const skins = document.skins;
  if (skins !== undefined && array(skins, 'skins').length > 0) {
    throw new StaticMeshError('skins are unsupported by the static mesh importer');
  }

  if (document.nodes !== undefined) {
    const nodes = isObjectArray(document.nodes, 'nodes');
    for (let i = 0; i < nodes.length; i += 1) {
      const node = nodes[i];
      if (node.skin !== undefined) throw new StaticMeshError(`nodes[${i}].skin is unsupported`);
      if (node.weights !== undefined && morphHandling === 'reject') throw new StaticMeshError(`nodes[${i}].weights morphing is unsupported`);
      for (const transform of ['matrix', 'translation', 'rotation', 'scale']) {
        if (sceneHandling === 'reject' && node[transform] !== undefined) {
          throw new StaticMeshError(`nodes[${i}].${transform} is unsupported; node transforms are not applied`);
        }
      }
    }
  }
}

function resolveBinary(document: JsonObject, bin: Uint8Array | undefined): Uint8Array[] {
  const sourceBuffers = document.buffers === undefined ? [] : isObjectArray(document.buffers, 'buffers');
  if (sourceBuffers.length > 1) {
    throw new StaticMeshError('Self-contained GLB input supports at most one core buffer');
  }
  if (sourceBuffers.length === 0) {
    if (bin && bin.byteLength > 0) throw new StaticMeshError('GLB BIN chunk has no buffers[0] definition');
    return [];
  }

  const buffer = sourceBuffers[0];
  if (buffer.uri !== undefined) throw new StaticMeshError('External or data-URI buffers are unsupported; GLB must be self-contained');
  const byteLength = indexValue(buffer.byteLength, 'buffers[0].byteLength');
  const bytes = bin ?? new Uint8Array(0);
  if (byteLength > bytes.byteLength) {
    throw new StaticMeshError(`buffers[0].byteLength ${byteLength} exceeds the GLB BIN chunk size ${bytes.byteLength}`);
  }
  if (bytes.byteLength - byteLength > 3) {
    throw new StaticMeshError('GLB BIN chunk exceeds buffers[0].byteLength by more than the allowed three padding bytes');
  }
  return [bytes];
}

function preserveTextureInfo(
  value: unknown,
  label: string,
  document: JsonObject,
  textureTransformHandling: 'reject' | 'external',
): Readonly<Record<string, unknown>> {
  const info = object(value, label);
  if (textureTransformHandling === 'external') {
    if (!Array.isArray(document.textures)) {
      throw new StaticMeshError(`${label} requires a glTF textures array in external transform mode`);
    }
    try {
      resolveGltfTextureTransform(document, info);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(`${label} is invalid: ${detail}`);
    }
  } else if (info.extensions !== undefined) {
    const extensions = object(info.extensions, `${label}.extensions`);
    const names = Object.keys(extensions);
    if (names.length > 0) {
      throw new StaticMeshError(`${label} uses unsupported textureInfo extension(s): ${names.join(', ')}`);
    }
  }
  return Object.freeze({ ...info });
}

function convertMaterial(
  value: unknown,
  index: number,
  textureHandling: 'reject' | 'external',
  textureTransformHandling: 'reject' | 'external',
  emissiveStrengthHandling: 'reject' | 'external',
  unlitHandling: 'reject' | 'external',
  iorClearcoatHandling: GltfIorClearcoatHandling,
  iorSpecularHandling: GltfIorSpecularHandling,
  iorSpecularClearcoatHandling: 'reject' | 'external',
  sheenExternal: boolean,
  anisotropyExternal: boolean,
  iridescenceExternal: boolean,
  document: JsonObject,
  emissiveStrength: number | undefined,
  iorSpecular: GltfIorSpecularMaterialDescriptor | undefined,
  transmission: GltfTransmissionMaterialDescriptor | null | undefined,
): StaticMaterial {
  const material = object(value, `materials[${index}]`);
  if (material.name !== undefined && typeof material.name !== 'string') {
    throw new StaticMeshError(`materials[${index}].name must be a string`);
  }
  const pbr = material.pbrMetallicRoughness === undefined
    ? {}
    : object(material.pbrMetallicRoughness, `materials[${index}].pbrMetallicRoughness`);
  if (pbr.extensions !== undefined) {
    const extensions = object(pbr.extensions, `materials[${index}].pbrMetallicRoughness.extensions`);
    const names = Object.keys(extensions);
    if (names.length > 0) {
      throw new StaticMeshError(`materials[${index}].pbrMetallicRoughness uses unsupported extension(s): ${names.join(', ')}`);
    }
  }
  const textureFields = [
    ['baseColor', 'pbrMetallicRoughness.baseColorTexture', pbr.baseColorTexture],
    ['metallicRoughness', 'pbrMetallicRoughness.metallicRoughnessTexture', pbr.metallicRoughnessTexture],
    ['normal', 'normalTexture', material.normalTexture],
    ['occlusion', 'occlusionTexture', material.occlusionTexture],
    ['emissive', 'emissiveTexture', material.emissiveTexture],
  ] as const;
  const preservedTextureInfos: Partial<Record<keyof StaticTextureInfos, Readonly<Record<string, unknown>> | null>> = {};
  for (const [slot, field, texture] of textureFields) {
    if (texture === undefined) {
      preservedTextureInfos[slot] = null;
      continue;
    }
    if (textureHandling === 'reject') {
      throw new StaticMeshError(`materials[${index}].${field} is unsupported; set textureHandling to external for core textureInfo`);
    }
    preservedTextureInfos[slot] = preserveTextureInfo(
      texture,
      `materials[${index}].${field}`,
      document,
      textureTransformHandling,
    );
  }
  if (material.extensions !== undefined) {
    const extensions = object(material.extensions, `materials[${index}].extensions`);
    const names = Object.keys(extensions).filter((name) =>
      (name !== KHR_MATERIALS_EMISSIVE_STRENGTH || emissiveStrengthHandling !== 'external') &&
      (name !== KHR_MATERIALS_UNLIT || unlitHandling !== 'external') &&
      (name !== KHR_MATERIALS_SHEEN || !sheenExternal) &&
      (name !== KHR_MATERIALS_ANISOTROPY || !anisotropyExternal) &&
      (name !== KHR_MATERIALS_IRIDESCENCE || !iridescenceExternal) &&
      (name !== KHR_MATERIALS_IOR || (iorClearcoatHandling === 'reject' && iorSpecularHandling === 'reject' && iorSpecularClearcoatHandling !== 'external' && !transmission)) &&
      ((name !== KHR_MATERIALS_TRANSMISSION && name !== KHR_MATERIALS_VOLUME) || !transmission) &&
      (name !== KHR_MATERIALS_CLEARCOAT || (iorClearcoatHandling === 'reject' && iorSpecularClearcoatHandling !== 'external')) &&
      (name !== KHR_MATERIALS_SPECULAR || (iorSpecularHandling === 'reject' && iorSpecularClearcoatHandling !== 'external')));
    if (names.length > 0) {
      throw new StaticMeshError(`materials[${index}] uses unsupported material extension(s): ${names.join(', ')}`);
    }
  }

  let normalized: ReturnType<typeof normalizeGltfMaterialParameters>;
  try {
    normalized = normalizeGltfMaterialParameters(material);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new StaticMeshError(`materials[${index}] has invalid core material parameters: ${detail}`);
  }
  return {
    ...(material.name === undefined ? {} : { name: material.name }),
    ...(textureHandling === 'external'
      ? { textureInfos: preservedTextureInfos as StaticTextureInfos }
      : {}),
    baseColorFactor: new Float32Array(normalized.pbrMetallicRoughness.baseColorFactor),
    metallicFactor: normalized.pbrMetallicRoughness.metallicFactor,
    roughnessFactor: normalized.pbrMetallicRoughness.roughnessFactor,
    emissiveFactor: new Float32Array(normalized.emissiveFactor),
    ...(emissiveStrength === undefined ? {} : { emissiveStrength }),
    ...(iorSpecular === undefined ? {} : { iorSpecular }),
    ...(transmission ? { transmission } : {}),
    alphaMode: normalized.alphaMode,
    alphaCutoff: normalized.alphaCutoff,
    doubleSided: normalized.doubleSided,
  };
}

function validatePositionBounds(
  document: JsonObject,
  accessorIndex: number,
  values: Float64Array,
  label: string,
  componentType: number,
): void {
  const accessors = isObjectArray(document.accessors, 'accessors');
  const accessor = accessors[accessorIndex];
  if (!accessor) throw new StaticMeshError(`${label} references missing accessor ${accessorIndex}`);
  if (accessor.min === undefined || accessor.max === undefined) {
    throw new StaticMeshError(`${label} POSITION accessor must define both min and max`);
  }
  const min = array(accessor.min, `${label} POSITION accessor min`);
  const max = array(accessor.max, `${label} POSITION accessor max`);
  if (min.length !== 3 || max.length !== 3) {
    throw new StaticMeshError(`${label} POSITION accessor min and max must each contain three values`);
  }
  const actualMin = [Infinity, Infinity, Infinity];
  const actualMax = [-Infinity, -Infinity, -Infinity];
  for (let vertex = 0; vertex < values.length / 3; vertex += 1) {
    for (let component = 0; component < 3; component += 1) {
      const value = values[vertex * 3 + component];
      actualMin[component] = Math.min(actualMin[component], value);
      actualMax[component] = Math.max(actualMax[component], value);
    }
  }
  for (let component = 0; component < 3; component += 1) {
    const declaredMin = min[component];
    const declaredMax = max[component];
    if (typeof declaredMin !== 'number' || !Number.isFinite(declaredMin) ||
        typeof declaredMax !== 'number' || !Number.isFinite(declaredMax)) {
      throw new StaticMeshError(`${label} POSITION accessor min and max must contain finite numbers`);
    }
    const decodeBound = (value: number): number => {
      if (componentType === 5126) return Math.fround(value);
      const ranges: Record<number, readonly [number, number]> = { 5120: [-128, 127], 5121: [0, 255], 5122: [-32768, 32767], 5123: [0, 65535] };
      const range = ranges[componentType];
      if (!range || !Number.isInteger(value) || value < range[0] || value > range[1]) {
        throw new StaticMeshError(`${label} POSITION accessor bounds must fit their integer component type`);
      }
      return value;
    };
    if (decodeBound(declaredMin) !== actualMin[component]) {
      throw new StaticMeshError(`${label} POSITION accessor min does not match decoded data`);
    }
    if (decodeBound(declaredMax) !== actualMax[component]) {
      throw new StaticMeshError(`${label} POSITION accessor max does not match decoded data`);
    }
  }
}

function checkIndexAccessorHasNoStride(
  document: JsonObject,
  accessorIndex: number,
  label: string,
): void {
  const accessors = isObjectArray(document.accessors, 'accessors');
  const accessor = accessors[accessorIndex];
  if (!accessor) throw new StaticMeshError(`${label} references missing accessor ${accessorIndex}`);
  if (accessor.bufferView === undefined) return;
  const viewIndex = indexValue(accessor.bufferView, `${label} accessor.bufferView`);
  const views = isObjectArray(document.bufferViews, 'bufferViews');
  const view = views[viewIndex];
  if (!view) throw new StaticMeshError(`${label} references missing bufferView ${viewIndex}`);
  if (view.byteStride !== undefined) {
    throw new StaticMeshError(`${label} index bufferView must not define byteStride; indices are tightly packed`);
  }
}

function copyAttribute(source: AccessorData): StaticAttribute {
  return {
    values: source.values,
    count: source.count,
    componentsPerElement: source.componentsPerElement,
    componentType: source.componentType,
    normalized: source.normalized,
  };
}

function readTrianglePrimitive(
  document: JsonObject,
  buffers: readonly Uint8Array[],
  mesh: JsonObject,
  meshIndex: number,
  primitiveValue: unknown,
  primitiveIndex: number,
  materialCount: number,
  morphHandling: 'reject' | 'external',
  meshQuantizationEnabled: boolean,
): StaticPrimitive {
  const primitive = object(primitiveValue, `meshes[${meshIndex}].primitives[${primitiveIndex}]`);
  const mode = primitive.mode === undefined ? 4 : primitive.mode;
  if (mode !== 4 && mode !== 5 && mode !== 6) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] uses unsupported mode ${String(mode)}; TRIANGLES (4), TRIANGLE_STRIP (5), or TRIANGLE_FAN (6) is required`);
  }
  if (primitive.targets !== undefined && array(primitive.targets, `meshes[${meshIndex}].primitives[${primitiveIndex}].targets`).length > 0 && (morphHandling === 'reject' || meshQuantizationEnabled)) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] morph targets are unsupported`);
  }

  const attributes = object(primitive.attributes, `meshes[${meshIndex}].primitives[${primitiveIndex}].attributes`);
  if (attributes.JOINTS_0 !== undefined || attributes.JOINTS_1 !== undefined ||
      attributes.WEIGHTS_0 !== undefined || attributes.WEIGHTS_1 !== undefined) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] has skinning attributes`);
  }
  if (attributes.POSITION === undefined) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] is missing required POSITION`);
  }

  const decoded: Record<string, StaticAttribute> = {};
  for (const [semantic, accessorRef] of Object.entries(attributes)) {
    const accessorIndex = indexValue(accessorRef, `meshes[${meshIndex}].primitives[${primitiveIndex}].attributes.${semantic}`);
    if (meshQuantizationEnabled && (semantic === 'POSITION' || semantic === 'NORMAL')) {
      const accessor = object(array(document.accessors, 'accessors')[accessorIndex], `accessors[${accessorIndex}]`);
      if (accessor.componentType !== 5126) {
        if (accessor.sparse !== undefined) throw new StaticMeshError('Sparse quantized mesh attributes are not supported');
        const viewIndex = indexValue(accessor.bufferView, `accessors[${accessorIndex}].bufferView`);
        const view = object(array(document.bufferViews, 'bufferViews')[viewIndex], `bufferViews[${viewIndex}]`);
        if (view.byteStride === undefined) throw new StaticMeshError(`Quantized ${semantic} VEC3 requires an explicit four-byte-aligned stride`);
      }
    }
    const accessor = readAccessor(document, buffers, accessorIndex);
    if (meshQuantizationEnabled && semantic === 'TANGENT' && accessor.componentType !== 5126 && accessor.type !== 'VEC4') {
      throw new StaticMeshError('Quantized TANGENT must be a normalized BYTE or SHORT VEC4');
    }
    for (let component = 0; component < accessor.values.length; component += 1) {
      if (!Number.isFinite(accessor.values[component])) {
        throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] attribute ${semantic} contains a non-finite value`);
      }
    }
    decoded[semantic] = copyAttribute(accessor);
  }

  const positionAccessorIndex = indexValue(attributes.POSITION, `meshes[${meshIndex}].primitives[${primitiveIndex}].attributes.POSITION`);
  const positionAccessor = readAccessor(document, buffers, positionAccessorIndex);
  const quantizedPosition = meshQuantizationEnabled && [5120, 5121, 5122, 5123].includes(positionAccessor.componentType);
  if (positionAccessor.type !== 'VEC3' || (!quantizedPosition && (positionAccessor.componentType !== 5126 || positionAccessor.normalized))) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] POSITION must be an unnormalized FLOAT VEC3 accessor`);
  }
  // glTF quantized min/max are stored in the raw integer domain, even when
  // the accessor is normalized. Validate against raw values to distinguish
  // signed minimum from its clamped-normalized neighbour.
  const positionBoundsValues = quantizedPosition && positionAccessor.normalized
    ? readAccessor({
        ...document,
        accessors: array(document.accessors, 'accessors').map((entry, index) =>
          index === positionAccessorIndex ? { ...object(entry, `accessors[${index}]`), normalized: false } : entry),
      }, buffers, positionAccessorIndex).values
    : positionAccessor.values;
  validatePositionBounds(
    document,
    positionAccessorIndex,
    positionBoundsValues,
    `meshes[${meshIndex}].primitives[${primitiveIndex}]`,
    positionAccessor.componentType,
  );
  const vertexCount = positionAccessor.count;
  for (const [semantic, attribute] of Object.entries(decoded)) {
    if (attribute.count !== vertexCount) {
      throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] attribute ${semantic} count does not match POSITION`);
    }
  }
  for (const [semantic, accessor] of Object.entries(decoded)) {
    if (semantic.startsWith('NORMAL')) {
      const quantizedNormal = meshQuantizationEnabled && [5120, 5122].includes(accessor.componentType) && accessor.normalized;
      if (accessor.componentsPerElement !== 3 || (!quantizedNormal && (accessor.componentType !== 5126 || accessor.normalized))) {
        throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] ${semantic} must be a FLOAT VEC3 accessor`);
      }
    }
  }
  if (meshQuantizationEnabled) {
    for (const [semantic, attribute] of Object.entries(decoded)) {
      if (semantic === 'TANGENT' && attribute.componentType !== 5126) {
        if (attribute.componentsPerElement !== 4 || ![5120, 5122].includes(attribute.componentType) || !attribute.normalized) {
          throw new StaticMeshError('Quantized TANGENT must be a normalized BYTE or SHORT VEC4');
        }
        for (let i = 0; i < attribute.values.length; i += 4) {
          const x = attribute.values[i]!, y = attribute.values[i + 1]!, z = attribute.values[i + 2]!, w = attribute.values[i + 3]!;
          if (Math.hypot(x, y, z) === 0 || Math.abs(w) !== 1) {
            throw new StaticMeshError('Quantized TANGENT requires a nonzero direction and handedness ±1');
          }
        }
      }
      if (semantic.startsWith('TEXCOORD_') && attribute.componentType !== 5126 &&
          !([5121, 5123].includes(attribute.componentType) && attribute.normalized)) {
        throw new StaticMeshError('Quantized TEXCOORD is not supported by the current mesh quantization subset');
      }
    }
  }
  const positions = new Float32Array(positionAccessor.values.length);
  for (let i = 0; i < positions.length; i += 1) {
    const value = positionAccessor.values[i];
    if (!Number.isFinite(value)) throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] POSITION contains a non-finite value`);
    positions[i] = value;
  }

  const normalAccessor = decoded.NORMAL;
  const normals = normalAccessor === undefined ? null : new Float32Array(normalAccessor.values);
  const indicesRef = primitive.indices;
  let sourceIndexCount = vertexCount;
  if (indicesRef !== undefined) {
    const indexAccessorIndex = indexValue(indicesRef, `meshes[${meshIndex}].primitives[${primitiveIndex}].indices`);
    const accessors = array(document.accessors, 'accessors');
    const indexMetadata = object(accessors[indexAccessorIndex], `accessors[${indexAccessorIndex}]`);
    sourceIndexCount = indexValue(indexMetadata.count, `accessors[${indexAccessorIndex}].count`);
  }
  if (sourceIndexCount < 3) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] must contain at least three indices/vertices`);
  }
  if (mode === 4 && sourceIndexCount % 3 !== 0) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] triangle index count must be divisible by three`);
  }
  const outputIndexCount = mode === 4 ? sourceIndexCount : (sourceIndexCount - 2) * 3;
  const outputBytes = outputIndexCount * Uint32Array.BYTES_PER_ELEMENT;
  if (!Number.isSafeInteger(outputIndexCount) || outputBytes > MAX_TRIANGLE_LIST_INDEX_BYTES) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] expanded triangle-list indices exceed ${MAX_TRIANGLE_LIST_INDEX_BYTES} bytes`);
  }
  let sourceIndices: Uint32Array;
  if (indicesRef === undefined) {
    sourceIndices = new Uint32Array(sourceIndexCount);
    for (let i = 0; i < sourceIndexCount; i += 1) sourceIndices[i] = i;
  } else {
    const indexAccessorIndex = indexValue(indicesRef, `meshes[${meshIndex}].primitives[${primitiveIndex}].indices`);
    const indexLabel = `meshes[${meshIndex}].primitives[${primitiveIndex}]`;
    checkIndexAccessorHasNoStride(document, indexAccessorIndex, indexLabel);
    const indexAccessor = readAccessor(document, buffers, indexAccessorIndex);
    if (indexAccessor.type !== 'SCALAR' || indexAccessor.normalized ||
        (indexAccessor.componentType !== 5121 && indexAccessor.componentType !== 5123 && indexAccessor.componentType !== 5125)) {
      throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] indices must be an unnormalized UNSIGNED_BYTE/SHORT/INT SCALAR accessor`);
    }
    if (indexAccessor.count !== sourceIndexCount) {
      throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] index accessor count changed during validation`);
    }
    sourceIndices = new Uint32Array(indexAccessor.count);
    const reservedIndex = indexAccessor.componentType === 5121
      ? 0xff
      : indexAccessor.componentType === 5123 ? 0xffff : 0xffffffff;
    for (let i = 0; i < indexAccessor.count; i += 1) {
      const value = indexAccessor.values[i];
      if (value === reservedIndex) {
        throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] index ${value} is the reserved maximum value for its component type`);
      }
      if (value >= vertexCount) {
        throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] index ${value} exceeds vertex count ${vertexCount}`);
      }
      sourceIndices[i] = value;
    }
  }
  let indices: Uint32Array;
  if (mode === 4) {
    indices = sourceIndices;
  } else {
    indices = new Uint32Array(outputIndexCount);
    let output = 0;
    for (let triangle = 0; triangle < sourceIndexCount - 2; triangle += 1) {
      if (mode === 5) {
        const first = sourceIndices[triangle]!;
        const second = sourceIndices[triangle + 1]!;
        const third = sourceIndices[triangle + 2]!;
        // Alternate the first two vertices so every strip triangle keeps the
        // same front-face winding. Degenerate connector triangles stay in the
        // stream and still advance parity, matching triangle-strip semantics.
        if (triangle % 2 === 0) {
          indices[output] = first;
          indices[output + 1] = second;
        } else {
          indices[output] = second;
          indices[output + 1] = first;
        }
        indices[output + 2] = third;
      } else {
        indices[output] = sourceIndices[0]!;
        indices[output + 1] = sourceIndices[triangle + 1]!;
        indices[output + 2] = sourceIndices[triangle + 2]!;
      }
      output += 3;
    }
  }

  const materialIndex = primitive.material === undefined
    ? undefined
    : indexValue(primitive.material, `meshes[${meshIndex}].primitives[${primitiveIndex}].material`);
  if (materialIndex !== undefined && materialIndex >= materialCount) {
    throw new StaticMeshError(`meshes[${meshIndex}].primitives[${primitiveIndex}] references missing material ${materialIndex}`);
  }
  if (mesh.weights !== undefined && array(mesh.weights, `meshes[${meshIndex}].weights`).length > 0 && morphHandling === 'reject') {
    throw new StaticMeshError(`meshes[${meshIndex}] morph weights are unsupported`);
  }
  if (mesh.name !== undefined && typeof mesh.name !== 'string') {
    throw new StaticMeshError(`meshes[${meshIndex}].name must be a string`);
  }
  const result: StaticPrimitive = {
    meshIndex,
    primitiveIndex,
    ...(mesh.name === undefined ? {} : { name: mesh.name }),
    mode: 4,
    positions,
    normals,
    indices,
    attributes: decoded,
    ...(materialIndex === undefined ? {} : { materialIndex }),
  };
  if (quantizedPosition) registerValidatedQuantizedPosition(result);
  if (meshQuantizationEnabled && decoded.TANGENT && decoded.TANGENT.componentType !== 5126) registerValidatedQuantizedTangent(result);
  return result;
}

/**
 * Parse and decode mesh-local triangle geometry from a self-contained GLB 2.0.
 * Each source mesh primitive becomes one result entry in source order. Scene selection,
 * node instancing, and node transforms are not evaluated.
 */
export function parseStaticGLB(input: ArrayBuffer | Uint8Array, options: StaticMeshOptions = {}): StaticMeshGLB {
  return decodeStaticMesh(() => parseGLB(input), options);
}

/**
 * Scene importers already own a validated container. Defer reading it until the
 * standalone byte entry point has checked its mesh options, preserving error order.
 */
export function decodeStaticMesh(readContainer: () => GLB, options: StaticMeshOptions): StaticMeshGLB {
  const sceneHandling = options.sceneHandling ?? 'reject';
  if (sceneHandling !== 'reject' && sceneHandling !== 'external') {
    throw new StaticMeshError('sceneHandling must be reject or external');
  }
  const animationHandling = options.animationHandling ?? 'reject';
  if (animationHandling !== 'reject' && animationHandling !== 'external') {
    throw new StaticMeshError('animationHandling must be reject or external');
  }
  const textureHandling = options.textureHandling ?? 'reject';
  if (textureHandling !== 'reject' && textureHandling !== 'external') {
    throw new StaticMeshError('textureHandling must be reject or external');
  }
  const morphHandling = options.morphHandling ?? 'reject';
  if (morphHandling !== 'reject' && morphHandling !== 'external') {
    throw new StaticMeshError('morphHandling must be reject or external');
  }
  const meshQuantizationHandling = options.meshQuantizationHandling ?? 'reject';
  if (meshQuantizationHandling !== 'reject' && meshQuantizationHandling !== 'decode') throw new StaticMeshError('meshQuantizationHandling must be reject or decode');
  const parsed = readContainer();
  const document = object(parsed.json, 'glTF document');
  const quantizationUsed = Array.isArray(document.extensionsUsed) && document.extensionsUsed.includes('KHR_mesh_quantization');
  const quantizationRequired = Array.isArray(document.extensionsRequired) && document.extensionsRequired.includes('KHR_mesh_quantization');
  if (quantizationUsed && !quantizationRequired) throw new StaticMeshError('KHR_mesh_quantization must be listed in extensionsRequired');
  const meshQuantizationEnabled = quantizationRequired && meshQuantizationHandling === 'decode';
  const asset = object(document.asset, 'asset');
  try {
    validateGltfAssetVersion(asset);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new StaticMeshError(message);
  }
  const textureTransformHandling = options.textureTransformHandling ?? 'reject';
  if (textureTransformHandling !== 'reject' && textureTransformHandling !== 'external') {
    throw new StaticMeshError('textureTransformHandling must be reject or external');
  }
  if (textureTransformHandling === 'external' && textureHandling !== 'external') {
    throw new StaticMeshError("textureTransformHandling:'external' requires textureHandling:'external'");
  }
  const emissiveStrengthHandling = options.emissiveStrengthHandling ?? 'reject';
  const unlitHandling = options.unlitHandling ?? 'reject';
  if (unlitHandling !== 'reject' && unlitHandling !== 'external') {
    throw new StaticMeshError('unlitHandling must be reject or external');
  }
  const punctualLightsHandling = options.punctualLightsHandling ?? 'reject';
  if (punctualLightsHandling !== 'reject' && punctualLightsHandling !== 'external') {
    throw new StaticMeshError('punctualLightsHandling must be reject or external');
  }
  const iorClearcoatHandling = options.iorClearcoatHandling ?? 'reject';
  if (iorClearcoatHandling !== 'reject' && iorClearcoatHandling !== 'external' && iorClearcoatHandling !== 'textured-external') {
    throw new StaticMeshError('iorClearcoatHandling must be reject, external, or textured-external');
  }
  const iorSpecularHandling = options.iorSpecularHandling ?? 'reject';
  if (iorSpecularHandling !== 'reject' && iorSpecularHandling !== 'external' && iorSpecularHandling !== 'textured-external') {
    throw new StaticMeshError('iorSpecularHandling must be reject, external, or textured-external');
  }
  const iorSpecularClearcoatHandling = options.iorSpecularClearcoatHandling ?? 'reject';
  if (iorSpecularClearcoatHandling !== 'reject' && iorSpecularClearcoatHandling !== 'external') {
    throw new StaticMeshError('iorSpecularClearcoatHandling must be reject or external');
  }
  const transmissionHandling = options.transmissionHandling ?? 'reject';
  if (transmissionHandling !== 'reject' && transmissionHandling !== 'external') {
    throw new StaticMeshError('transmissionHandling must be reject or external');
  }
  const layeredMaterialsHandling = options.layeredMaterialsHandling ?? 'reject';
  if (layeredMaterialsHandling !== 'reject' && layeredMaterialsHandling !== 'external') {
    throw new StaticMeshError('layeredMaterialsHandling must be reject or external');
  }
  const sheenExternal = options.sheenHandling === 'external';
  const anisotropyExternal = options.anisotropyHandling === 'external';
  const iridescenceExternal = options.iridescenceHandling === 'external';
  const sheenRequired = sheenExternal && Array.isArray(document.extensionsRequired) &&
    document.extensionsRequired.includes(KHR_MATERIALS_SHEEN);
  let emissiveStrengths: readonly number[] | undefined;
  if (emissiveStrengthHandling !== 'reject' && emissiveStrengthHandling !== 'external') {
    throw new StaticMeshError('emissiveStrengthHandling must be reject or external');
  }
  const enabledExternalExtensions = new Set<string>([
    ...(meshQuantizationEnabled ? ['KHR_mesh_quantization'] : []),
    ...(emissiveStrengthHandling === 'external' ? [KHR_MATERIALS_EMISSIVE_STRENGTH] : []),
    ...(unlitHandling === 'external' ? [KHR_MATERIALS_UNLIT] : []),
    ...(sheenExternal ? [KHR_MATERIALS_SHEEN] : []),
    ...(anisotropyExternal ? [KHR_MATERIALS_ANISOTROPY] : []),
    ...(iridescenceExternal ? [KHR_MATERIALS_IRIDESCENCE] : []),
    ...(punctualLightsHandling === 'external' ? [KHR_LIGHTS_PUNCTUAL] : []),
    ...(textureTransformHandling === 'external' || iorClearcoatHandling === 'textured-external' ||
      iorSpecularHandling === 'textured-external' || anisotropyExternal || iridescenceExternal ? [KHR_TEXTURE_TRANSFORM] : []),
    ...(iorClearcoatHandling !== 'reject' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT] : []),
    ...(iorSpecularHandling !== 'reject' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR] : []),
    ...(iorSpecularClearcoatHandling === 'external' ? [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT] : []),
    ...(transmissionHandling === 'external' ? [KHR_MATERIALS_TRANSMISSION, KHR_MATERIALS_VOLUME, KHR_MATERIALS_IOR] : []),
    ...(options.basisTextureHandling === 'external' ? ['KHR_texture_basisu'] : []),
  ]);
  if (document.extensionsRequired !== undefined) {
    const required = validateExtensionNames(document.extensionsRequired, 'extensionsRequired');
    const used = validateExtensionNames(document.extensionsUsed, 'extensionsUsed');
    for (const extension of required) {
      if (!used.includes(extension)) {
        throw new StaticMeshError(`extensionsRequired extension "${extension}" must also be listed in extensionsUsed`);
      }
    }
    const unsupported = required.filter((extension) => !enabledExternalExtensions.has(extension));
    if (unsupported.length > 0) {
      throw new StaticMeshError('Unsupported required glTF extension(s): ' + unsupported.join(', '));
    }
  }
  try {
    if (layeredMaterialsHandling === 'external') validateGltfLayeredMaterialExtensions(document);
    if (anisotropyExternal) resolveGltfAnisotropyMaterialDescriptors(document);
    if (iridescenceExternal) resolveGltfIridescenceMaterialDescriptors(document);
    if (sheenExternal) resolveGltfStaticSheenDescriptors(document, layeredMaterialsHandling);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new StaticMeshError(detail);
  }
  const descriptorDocument = (handledExtensions: readonly string[]): JsonObject => {
    const copy = { ...document };
    const handled = new Set(handledExtensions);
    const filtered = Array.isArray(document.extensionsRequired)
      ? document.extensionsRequired.filter((entry): entry is string =>
          typeof entry === 'string' && handled.has(entry))
      : [];
    if (filtered.length > 0) copy.extensionsRequired = filtered;
    else delete copy.extensionsRequired;
    if (Array.isArray(document.materials)) {
      copy.materials = document.materials.map((value) => {
        if (value === null || typeof value !== 'object' || Array.isArray(value)) return value;
        const material = value as JsonObject;
        const extensions = material.extensions;
        if (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions)) return value;
        const filteredExtensions: JsonObject = {};
        for (const [name, payload] of Object.entries(extensions as JsonObject)) {
          if (handled.has(name)) filteredExtensions[name] = payload;
        }
        const materialCopy = { ...material };
        if (Object.keys(filteredExtensions).length > 0) materialCopy.extensions = filteredExtensions;
        else delete materialCopy.extensions;
        return materialCopy;
      });
    }
    return copy;
  };
  let iorSpecularDescriptors: readonly GltfIorSpecularMaterialDescriptor[] | undefined;
  if (iorSpecularHandling !== 'reject' && Array.isArray(document.materials)) {
    for (let index = 0; index < document.materials.length; index += 1) {
      const material = object(document.materials[index], `materials[${index}]`);
      const extensions = material.extensions === undefined ? {} : object(material.extensions, `materials[${index}].extensions`);
      const hasIor = Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_IOR);
      const hasSpecular = Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_SPECULAR);
      if ((hasIor || hasSpecular) &&
          (Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_UNLIT) ||
           Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_pbrSpecularGlossiness'))) {
        throw new StaticMeshError(`materials[${index}] combines IOR/specular with an incompatible unlit or specular-glossiness extension`);
      }
      if (hasSpecular && iorSpecularClearcoatHandling !== 'external' && layeredMaterialsHandling !== 'external' &&
          Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_CLEARCOAT)) {
        throw new StaticMeshError(`materials[${index}] combines KHR_materials_specular with clearcoat and requires the explicit factor-only combined capability`);
      }
    }
  }
  if (iorSpecularHandling === 'external') {
    try {
      const validationDocument = descriptorDocument([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR]);
      iorSpecularDescriptors = resolveGltfIorSpecularMaterialDescriptors(validationDocument).materials;
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(detail);
    }
  } else if (iorSpecularHandling === 'textured-external') {
    try {
      resolveGltfTexturedIorSpecularDescriptors(document);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(detail);
    }
  }
  if (iorClearcoatHandling !== 'reject') {
    try {
      if (iorClearcoatHandling === 'textured-external') {
        resolveGltfTexturedIorClearcoatDescriptors(document);
      } else {
        const validationDocument = descriptorDocument([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]);
        resolveGltfIorMaterialDescriptors(validationDocument);
        resolveGltfClearcoatMaterialDescriptors(validationDocument);
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(detail);
    }
  }
  if (iorSpecularClearcoatHandling === 'external') {
    try {
      const validationDocument = iorSpecularHandling === 'textured-external'
        ? projectGltfFactorOnlyTripleMaterials(document)
        : sheenRequired
          ? descriptorDocument([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT])
          : document;
      resolveTerraViewerIorSpecularClearcoatDescriptors(validationDocument);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(detail);
    }
  }
  if (unlitHandling !== 'reject' && unlitHandling !== 'external') {
    throw new StaticMeshError('unlitHandling must be reject or external');
  }
  if (unlitHandling === 'external') {
    try {
      resolveGltfUnlitMaterialDescriptors(descriptorDocument([KHR_MATERIALS_UNLIT]));
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(detail);
    }
  }
  if (emissiveStrengthHandling === 'external') {
    try {
      emissiveStrengths = resolveGltfEmissiveStrengthDescriptors(descriptorDocument([KHR_MATERIALS_EMISSIVE_STRENGTH])).materials.map((item) => item.emissiveStrength);
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(detail);
    }
  }
  let transmissionDescriptors: ReturnType<typeof resolveGltfTransmissionMaterialDescriptors> | undefined;
  if (transmissionHandling === 'external') {
    try {
      transmissionDescriptors = resolveGltfTransmissionMaterialDescriptors(document, { textureTransformHandling });
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new StaticMeshError(detail);
    }
  }
  checkNoUnsupportedFeatures(
    document,
    sceneHandling,
    animationHandling,
    morphHandling,
    textureTransformHandling,
    emissiveStrengthHandling,
    unlitHandling,
    punctualLightsHandling,
    iorClearcoatHandling,
    iorSpecularHandling,
    iorSpecularClearcoatHandling,
    transmissionHandling,
    sheenExternal,
    anisotropyExternal,
    iridescenceExternal,
    meshQuantizationEnabled,
    options.basisTextureHandling === 'external',
  );
  const buffers = resolveBinary(document, parsed.bin);
  const materialsSource = document.materials === undefined ? [] : array(document.materials, 'materials');
  const materialTextureDocument = meshQuantizationEnabled || transmissionHandling === 'external' ||
    options.basisTextureHandling === 'external' || iorClearcoatHandling === 'textured-external' ||
    iorSpecularHandling === 'textured-external' || sheenRequired || anisotropyExternal || iridescenceExternal
    ? descriptorDocument([KHR_TEXTURE_TRANSFORM]) : document;
  const materials = materialsSource.map((material, index) =>
    convertMaterial(
      material,
      index,
      textureHandling,
      textureTransformHandling,
      emissiveStrengthHandling,
      unlitHandling,
      iorClearcoatHandling,
      iorSpecularHandling,
      iorSpecularClearcoatHandling,
      sheenExternal,
      anisotropyExternal,
      iridescenceExternal,
      materialTextureDocument,
      emissiveStrengths?.[index],
      iorSpecularDescriptors?.[index],
      transmissionDescriptors?.[index],
    ));
  const meshes = document.meshes === undefined ? [] : isObjectArray(document.meshes, 'meshes');
  validateVertexAttributeLayouts(document, meshes);
  const primitives: StaticPrimitive[] = [];

  for (let meshIndex = 0; meshIndex < meshes.length; meshIndex += 1) {
    const mesh = meshes[meshIndex];
    if (mesh.primitives === undefined) throw new StaticMeshError(`meshes[${meshIndex}].primitives is required`);
    const meshPrimitives = array(mesh.primitives, `meshes[${meshIndex}].primitives`);
    if (meshPrimitives.length === 0) throw new StaticMeshError(`meshes[${meshIndex}].primitives must not be empty`);
    for (let primitiveIndex = 0; primitiveIndex < meshPrimitives.length; primitiveIndex += 1) {
      primitives.push(readTrianglePrimitive(document, buffers, mesh, meshIndex, meshPrimitives[primitiveIndex], primitiveIndex, materials.length, morphHandling, meshQuantizationEnabled));
    }
  }
  return { primitives, materials };
}

/** Re-export the accessor error for callers that want one import surface. */
export { AccessorError };
