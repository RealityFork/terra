/**
 * Factor-only KHR_materials_ior + KHR_materials_specular composition.
 *
 * Khronos combination rule:
 * F0 = min(iorF0 * specularColorFactor, 1) * specularFactor
 * F90 = specularFactor
 * The extension only affects the dielectric BRDF; the metallic BRDF remains
 * governed by core metallic-roughness factors. This parser/PBR helper rejects
 * textures, other material extensions, transparency, double-sided materials,
 * shadows, IBL and deformation rather than silently approximating them.
 *
 * Khronos source:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_specular
 */
import {
  KHR_MATERIALS_IOR,
  resolveGltfIorMaterialDescriptors,
  type GltfIorMaterialDescriptor,
  type GltfIorMaterialDocument,
} from './gltf-ior-materials.ts';
import {
  KHR_MATERIALS_SPECULAR,
  resolveGltfSpecularMaterialDescriptors,
  type GltfSpecularMaterialDescriptor,
  type GltfSpecularMaterialDocument,
} from './gltf-specular-materials.ts';

export const TERRA_GLTF_IOR_SPECULAR_ABI_ID = 'terra.gltf.pbr.ior-specular.direct.v1' as const;
export const TERRA_GLTF_IOR_SPECULAR_ABI_BYTES = 176;

export interface GltfIorSpecularMaterialDocument extends GltfIorMaterialDocument, GltfSpecularMaterialDocument {
  [key: string]: unknown;
}

export interface GltfIorSpecularMaterialDescriptor {
  readonly sourceIndex: number;
  readonly ior: GltfIorMaterialDescriptor;
  readonly specular: GltfSpecularMaterialDescriptor;
  /** min(iorF0 * specularColorFactor, 1) * specularFactor, Float32 RGB. */
  readonly dielectricF0: readonly [number, number, number];
  /** Khronos KHR_materials_specular sets dielectric F90 to specularFactor. */
  readonly dielectricF90: number;
}

export interface GltfIorSpecularDefaultMaterialDescriptor {
  readonly sourceIndex: null;
  readonly ior: GltfIorMaterialDescriptor;
  readonly specular: Omit<GltfSpecularMaterialDescriptor, 'sourceIndex'> & { readonly sourceIndex: null };
  readonly dielectricF0: readonly [number, number, number];
  readonly dielectricF90: number;
}

export interface GltfIorSpecularMaterialDescriptors {
  readonly materials: readonly GltfIorSpecularMaterialDescriptor[];
  readonly defaultMaterial: GltfIorSpecularDefaultMaterialDescriptor;
}

export interface TerraGltfIorSpecularMaterial {
  readonly abi: typeof TERRA_GLTF_IOR_SPECULAR_ABI_ID;
  readonly byteLength: typeof TERRA_GLTF_IOR_SPECULAR_ABI_BYTES;
  /** 160-byte base material prefix + vec4 (combined dielectric F0 RGB, dielectric F90). */
  readonly values: Float32Array;
  readonly descriptor: GltfIorSpecularMaterialDescriptor;
}

export interface TerraGltfIorSpecularContext {
  readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly renderPath: 'direct' | 'ibl' | 'shadow' | 'cluster';
  readonly hasMaterialTextures: boolean;
  readonly hasOtherMaterialExtensions: boolean;
  readonly doubleSided: boolean;
  readonly deformed: boolean;
}

export interface TerraGltfIorSpecularWeights {
  readonly dielectricF0: readonly [number, number, number];
  readonly dielectricF90: number;
  readonly dielectricFresnel: readonly [number, number, number];
  readonly dielectricDiffuseWeight: number;
  /** Core metallic Fresnel is not multiplied by specularFactor/color. */
  readonly metallicFresnel: readonly [number, number, number];
  readonly combinedFresnel: readonly [number, number, number];
}

export class GltfIorSpecularError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfIorSpecularError';
  }
}

type JsonObject = Record<string, unknown>;

function jsonObject(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfIorSpecularError(label + ' must be an object');
  }
  return value as JsonObject;
}

function extensionNames(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new GltfIorSpecularError(label + ' must be an array');
  const names: string[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < value.length; i += 1) {
    const name = value[i];
    if (typeof name !== 'string' || name.length === 0 || seen.has(name)) {
      throw new GltfIorSpecularError(label + '[' + i + '] must be a unique non-empty string');
    }
    seen.add(name);
    names.push(name);
  }
  return names;
}

function filteredDocument(
  document: JsonObject,
  extensionName: typeof KHR_MATERIALS_IOR | typeof KHR_MATERIALS_SPECULAR,
): JsonObject {
  const copy = { ...document };
  if (Array.isArray(document.extensionsRequired)) {
    const required = document.extensionsRequired.filter((entry) => entry === extensionName);
    if (required.length > 0) copy.extensionsRequired = required;
    else delete copy.extensionsRequired;
  }
  const materials = document.materials;
  if (Array.isArray(materials)) {
    copy.materials = materials.map((value) => {
      if (value === null || typeof value !== 'object' || Array.isArray(value)) return value;
      const material = value as JsonObject;
      const rawExtensions = material.extensions;
      if (rawExtensions === null || typeof rawExtensions !== 'object' || Array.isArray(rawExtensions)) return value;
      const extensions = rawExtensions as JsonObject;
      const payload = extensions[extensionName];
      const materialCopy = { ...material };
      if (payload !== undefined) materialCopy.extensions = { [extensionName]: payload };
      else delete materialCopy.extensions;
      return materialCopy;
    });
  }
  return copy;
}

function readCoreTexturePresence(material: JsonObject): boolean {
  const pbr = material.pbrMetallicRoughness === undefined
    ? {}
    : jsonObject(material.pbrMetallicRoughness, 'material.pbrMetallicRoughness');
  return pbr.baseColorTexture !== undefined || pbr.metallicRoughnessTexture !== undefined ||
    material.normalTexture !== undefined || material.occlusionTexture !== undefined ||
    material.emissiveTexture !== undefined;
}

/** Resolve and validate the narrow, factor-only IOR+specular material subset. */
export function resolveGltfIorSpecularMaterialDescriptors(
  documentValue: GltfIorSpecularMaterialDocument,
): GltfIorSpecularMaterialDescriptors {
  const document = jsonObject(documentValue, 'glTF document');
  const used = extensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = extensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfIorSpecularError('required extension "' + name + '" must also be listed in extensionsUsed');
    }
    if (name !== KHR_MATERIALS_IOR && name !== KHR_MATERIALS_SPECULAR) {
      throw new GltfIorSpecularError('unsupported required extension for factor-only IOR+specular path: ' + name);
    }
  }

  const sourceMaterialsValue = document.materials;
  if (sourceMaterialsValue !== undefined && !Array.isArray(sourceMaterialsValue)) {
    throw new GltfIorSpecularError('materials must be an array');
  }
  const sourceMaterials: unknown[] = sourceMaterialsValue === undefined ? [] : sourceMaterialsValue;
  for (let index = 0; index < sourceMaterials.length; index += 1) {
    const materialValue = sourceMaterials[index];
    const material = jsonObject(materialValue, 'materials[' + index + ']');
    const rawExtensions = material.extensions === undefined
      ? {}
      : jsonObject(material.extensions, 'materials[' + index + '].extensions');
    const hasIor = Object.prototype.hasOwnProperty.call(rawExtensions, KHR_MATERIALS_IOR);
    const hasSpecular = Object.prototype.hasOwnProperty.call(rawExtensions, KHR_MATERIALS_SPECULAR);
    if (!hasIor && !hasSpecular) continue;
    const otherExtensions = Object.keys(rawExtensions).filter((name) =>
      name !== KHR_MATERIALS_IOR && name !== KHR_MATERIALS_SPECULAR);
    if (otherExtensions.length > 0) {
      throw new GltfIorSpecularError(
        'materials[' + index + '] combines IOR+specular with unsupported material extensions: ' + otherExtensions.join(', '),
      );
    }
    if (material.alphaMode !== undefined && material.alphaMode !== 'OPAQUE') {
      throw new GltfIorSpecularError('materials[' + index + '] factor-only IOR+specular path requires OPAQUE alphaMode');
    }
    if (material.doubleSided === true) {
      throw new GltfIorSpecularError('materials[' + index + '] factor-only IOR+specular path rejects double-sided materials');
    }
    if (readCoreTexturePresence(material)) {
      throw new GltfIorSpecularError('materials[' + index + '] factor-only IOR+specular path rejects core material textures');
    }
  }

  const iorDescriptors = resolveGltfIorMaterialDescriptors(
    filteredDocument(document, KHR_MATERIALS_IOR) as GltfIorMaterialDocument,
  );
  const specularDescriptors = resolveGltfSpecularMaterialDescriptors(
    filteredDocument(document, KHR_MATERIALS_SPECULAR) as GltfSpecularMaterialDocument,
  );

  const materials = sourceMaterials.map((_material, index): GltfIorSpecularMaterialDescriptor => {
    const ior = iorDescriptors.materials[index]!;
    const specular = specularDescriptors.materials[index]!;
    const dielectricF0 = specular.specularColorFactor.map((color) => {
      const boundedIorColor = Math.min(Math.fround(ior.dielectricF0 * color), 1);
      return Math.fround(boundedIorColor * specular.specularFactor);
    }) as [number, number, number];
    return Object.freeze({
      sourceIndex: index,
      ior,
      specular,
      dielectricF0: Object.freeze(dielectricF0),
      dielectricF90: specular.specularFactor,
    });
  });

  const defaultIor = iorDescriptors.defaultMaterial;
  const defaultSpecular = specularDescriptors.defaultMaterial;
  const defaultF0 = defaultSpecular.specularColorFactor.map((color) => {
    const boundedIorColor = Math.min(Math.fround(defaultIor.dielectricF0 * color), 1);
    return Math.fround(boundedIorColor * defaultSpecular.specularFactor);
  }) as [number, number, number];

  return Object.freeze({
    materials: Object.freeze(materials),
    defaultMaterial: Object.freeze({
      sourceIndex: null,
      ior: defaultIor,
      specular: defaultSpecular,
      dielectricF0: Object.freeze(defaultF0),
      dielectricF90: defaultSpecular.specularFactor,
    }),
  });
}

export function assertTerraGltfIorSpecularContext(context: TerraGltfIorSpecularContext): void {
  if (!context || typeof context !== 'object') throw new GltfIorSpecularError('render context is required');
  if (context.alphaMode !== 'OPAQUE') throw new GltfIorSpecularError('IOR+specular direct path supports OPAQUE only');
  if (context.renderPath !== 'direct') throw new GltfIorSpecularError('IOR+specular subset supports direct rendering only');
  if (context.hasMaterialTextures) throw new GltfIorSpecularError('IOR+specular subset rejects material textures');
  if (context.hasOtherMaterialExtensions) throw new GltfIorSpecularError('IOR+specular subset rejects other material extensions');
  if (context.doubleSided) throw new GltfIorSpecularError('IOR+specular subset rejects double-sided materials');
  if (context.deformed) throw new GltfIorSpecularError('IOR+specular deformation composition is unsupported');
}

/** Prepare the 176-byte standalone PBR ABI: core prefix, combined dielectric F0, and F90 weight. */
export function prepareTerraGltfIorSpecularMaterial(
  document: GltfIorSpecularMaterialDocument,
  materialIndex: number,
  baseMaterial160: Float32Array,
): TerraGltfIorSpecularMaterial {
  if (!(baseMaterial160 instanceof Float32Array) || baseMaterial160.length !== 40 ||
      !baseMaterial160.every(Number.isFinite)) {
    throw new GltfIorSpecularError('base material must be a finite 160-byte Float32Array');
  }
  const descriptors = resolveGltfIorSpecularMaterialDescriptors(document);
  if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= descriptors.materials.length) {
    throw new GltfIorSpecularError('materialIndex must select a source material');
  }
  const sourceMaterials = document.materials;
  if (!Array.isArray(sourceMaterials)) throw new GltfIorSpecularError('materials must be an array');
  const source = jsonObject(sourceMaterials[materialIndex], 'materials[' + materialIndex + ']');
  const context: TerraGltfIorSpecularContext = {
    alphaMode: source.alphaMode === undefined ? 'OPAQUE' : source.alphaMode as TerraGltfIorSpecularContext['alphaMode'],
    renderPath: 'direct',
    hasMaterialTextures: readCoreTexturePresence(source),
    hasOtherMaterialExtensions: Object.keys(jsonObject(source.extensions ?? {}, 'material.extensions')).some((name) =>
      name !== KHR_MATERIALS_IOR && name !== KHR_MATERIALS_SPECULAR),
    doubleSided: source.doubleSided === true,
    deformed: false,
  };
  assertTerraGltfIorSpecularContext(context);
  const descriptor = descriptors.materials[materialIndex]!;
  const values = new Float32Array(TERRA_GLTF_IOR_SPECULAR_ABI_BYTES / Float32Array.BYTES_PER_ELEMENT);
  values.set(baseMaterial160);
  values.set(descriptor.dielectricF0, 40);
  values[43] = descriptor.dielectricF90;
  return Object.freeze({
    abi: TERRA_GLTF_IOR_SPECULAR_ABI_ID,
    byteLength: TERRA_GLTF_IOR_SPECULAR_ABI_BYTES,
    values,
    descriptor,
  });
}

function unit(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new GltfIorSpecularError(label + ' must be finite and in [0, 1]');
  }
  return value;
}

function color(value: unknown, label: string, maximum = 1): readonly [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) throw new GltfIorSpecularError(label + ' must be RGB');
  const channels = value as unknown[];
  for (const channel of channels) {
    if (typeof channel !== 'number' || !Number.isFinite(channel) || channel < 0 || channel > maximum) {
      throw new GltfIorSpecularError(label + ' values must be finite and in [0, ' + maximum + ']');
    }
  }
  return [channels[0] as number, channels[1] as number, channels[2] as number];
}

/** CPU oracle for the exact IOR+specular dielectric Fresnel and metallic-roughness energy split. */
export function evaluateTerraGltfIorSpecularWeights(
  descriptor: Pick<GltfIorSpecularMaterialDescriptor, 'dielectricF0' | 'dielectricF90'>,
  fresnelWeightValue: number,
  metallicValue: number,
  baseColorValue: readonly [number, number, number],
): TerraGltfIorSpecularWeights {
  const fresnelWeight = unit(fresnelWeightValue, 'fresnelWeight');
  const metallic = unit(metallicValue, 'metallic');
  const baseColor = color(baseColorValue, 'baseColor');
  const dielectricF0 = color(descriptor.dielectricF0, 'dielectricF0');
  const dielectricF90 = unit(descriptor.dielectricF90, 'dielectricF90');
  const dielectricFresnel = dielectricF0.map((channel) =>
    Math.fround(channel + (dielectricF90 - channel) * fresnelWeight)) as [number, number, number];
  const diffuseWeight = Math.fround(Math.max(1 - Math.max(...dielectricFresnel), 0) * (1 - metallic));
  const metallicFresnel = baseColor.map((channel) =>
    Math.fround(channel + (1 - channel) * fresnelWeight)) as [number, number, number];
  const combinedFresnel = dielectricFresnel.map((channel, index) =>
    Math.fround(channel * (1 - metallic) + metallicFresnel[index]! * metallic)) as [number, number, number];
  return Object.freeze({
    dielectricF0: Object.freeze([...dielectricF0]) as readonly [number, number, number],
    dielectricF90,
    dielectricFresnel: Object.freeze(dielectricFresnel),
    dielectricDiffuseWeight: diffuseWeight,
    metallicFresnel: Object.freeze(metallicFresnel),
    combinedFresnel: Object.freeze(combinedFresnel),
  });
}

/** WGSL pair: caller supplies the precomputed F0, avoiding a second IOR/specular attenuation. */
export const TERRA_GLTF_IOR_SPECULAR_WGSL = String.raw`
fn terraGltfIorSpecularFresnel(
  dielectricF0: vec3<f32>,
  dielectricF90: f32,
  fresnelWeight: f32
) -> vec3<f32> {
  return mix(dielectricF0, vec3<f32>(dielectricF90), clamp(fresnelWeight, 0.0, 1.0));
}

fn terraGltfIorSpecularDiffuseWeight(dielectricFresnel: vec3<f32>, metallic: f32) -> f32 {
  let maximumFresnel = max(max(dielectricFresnel.r, dielectricFresnel.g), dielectricFresnel.b);
  return max(1.0 - maximumFresnel, 0.0) * (1.0 - clamp(metallic, 0.0, 1.0));
}

fn terraGltfIorSpecularMetalFresnel(baseColor: vec3<f32>, fresnelWeight: f32) -> vec3<f32> {
  return mix(baseColor, vec3<f32>(1.0), clamp(fresnelWeight, 0.0, 1.0));
}

fn terraGltfIorSpecularCombinedFresnel(
  dielectricFresnel: vec3<f32>,
  baseColor: vec3<f32>,
  metallic: f32,
  fresnelWeight: f32
) -> vec3<f32> {
  let metal = clamp(metallic, 0.0, 1.0);
  return mix(dielectricFresnel, terraGltfIorSpecularMetalFresnel(baseColor, fresnelWeight), metal);
}
`;
