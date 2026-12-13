/**
 * Experimental factor-only IOR + specular + clearcoat direct material path.
 *
 * ABI is 208 bytes: the existing 160-byte viewer prefix, the standalone
 * IOR/specular vec4 (dielectric F0 RGB, F90), then the existing 32-byte
 * IOR/clearcoat tail. The duplicated IOR F0 is intentional: this keeps each
 * existing tail layout intact and makes ABI composition explicit.
 *
 * This module is not wired into a renderer. It supports only single-sided,
 * OPAQUE, texture-free direct materials and rejects any extension outside the
 * three explicitly composed KHR material extensions.
 */
import {
  KHR_MATERIALS_IOR,
  type GltfIorMaterialDocument,
} from '../../gltf/materials/gltf-ior-materials.ts';
import {
  KHR_MATERIALS_CLEARCOAT,
  resolveGltfClearcoatMaterialDescriptors,
  type GltfClearcoatMaterialDocument,
} from '../../gltf/materials/gltf-clearcoat-materials.ts';
import {
  KHR_MATERIALS_SPECULAR,
  type GltfSpecularMaterialDocument,
} from '../../gltf/materials/gltf-specular-materials.ts';
import {
  evaluateTerraGltfIorSpecularWeights,
  prepareTerraGltfIorSpecularMaterial,
  resolveGltfIorSpecularMaterialDescriptors,
  type GltfIorSpecularMaterialDescriptor,
  type GltfIorSpecularMaterialDocument,
} from '../../gltf/materials/gltf-ior-specular-pbr.ts';
import { prepareTerraViewerIorClearcoatMaterial } from './viewer-ior-clearcoat-pbr.ts';
import { evaluateTerraGltfClearcoatDirect, type TerraGltfClearcoatInput, type TerraGltfClearcoatResult } from '../../gltf/materials/gltf-clearcoat.ts';
import { composeTerraViewerIorSpecularShader } from './viewer-ior-specular-pbr.ts';
import { composeTerraGltfClearcoatShader } from '../../gltf/materials/gltf-clearcoat.ts';

export const TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID =
  'terra.viewer.pbr.ior-specular-clearcoat.direct.v1' as const;
export const TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES = 208;
const BASE_BYTES = 160;
const BASE_FLOATS = BASE_BYTES / Float32Array.BYTES_PER_ELEMENT;
const MATERIAL_TAIL = '  iorSpecular: vec4<f32>,\n}';
const NORMAL_MAP_START = '  let normalTexel = textureSample(normalTexture, normalSampler, input.uv).xyz * 2.0 - vec3<f32>(1.0);';
const FINAL_COLOR = '  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));';

export interface TerraViewerIorSpecularClearcoatDocument
  extends GltfIorMaterialDocument, GltfSpecularMaterialDocument, GltfClearcoatMaterialDocument {
  [key: string]: unknown;
  materials?: unknown;
  textures?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface TerraViewerIorSpecularClearcoatMaterial {
  readonly abi: typeof TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID;
  readonly byteLength: typeof TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES;
  /** 160-byte base, F0 RGB+F90 at float 40, legacy IOR/coat factors at 44..51. */
  readonly values: Float32Array;
  readonly specular: GltfIorSpecularMaterialDescriptor;
  readonly clearcoat: ReturnType<typeof resolveGltfClearcoatMaterialDescriptors>['materials'][number];
}

export class TerraViewerIorSpecularClearcoatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraViewerIorSpecularClearcoatError';
  }
}

function asObject(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new TerraViewerIorSpecularClearcoatError(label + ' must be an object');
  }
  return value as Record<string, unknown>;
}

function strings(value: unknown, label: string): string[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new TerraViewerIorSpecularClearcoatError(label + ' must be a non-empty string array when present');
  }
  const result: string[] = [];
  const seen = new Set<string>();
  for (const entry of value) {
    if (typeof entry !== 'string' || entry.length === 0 || seen.has(entry)) {
      throw new TerraViewerIorSpecularClearcoatError(label + ' entries must be unique non-empty strings');
    }
    seen.add(entry);
    result.push(entry);
  }
  return result;
}

function resolverView(
  document: TerraViewerIorSpecularClearcoatDocument,
  allowed: ReadonlySet<string>,
): TerraViewerIorSpecularClearcoatDocument {
  const copy: Record<string, unknown> = { ...document };
  for (const key of ['extensionsUsed', 'extensionsRequired'] as const) {
    const source = document[key];
    if (Array.isArray(source)) {
      const filtered = source.filter((name) => typeof name === 'string' && allowed.has(name));
      if (filtered.length > 0) copy[key] = filtered;
      else delete copy[key];
    }
  }
  if (Array.isArray(document.materials)) {
    copy.materials = document.materials.map((entry) => {
      if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) return entry;
      const source = entry as Record<string, unknown>;
      const rawExtensions = source.extensions;
      if (rawExtensions === undefined || rawExtensions === null ||
          typeof rawExtensions !== 'object' || Array.isArray(rawExtensions)) return entry;
      const filtered = Object.fromEntries(
        Object.entries(rawExtensions as Record<string, unknown>).filter(([name]) => allowed.has(name)),
      );
      const material = { ...source };
      if (Object.keys(filtered).length > 0) material.extensions = filtered;
      else delete material.extensions;
      return material;
    });
  }
  return copy as TerraViewerIorSpecularClearcoatDocument;
}

function validateDeclarations(document: TerraViewerIorSpecularClearcoatDocument): void {
  const allowed = new Set<string>([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT]);
  const used = document.extensionsUsed === undefined
    ? []
    : strings(document.extensionsUsed, 'extensionsUsed');
  const required = document.extensionsRequired === undefined
    ? []
    : strings(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new TerraViewerIorSpecularClearcoatError(
        'extensionsRequired extension "' + name + '" must also be listed in extensionsUsed',
      );
    }
    if (!allowed.has(name)) {
      throw new TerraViewerIorSpecularClearcoatError('unsupported required extension "' + name + '"');
    }
  }
}

function hasTexture(material: Record<string, unknown>): boolean {
  const pbr = material.pbrMetallicRoughness === undefined
    ? {}
    : asObject(material.pbrMetallicRoughness, 'material.pbrMetallicRoughness');
  return pbr.baseColorTexture !== undefined ||
    pbr.metallicRoughnessTexture !== undefined ||
    material.normalTexture !== undefined ||
    material.occlusionTexture !== undefined ||
    material.emissiveTexture !== undefined;
}

/** Resolve all three factor descriptors while keeping each standalone parser's extension contract intact. */
export function resolveTerraViewerIorSpecularClearcoatDescriptors(
  document: TerraViewerIorSpecularClearcoatDocument,
): {
  readonly specular: ReturnType<typeof resolveGltfIorSpecularMaterialDescriptors>;
  readonly clearcoat: ReturnType<typeof resolveGltfClearcoatMaterialDescriptors>;
} {
  asObject(document, 'glTF document');
  validateDeclarations(document);
  const specView = resolverView(document, new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR]));
  const coatView = resolverView(document, new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]));
  try {
    return {
      specular: resolveGltfIorSpecularMaterialDescriptors(specView),
      clearcoat: resolveGltfClearcoatMaterialDescriptors(coatView),
    };
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new TerraViewerIorSpecularClearcoatError(detail);
  }
}

/** Prepare the experimental 208-byte row from an actual combined glTF material document. */
export function prepareTerraViewerIorSpecularClearcoatMaterial(
  document: TerraViewerIorSpecularClearcoatDocument,
  materialIndex: number,
  baseMaterial160: Float32Array,
): TerraViewerIorSpecularClearcoatMaterial {
  if (!(baseMaterial160 instanceof Float32Array) || baseMaterial160.length !== BASE_FLOATS ||
      !baseMaterial160.every(Number.isFinite)) {
    throw new TerraViewerIorSpecularClearcoatError('base material must be a finite 160-byte Float32Array');
  }
  if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 ||
      !Array.isArray(document.materials) || materialIndex >= document.materials.length) {
    throw new TerraViewerIorSpecularClearcoatError('materialIndex must select a source material');
  }
  const source = asObject(document.materials[materialIndex], 'materials[' + materialIndex + ']');
  if (source.alphaMode !== undefined && source.alphaMode !== 'OPAQUE') {
    throw new TerraViewerIorSpecularClearcoatError('combined IOR+specular+clearcoat supports OPAQUE materials only');
  }
  if (source.doubleSided === true) {
    throw new TerraViewerIorSpecularClearcoatError('combined IOR+specular+clearcoat rejects double-sided materials');
  }
  if (hasTexture(source)) {
    throw new TerraViewerIorSpecularClearcoatError('combined factor-only material textures are unsupported');
  }
  const extensions = source.extensions === undefined
    ? {}
    : asObject(source.extensions, 'materials[' + materialIndex + '].extensions');
  const allowed = new Set<string>([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT]);
  const unsupported = Object.keys(extensions).filter((name) => !allowed.has(name));
  if (unsupported.length > 0) {
    throw new TerraViewerIorSpecularClearcoatError('unsupported material extensions: ' + unsupported.join(', '));
  }
  const descriptorSets = resolveTerraViewerIorSpecularClearcoatDescriptors(document);
  const specDescriptor = descriptorSets.specular.materials[materialIndex];
  const coatDescriptor = descriptorSets.clearcoat.materials[materialIndex];
  if (!specDescriptor || !coatDescriptor) {
    throw new TerraViewerIorSpecularClearcoatError('combined extension descriptors are missing');
  }
  const specView = resolverView(document, new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR]));
  const coatView = resolverView(document, new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]));
  const specularRow = prepareTerraGltfIorSpecularMaterial(
    specView as GltfIorSpecularMaterialDocument,
    materialIndex,
    baseMaterial160,
  );
  const clearcoatRow = prepareTerraViewerIorClearcoatMaterial(
    coatView as GltfClearcoatMaterialDocument,
    materialIndex,
    baseMaterial160,
  );
  const values = new Float32Array(TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES / Float32Array.BYTES_PER_ELEMENT);
  values.set(baseMaterial160, 0);
  values.set(specularRow.values.subarray(BASE_FLOATS, BASE_FLOATS + 4), BASE_FLOATS);
  values.set(clearcoatRow.values.subarray(BASE_FLOATS, BASE_FLOATS + 8), BASE_FLOATS + 4);
  return Object.freeze({
    abi: TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID,
    byteLength: TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES,
    values,
    specular: specDescriptor,
    clearcoat: coatDescriptor,
  });
}

/**
 * Layer an already evaluated IOR+specular base result with the clearcoat direct
 * lobe. This intentionally accepts base-layer radiance rather than pretending
 * to be a complete standalone PBR evaluator.
 */
export function evaluateTerraViewerIorSpecularClearcoatLayers(
  baseLayerRadiance: TerraGltfClearcoatInput['baseLayerRadiance'],
  input: Omit<TerraGltfClearcoatInput, 'baseLayerRadiance'>,
): TerraGltfClearcoatResult {
  return evaluateTerraGltfClearcoatDirect({ ...input, baseLayerRadiance });
}

function replaceExactlyOnce(source: string, needle: string, replacement: string, label: string): string {
  if (source.split(needle).length !== 2) {
    throw new TerraViewerIorSpecularClearcoatError('production shader ' + label + ' marker changed');
  }
  return source.replace(needle, replacement);
}

/** Production-compatible direct shader composition for the experimental 208-byte material ABI. */
export function composeTerraViewerIorSpecularClearcoatShader(): string {
  let shader = composeTerraViewerIorSpecularShader();
  shader = replaceExactlyOnce(shader, MATERIAL_TAIL, [
    '  iorSpecular: vec4<f32>,',
    '  iorF0: vec4<f32>,',
    '  clearcoatFactors: vec4<f32>,',
    '}',
  ].join('\n'), '208-byte material ABI');
  shader = replaceExactlyOnce(
    shader,
    NORMAL_MAP_START,
    '  let clearcoatNormal = normal;\n' + NORMAL_MAP_START,
    'independent clearcoat normal',
  );
  shader = replaceExactlyOnce(
    shader,
    FINAL_COLOR,
    `  let clearcoatDistanceRatio = distanceToLight / scene.lightPositionRange.w;
  let clearcoatFadeBase = max(1.0 - clearcoatDistanceRatio * clearcoatDistanceRatio *
    clearcoatDistanceRatio * clearcoatDistanceRatio, 0.0);
  let clearcoatAttenuation = clearcoatFadeBase * clearcoatFadeBase /
    max(distanceToLight * distanceToLight, 1.0e-4);
  let clearcoatIncident = max(scene.lightRadiance.rgb, vec3<f32>(0.0)) * clearcoatAttenuation;
  let layeredRadiance = terraGltfClearcoatDirect(
    linearRadiance,
    emissiveLinear,
    clearcoatIncident,
    material.clearcoatFactors.x,
    1.0,
    material.clearcoatFactors.y,
    1.0,
    clearcoatNormal,
    normalizedView,
    toLight,
  );
  let linearColor = clamp(layeredRadiance, vec3<f32>(0.0), vec3<f32>(65504.0));`,
    'clearcoat energy layering',
  );
  shader = composeTerraGltfClearcoatShader(shader);
  return '// Experimental Terra 208-byte IOR + specular + clearcoat material ABI.\n' + shader;
}

export function assertTerraViewerIorSpecularClearcoatAbi(abi: string, byteLength: number): void {
  if (abi !== TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID ||
      byteLength !== TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES) {
    throw new TerraViewerIorSpecularClearcoatError(
      'experimental combined material requires ' + TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID +
      ' (' + TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES + ' bytes)',
    );
  }
}

export { evaluateTerraGltfIorSpecularWeights };
