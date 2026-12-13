import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import {
  KHR_MATERIALS_CLEARCOAT,
} from '../../gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR } from '../../gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../../gltf/materials/gltf-specular-materials.ts';
import {
  TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES,
  TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID,
  prepareTerraViewerIorSpecularClearcoatMaterial,
  resolveTerraViewerIorSpecularClearcoatDescriptors,
} from '../../viewer/materials/viewer-ior-specular-clearcoat-pbr.ts';
import { prepareTerraViewerIorSpecularMaterial } from '../../viewer/materials/viewer-ior-specular-pbr.ts';
import {
  TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES,
  TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID,
  prepareTerraViewerIorClearcoatMaterial,
} from '../../viewer/materials/viewer-ior-clearcoat-pbr.ts';

export const MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_ROWS = 8192;
export const MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_BYTES = 1024 * 1024;

export type TerraStaticIorSpecularClearcoatVariant =
  | 'baseline-160'
  | 'ior-specular-176'
  | 'ior-clearcoat-192'
  | 'ior-specular-clearcoat-208';

export interface TerraStaticIorSpecularClearcoatPlanContext {
  readonly renderPath: 'direct' | 'ibl' | 'shadow' | 'cluster';
  readonly punctualLightCount: number;
  readonly shadowEnabled: boolean;
  readonly deformed: boolean;
}

export interface TerraStaticIorSpecularClearcoatMaterialRow {
  readonly sourceIndex: number | null;
  readonly variant: TerraStaticIorSpecularClearcoatVariant;
  readonly abi: string;
  readonly byteLength: number;
  readonly values: Float32Array;
}

export interface TerraStaticIorSpecularClearcoatScenePlan {
  readonly state: 'baseline' | 'ready' | 'unsupported';
  readonly reason: string | null;
  readonly rows: readonly TerraStaticIorSpecularClearcoatMaterialRow[];
  readonly rowCounts: Readonly<Record<TerraStaticIorSpecularClearcoatVariant, number>>;
  readonly totalBytes: number;
}

type MaterialDocument = {
  readonly [key: string]: unknown;
  readonly materials?: unknown;
  readonly extensionsUsed?: unknown;
  readonly extensionsRequired?: unknown;
};

function asObject(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new TypeError(label + ' must be an object');
  }
  return value as Record<string, unknown>;
}

function materialArray(document: MaterialDocument): unknown[] {
  if (document.materials === undefined) return [];
  if (!Array.isArray(document.materials)) throw new TypeError('materials must be an array');
  return document.materials;
}

function extensionObject(material: unknown, label: string): Record<string, unknown> {
  const value = asObject(material, label).extensions;
  if (value === undefined) return {};
  return asObject(value, label + '.extensions');
}

function coreTexturePresent(materialValue: unknown): boolean {
  const material = asObject(materialValue, 'material');
  const pbr = material.pbrMetallicRoughness === undefined
    ? {}
    : asObject(material.pbrMetallicRoughness, 'material.pbrMetallicRoughness');
  return pbr.baseColorTexture !== undefined ||
    pbr.metallicRoughnessTexture !== undefined ||
    material.normalTexture !== undefined ||
    material.occlusionTexture !== undefined ||
    material.emissiveTexture !== undefined;
}

function selectedMaterialIndices(parsed: StaticSceneGLB): Set<number | null> {
  const meshes = new Set(parsed.scene.meshInstances.map((instance) => instance.meshIndex));
  const indices = new Set<number | null>();
  for (const primitive of parsed.primitives) {
    if (meshes.has(primitive.meshIndex)) indices.add(primitive.materialIndex ?? null);
  }
  return indices;
}

function selectedVariant(materialValue: unknown): TerraStaticIorSpecularClearcoatVariant {
  const extensions = extensionObject(materialValue, 'material');
  const ior = Object.hasOwn(extensions, KHR_MATERIALS_IOR);
  const specular = Object.hasOwn(extensions, KHR_MATERIALS_SPECULAR);
  const clearcoat = Object.hasOwn(extensions, KHR_MATERIALS_CLEARCOAT);
  if (specular && clearcoat) return 'ior-specular-clearcoat-208';
  if (clearcoat) return 'ior-clearcoat-192';
  if (ior || specular) return 'ior-specular-176';
  return 'baseline-160';
}

function unsupported(reason: string): TerraStaticIorSpecularClearcoatScenePlan {
  return Object.freeze({
    state: 'unsupported',
    reason,
    rows: Object.freeze([]),
    rowCounts: Object.freeze({
      'baseline-160': 0,
      'ior-specular-176': 0,
      'ior-clearcoat-192': 0,
      'ior-specular-clearcoat-208': 0,
    }),
    totalBytes: 0,
  });
}

function makeRow(
  sourceIndex: number | null,
  variant: TerraStaticIorSpecularClearcoatVariant,
  values: Float32Array,
): TerraStaticIorSpecularClearcoatMaterialRow {
  if (!values.every(Number.isFinite)) throw new TypeError('prepared material row contains non-finite Float32 values');
  switch (variant) {
    case 'baseline-160':
      if (values.byteLength !== 160) throw new TypeError('baseline material row must be 160 bytes');
      return Object.freeze({ sourceIndex, variant, abi: 'terra.viewer.pbr.direct.v1', byteLength: 160, values });
    case 'ior-specular-176':
      if (values.byteLength !== 176) throw new TypeError('IOR/specular material row must be 176 bytes');
      return Object.freeze({ sourceIndex, variant, abi: 'terra.viewer.pbr.ior-specular.direct.v1', byteLength: 176, values });
    case 'ior-clearcoat-192':
      if (values.byteLength !== TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES) throw new TypeError('IOR/clearcoat material row must be 192 bytes');
      return Object.freeze({ sourceIndex, variant, abi: TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID, byteLength: 192, values });
    case 'ior-specular-clearcoat-208':
      if (values.byteLength !== TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES) throw new TypeError('triple material row must be 208 bytes');
      return Object.freeze({
        sourceIndex,
        variant,
        abi: TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_ID,
        byteLength: 208,
        values,
      });
  }
}

/**
 * Prepare selected-scene rows for the experimental mixed factor-only material
 * variants. The caller must separately configure matching render pipelines for
 * each ABI. This planner allocates CPU rows only; it does not upload or render.
 */
export function prepareTerraStaticIorSpecularClearcoatScenePlan(
  document: MaterialDocument,
  parsed: StaticSceneGLB,
  baseMaterialRows: ReadonlyMap<number | null, Float32Array>,
  context: TerraStaticIorSpecularClearcoatPlanContext,
): TerraStaticIorSpecularClearcoatScenePlan {
  if (!context || typeof context !== 'object') throw new TypeError('plan context is required');
  const materials = materialArray(document);
  const selected = selectedMaterialIndices(parsed);
  const selectedVariants = new Map<number | null, TerraStaticIorSpecularClearcoatVariant>();
  for (const sourceIndex of selected) {
    if (sourceIndex !== null && (!Number.isSafeInteger(sourceIndex) || sourceIndex < 0 || sourceIndex >= materials.length)) {
      return unsupported('selected primitive references a missing material');
    }
    selectedVariants.set(sourceIndex, sourceIndex === null ? 'baseline-160' : selectedVariant(materials[sourceIndex]));
  }
  const hasExtensionVariant = [...selectedVariants.values()].some((variant) => variant !== 'baseline-160');
  if (!hasExtensionVariant) {
    return Object.freeze({
      state: 'baseline',
      reason: null,
      rows: Object.freeze([]),
      rowCounts: Object.freeze({
        'baseline-160': 0,
        'ior-specular-176': 0,
        'ior-clearcoat-192': 0,
        'ior-specular-clearcoat-208': 0,
      }),
      totalBytes: 0,
    });
  }
  if (context.renderPath !== 'direct') return unsupported('factor-only IOR/specular/clearcoat variants support direct rendering only');
  if (context.punctualLightCount !== 1) return unsupported('factor-only material variants require exactly one punctual light');
  if (context.shadowEnabled) return unsupported('factor-only material shadow composition is unsupported');
  if (context.deformed) return unsupported('factor-only material deformation composition is unsupported');

  if (selected.size > MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_ROWS) {
    return unsupported('selected material row count exceeds the scene-plan limit');
  }
  const rowsBytes = [...selectedVariants.values()].reduce((sum, variant) => {
    const bytes = variant === 'baseline-160' ? 160
      : variant === 'ior-specular-176' ? 176
      : variant === 'ior-clearcoat-192' ? 192
      : TERRA_VIEWER_IOR_SPECULAR_CLEARCOAT_ABI_BYTES;
    return sum + bytes;
  }, 0);
  if (!Number.isSafeInteger(rowsBytes) || rowsBytes > MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_BYTES) {
    return unsupported('selected material rows exceed the scene-plan byte budget');
  }

  // Validate all selected core-material gates and base rows before preparing any
  // extension row, so unsupported scene candidates return no partial row set.
  const extensionsAllowed = new Set<string>([KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR, KHR_MATERIALS_CLEARCOAT]);
  for (const [sourceIndex, variant] of selectedVariants) {
    const materialValue = sourceIndex === null ? undefined : materials[sourceIndex];
    const material = materialValue === undefined ? {} : asObject(materialValue, 'materials[' + sourceIndex + ']');
    const staticMaterial = sourceIndex === null ? undefined : parsed.materials[sourceIndex];
    if ((staticMaterial?.alphaMode ?? 'OPAQUE') !== 'OPAQUE') {
      return unsupported('factor-only IOR/specular/clearcoat variants require OPAQUE selected materials');
    }
    if (staticMaterial?.doubleSided === true) {
      return unsupported('factor-only IOR/specular/clearcoat variants reject double-sided materials');
    }
    if (materialValue !== undefined && coreTexturePresent(materialValue)) {
      return unsupported('factor-only IOR/specular/clearcoat variants reject core material textures');
    }
    const extensionNames = Object.keys(extensionObject(material, 'material'));
    if (extensionNames.some((name) => !extensionsAllowed.has(name))) {
      return unsupported('selected material has an unsupported material extension');
    }
    const row = baseMaterialRows.get(sourceIndex);
    if (!(row instanceof Float32Array) || row.byteLength !== 160 || !row.every(Number.isFinite)) {
      return unsupported('missing or invalid finite 160-byte base material row for selected material ' + String(sourceIndex));
    }
    if (variant === 'ior-specular-clearcoat-208' &&
        (!Object.hasOwn(extensionObject(material, 'material'), KHR_MATERIALS_SPECULAR) ||
         !Object.hasOwn(extensionObject(material, 'material'), KHR_MATERIALS_CLEARCOAT))) {
      return unsupported('208-byte route requires both specular and clearcoat extension payloads');
    }
  }

  const descriptorSets = resolveTerraViewerIorSpecularClearcoatDescriptors(document);
  const rowCounts: Record<TerraStaticIorSpecularClearcoatVariant, number> = {
    'baseline-160': 0,
    'ior-specular-176': 0,
    'ior-clearcoat-192': 0,
    'ior-specular-clearcoat-208': 0,
  };
  const rows: TerraStaticIorSpecularClearcoatMaterialRow[] = [];
  try {
    for (const [sourceIndex, variant] of selectedVariants) {
      const base = baseMaterialRows.get(sourceIndex)!;
      let values: Float32Array;
      if (variant === 'baseline-160') {
        values = new Float32Array(base);
      } else if (variant === 'ior-specular-176') {
        if (sourceIndex === null) return unsupported('default material cannot use an IOR/specular extension route');
        const descriptor = descriptorSets.specular.materials[sourceIndex];
        if (!descriptor) return unsupported('missing IOR/specular descriptor for selected material');
        if (descriptor.ior.specularGlossinessCompatibility) {
          return unsupported('IOR=0 specular-glossiness compatibility mode is unsupported');
        }
        values = prepareTerraViewerIorSpecularMaterial(base, descriptor);
      } else if (variant === 'ior-clearcoat-192') {
        if (sourceIndex === null) return unsupported('default material cannot use an IOR/clearcoat extension route');
        const material = prepareTerraViewerIorClearcoatMaterial(document as never, sourceIndex, base);
        if (material.ior.specularGlossinessCompatibility) {
          return unsupported('IOR=0 specular-glossiness compatibility mode is unsupported');
        }
        values = material.values;
      } else {
        if (sourceIndex === null) return unsupported('default material cannot use the triple extension route');
        const material = prepareTerraViewerIorSpecularClearcoatMaterial(document, sourceIndex, base);
        if (material.specular.ior.specularGlossinessCompatibility) {
          return unsupported('IOR=0 specular-glossiness compatibility mode is unsupported');
        }
        values = material.values;
      }
      rows.push(makeRow(sourceIndex, variant, values));
      rowCounts[variant] += 1;
    }
  } catch (error) {
    return unsupported(error instanceof Error ? error.message : String(error));
  }

  const totalBytes = rows.reduce((sum, row) => sum + row.byteLength, 0);
  if (!Number.isSafeInteger(totalBytes) || totalBytes !== rowsBytes || totalBytes > MAX_TERRA_STATIC_IOR_SPECULAR_CLEARCOAT_PLAN_BYTES) {
    return unsupported('material row byte accounting failed');
  }
  return Object.freeze({
    state: 'ready',
    reason: null,
    rows: Object.freeze(rows),
    rowCounts: Object.freeze(rowCounts),
    totalBytes,
  });
}
