import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import {
  KHR_MATERIALS_CLEARCOAT,
  resolveGltfClearcoatMaterialDescriptors,
  type GltfClearcoatMaterialDocument,
} from '../../gltf/materials/gltf-clearcoat-materials.ts';
import {
  KHR_MATERIALS_IOR,
  resolveGltfIorMaterialDescriptors,
  type GltfIorMaterialDocument,
} from '../../gltf/materials/gltf-ior-materials.ts';
import {
  assertTerraViewerIorClearcoatContext,
  prepareTerraViewerIorClearcoatMaterial,
  type TerraViewerIorClearcoatContext,
  type TerraViewerIorClearcoatMaterial,
} from '../../viewer/materials/viewer-ior-clearcoat-pbr.ts';

export type TerraStaticRendererIorClearcoatPlanState = 'baseline' | 'ready' | 'unsupported';

export interface TerraStaticRendererIorClearcoatPlanContext {
  readonly renderPath: TerraViewerIorClearcoatContext['renderPath'];
  readonly lightingPath: TerraViewerIorClearcoatContext['lightingPath'];
  readonly punctualLightCount: number;
  readonly shadowPath: TerraViewerIorClearcoatContext['shadowPath'];
  readonly deformed: boolean;
}

type TerraStaticRendererIorClearcoatPlanMaterial = Omit<TerraViewerIorClearcoatMaterial, 'clearcoat'> & {
  readonly clearcoat:
    | ReturnType<typeof resolveGltfClearcoatMaterialDescriptors>['materials'][number]
    | ReturnType<typeof resolveGltfClearcoatMaterialDescriptors>['defaultMaterial'];
};

export interface TerraStaticRendererIorClearcoatMaterialRow {
  readonly sourceIndex: number | null;
  readonly material: TerraStaticRendererIorClearcoatPlanMaterial;
}

export interface TerraStaticRendererIorClearcoatScenePlan {
  readonly state: TerraStaticRendererIorClearcoatPlanState;
  readonly reason: string | null;
  /** 192-byte rows for every used material only when state is ready. */
  readonly rows: readonly TerraStaticRendererIorClearcoatMaterialRow[];
}

type MaterialDocument = GltfClearcoatMaterialDocument & GltfIorMaterialDocument & {
  readonly materials?: unknown;
};

function jsonObject(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function asMaterialArray(document: MaterialDocument): unknown[] {
  return Array.isArray(document.materials) ? document.materials : [];
}

function selectedMaterialIndices(scene: StaticSceneGLB['scene'], primitives: StaticSceneGLB['primitives']): Set<number | null> {
  const selectedMeshes = new Set(scene.meshInstances.map((instance) => instance.meshIndex));
  const used = new Set<number | null>();
  for (const primitive of primitives) {
    if (selectedMeshes.has(primitive.meshIndex)) used.add(primitive.materialIndex ?? null);
  }
  return used;
}

function hasIorOrClearcoat(raw: unknown): boolean {
  const extensions = jsonObject(jsonObject(raw).extensions);
  return Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_IOR) ||
    Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_CLEARCOAT);
}

function hasCoreTextureInfo(raw: unknown): boolean {
  const material = jsonObject(raw);
  const pbr = jsonObject(material.pbrMetallicRoughness);
  return pbr.baseColorTexture !== undefined ||
    pbr.metallicRoughnessTexture !== undefined ||
    material.normalTexture !== undefined ||
    material.occlusionTexture !== undefined ||
    material.emissiveTexture !== undefined;
}

function hasOtherMaterialExtension(raw: unknown): boolean {
  const extensions = jsonObject(jsonObject(raw).extensions);
  return Object.keys(extensions).some((name) =>
    name !== KHR_MATERIALS_IOR && name !== KHR_MATERIALS_CLEARCOAT);
}

function unsupported(reason: string): TerraStaticRendererIorClearcoatScenePlan {
  return Object.freeze({ state: 'unsupported', reason, rows: Object.freeze([]) });
}

function defaultRow(
  baseMaterial: Float32Array,
  ior: ReturnType<typeof resolveGltfIorMaterialDescriptors>['defaultMaterial'],
  clearcoat: ReturnType<typeof resolveGltfClearcoatMaterialDescriptors>['defaultMaterial'],
): TerraStaticRendererIorClearcoatMaterialRow {
  if (!(baseMaterial instanceof Float32Array) || baseMaterial.length !== 40 ||
      !baseMaterial.every(Number.isFinite)) {
    throw new TypeError('default base material must be a finite 160-byte Float32Array');
  }
  const values = new Float32Array(48);
  values.set(baseMaterial, 0);
  values[40] = ior.dielectricF0;
  values[41] = ior.specularGlossinessCompatibility ? 1 : 0;
  values[44] = Math.fround(clearcoat.clearcoatFactor);
  values[45] = Math.fround(clearcoat.clearcoatRoughnessFactor);
  return Object.freeze({
    sourceIndex: null,
    material: Object.freeze({
      abi: 'terra.viewer.pbr.ior-clearcoat.direct.v1',
      byteLength: 192,
      values,
      ior,
      clearcoat,
    }),
  });
}

/**
 * Build the selected-scene material rows for the strict 192-byte IOR+clearcoat
 * direct-PBR variant. It returns baseline when no selected material uses either
 * extension, and unsupported when an active material would lose other glTF
 * semantics. Malformed extension documents still throw from the strict parser.
 */
export function prepareTerraStaticRendererIorClearcoatScenePlan(
  document: MaterialDocument,
  parsed: StaticSceneGLB,
  baseMaterialRows: ReadonlyMap<number | null, Float32Array>,
  context: TerraStaticRendererIorClearcoatPlanContext,
): TerraStaticRendererIorClearcoatScenePlan {
  const iorDescriptors = resolveGltfIorMaterialDescriptors(document);
  const clearcoatDescriptors = resolveGltfClearcoatMaterialDescriptors(document);
  const materials = asMaterialArray(document);
  const used = selectedMaterialIndices(parsed.scene, parsed.primitives);
  const selectedExtended = [...used].filter((index) =>
    index !== null && index >= 0 && hasIorOrClearcoat(materials[index]));
  if (selectedExtended.length === 0) {
    return Object.freeze({ state: 'baseline', reason: null, rows: Object.freeze([]) });
  }

  const rows: TerraStaticRendererIorClearcoatMaterialRow[] = [];
  for (const sourceIndex of used) {
    const raw = sourceIndex === null ? undefined : materials[sourceIndex];
    const staticMaterial = sourceIndex === null ? undefined : parsed.materials[sourceIndex];
    const alphaMode = staticMaterial?.alphaMode ?? 'OPAQUE';
    const doubleSided = staticMaterial?.doubleSided ?? false;
    if (alphaMode !== 'OPAQUE') return unsupported('IOR+clearcoat renderer requires OPAQUE materials');
    if (doubleSided) return unsupported('IOR+clearcoat renderer does not support double-sided materials');
    if (hasCoreTextureInfo(raw)) return unsupported('IOR+clearcoat factor-only path does not support material textures');
    if (hasOtherMaterialExtension(raw)) return unsupported('IOR+clearcoat material cannot combine with other material extensions');

    try {
      const materialContext: TerraViewerIorClearcoatContext = {
        alphaMode,
        renderPath: context.renderPath,
        lightingPath: context.lightingPath,
        punctualLightCount: context.punctualLightCount,
        shadowPath: context.shadowPath,
        deformed: context.deformed,
        baseMaterialAbi: 'viewer-pbr-160',
        hasOtherMaterialExtension: false,
        texturePath: 'none',
      };
      // This is a scene-wide pipeline gate, so every used material must satisfy
      // the same render context once any selected material requests the variant.
      assertTerraViewerIorClearcoatContext(materialContext);

      const baseMaterial = baseMaterialRows.get(sourceIndex);
      if (!baseMaterial) return unsupported('Missing 160-byte base material row for selected material ' + String(sourceIndex));
      if (sourceIndex === null) {
        rows.push(defaultRow(baseMaterial, iorDescriptors.defaultMaterial, clearcoatDescriptors.defaultMaterial));
      } else {
        const prepared = prepareTerraViewerIorClearcoatMaterial(document, sourceIndex, baseMaterial);
        if (prepared.ior.specularGlossinessCompatibility) {
          return unsupported('IOR=0 specular-glossiness compatibility mode is unsupported by the combined shader');
        }
        rows.push(Object.freeze({ sourceIndex, material: prepared }));
      }
    } catch (error) {
      return unsupported(error instanceof Error ? error.message : String(error));
    }
  }

  return Object.freeze({ state: 'ready', reason: null, rows: Object.freeze(rows) });
}

/**
 * Small candidate/active-plan seam for renderer setup. Unsupported candidates
 * never replace the active plan; GPU resources remain owned by the renderer.
 */
export class TerraStaticRendererIorClearcoatPlanLifecycle {
  private current: TerraStaticRendererIorClearcoatScenePlan | undefined;

  get activePlan(): TerraStaticRendererIorClearcoatScenePlan | null {
    return this.current ?? null;
  }

  commit(candidate: TerraStaticRendererIorClearcoatScenePlan): boolean {
    if (candidate.state === 'unsupported') return false;
    this.current = candidate;
    return true;
  }

  clear(): void {
    this.current = undefined;
  }
}

