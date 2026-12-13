import { KHR_MATERIALS_CLEARCOAT } from '../../gltf/materials/gltf-clearcoat-materials.ts';
import {
  packTerraGltfClearcoatTextureUniformTail,
  TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES,
  TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_FLOATS,
} from '../../gltf/materials/gltf-clearcoat-texture-pbr.ts';
import { gltfDielectricF0FromIor, KHR_MATERIALS_IOR } from '../../gltf/materials/gltf-ior-materials.ts';
import {
  GLTF_LAYERED_MATERIAL_EXTENSIONS,
  validateGltfLayeredMaterialExtensions,
  type GltfMaterialDocument,
} from '../../gltf/materials/gltf-materials.ts';
import { KHR_MATERIALS_SHEEN } from '../../gltf/materials/gltf-sheen-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../../gltf/materials/gltf-specular-materials.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { prepareStaticRendererSheenMaterials, type StaticRendererSheenMaterial } from './static-renderer-sheen-materials.ts';
import { prepareTexturedIorClearcoatMaterials, type TexturedIorClearcoatMaterial } from './static-renderer-textured-clearcoat.ts';
import { prepareTexturedIorSpecularMaterials, type TexturedIorSpecularMaterial } from './static-renderer-textured-specular.ts';

const CLEARCOAT_OFFSET = 24;
const SHEEN_OFFSET = CLEARCOAT_OFFSET + TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_FLOATS;
const LAYERED_MATERIAL_FLOATS = SHEEN_OFFSET + 4;

/** 96 bytes of specular and IOR, 112 bytes of clearcoat, and 16 bytes of sheen. */
export const TERRA_STATIC_RENDERER_LAYERED_MATERIAL_BYTES = LAYERED_MATERIAL_FLOATS * Float32Array.BYTES_PER_ELEMENT;

export interface StaticRendererLayeredMaterials {
  readonly materials: ReadonlyMap<number, Float32Array>;
  readonly clearcoatMaterials: ReadonlyMap<number, TexturedIorClearcoatMaterial>;
  readonly specularMaterials: ReadonlyMap<number, TexturedIorSpecularMaterial>;
  readonly sheenMaterials: ReadonlyMap<number, StaticRendererSheenMaterial>;
}

export function createDefaultStaticRendererLayeredMaterialValues(): Float32Array {
  const values = new Float32Array(LAYERED_MATERIAL_FLOATS);
  values.set([1, 1, 1, 1, gltfDielectricF0FromIor(1.5)]);
  const identityUvRows = [1, 0, 0, 0, 0, 1, 0, 0];
  values.set(identityUvRows, 8);
  values.set(identityUvRows, 16);
  values.set(packTerraGltfClearcoatTextureUniformTail({
    sourceIndex: null,
    clearcoatFactor: 0,
    clearcoatRoughnessFactor: 0,
    clearcoatNormalScale: 1,
    textures: { clearcoat: null, roughness: null, normal: null },
    abiBytes: TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES,
  }), CLEARCOAT_OFFSET);
  return values;
}

/** Give each standalone row packer its own layer while preserving source indices. */
function projectLayerMaterialDocument(
  document: GltfMaterialDocument,
  keep: readonly string[],
): GltfMaterialDocument {
  if (!Array.isArray(document.materials)) return document;
  const materials = document.materials.map((material: { extensions?: Record<string, unknown> }) => {
    if (material.extensions === undefined) return material;
    const extensions = Object.fromEntries(Object.entries(material.extensions).filter(([name]) =>
      !GLTF_LAYERED_MATERIAL_EXTENSIONS.has(name) || keep.includes(name)));
    return { ...material, extensions };
  });
  return { ...document, materials };
}

export function prepareStaticRendererLayeredMaterials(
  scene: StaticSceneGLB,
  document: GltfMaterialDocument,
): StaticRendererLayeredMaterials {
  try {
    validateGltfLayeredMaterialExtensions(document);
  } catch (error) {
    throw new TerraStaticGlbRendererError(error instanceof Error ? error.message : String(error), { cause: error });
  }
  const specularMaterials = prepareTexturedIorSpecularMaterials(
    scene, projectLayerMaterialDocument(document, [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR]),
  );
  const clearcoatMaterials = prepareTexturedIorClearcoatMaterials(
    scene, projectLayerMaterialDocument(document, [KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]),
    { preferIorSpecularForIorOnly: true },
  );
  const sheenMaterials = prepareStaticRendererSheenMaterials(
    scene, projectLayerMaterialDocument(document, [KHR_MATERIALS_SHEEN]),
  );

  const selected = new Set([...specularMaterials.keys(), ...clearcoatMaterials.keys(), ...sheenMaterials.keys()]);
  const materials = new Map<number, Float32Array>();
  for (const index of selected) {
    const values = createDefaultStaticRendererLayeredMaterialValues();
    const specular = specularMaterials.get(index);
    const clearcoat = clearcoatMaterials.get(index);
    const sheen = sheenMaterials.get(index);
    if (specular) values.set(specular.values);
    if (clearcoat) values.set(clearcoat.values.subarray(4), CLEARCOAT_OFFSET);
    if (sheen) values.set(sheen.values, SHEEN_OFFSET);
    materials.set(index, values);
  }
  return { materials, clearcoatMaterials, specularMaterials, sheenMaterials };
}
