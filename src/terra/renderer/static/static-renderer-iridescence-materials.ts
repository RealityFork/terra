import {
  resolveGltfIridescenceMaterialDescriptors,
  type GltfIridescenceMaterialDescriptor,
  type GltfMaterialDocument,
  type GltfTextureInfoDescriptor,
} from '../../gltf/materials/gltf-materials.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';

export { KHR_MATERIALS_IRIDESCENCE } from '../../gltf/materials/gltf-materials.ts';

export const TERRA_STATIC_RENDERER_IRIDESCENCE_MATERIAL_BYTES = 80;

export interface StaticRendererIridescenceMaterial {
  /** Factor, film IOR, thickness endpoints in nm, then affine rows for both slots. */
  readonly values: Float32Array;
  /** Red channel sampled as linear intensity. */
  readonly factorTextureIndex: number | null;
  /** Green channel sampled as linear thickness interpolation weight. */
  readonly thicknessTextureIndex: number | null;
}

function writeUvRows(values: Float32Array, start: number, texture: GltfTextureInfoDescriptor | null): void {
  const transform = texture?.textureTransform;
  if (!transform) {
    values.set([1, 0, 0, 0, 0, 1, 0, 0], start);
    return;
  }
  const [ox, oy] = transform.offset;
  const [sx, sy] = transform.scale;
  const cosine = Math.cos(transform.rotation);
  const sine = Math.sin(transform.rotation);
  values.set([
    cosine * sx, -sine * sy, ox, 0,
    sine * sx, cosine * sy, oy, 0,
  ], start);
}

function packMaterial(descriptor: GltfIridescenceMaterialDescriptor): StaticRendererIridescenceMaterial {
  const { factor, ior, thicknessMinimum, thicknessMaximum, factorTexture, thicknessTexture } = descriptor;
  const values = new Float32Array(TERRA_STATIC_RENDERER_IRIDESCENCE_MATERIAL_BYTES / Float32Array.BYTES_PER_ELEMENT);
  values.set([factor, ior, thicknessMinimum, thicknessMaximum]);
  writeUvRows(values, 4, factorTexture);
  writeUvRows(values, 12, thicknessTexture);
  return {
    values,
    factorTextureIndex: factorTexture?.index ?? null,
    thicknessTextureIndex: thicknessTexture?.index ?? null,
  };
}

export function prepareStaticRendererIridescenceMaterials(
  scene: StaticSceneGLB,
  document: GltfMaterialDocument,
): ReadonlyMap<number, StaticRendererIridescenceMaterial> {
  let descriptors: ReturnType<typeof resolveGltfIridescenceMaterialDescriptors>;
  try {
    descriptors = resolveGltfIridescenceMaterialDescriptors(document);
  } catch (error) {
    throw new TerraStaticGlbRendererError(error instanceof Error ? error.message : String(error), { cause: error });
  }
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const materials = new Map<number, StaticRendererIridescenceMaterial>();
  for (const primitive of scene.primitives) {
    const { meshIndex, materialIndex } = primitive;
    if (!selectedMeshes.has(meshIndex) || materialIndex === undefined) continue;
    const descriptor = descriptors.get(materialIndex);
    if (!descriptor) continue;

    const material = scene.materials[materialIndex];
    if (!material || material.alphaMode !== 'OPAQUE' || material.doubleSided) {
      throw new TerraStaticGlbRendererError(`materials[${materialIndex}] iridescence requires a single-sided OPAQUE material`);
    }
    if ((descriptor.factorTexture || descriptor.thicknessTexture) && !primitive.attributes.TEXCOORD_0) {
      throw new TerraStaticGlbRendererError(`mesh ${meshIndex} / primitive ${primitive.primitiveIndex} needs TEXCOORD_0 for iridescence textures`);
    }
    if (!materials.has(materialIndex)) materials.set(materialIndex, packMaterial(descriptor));
  }
  return materials;
}
