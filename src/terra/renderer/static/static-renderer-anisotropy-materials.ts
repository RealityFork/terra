import {
  resolveGltfAnisotropyMaterialDescriptors,
  type GltfAnisotropyMaterialDescriptor,
  type GltfMaterialDocument,
} from '../../gltf/materials/gltf-materials.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';

export { KHR_MATERIALS_ANISOTROPY } from '../../gltf/materials/gltf-materials.ts';

export const TERRA_STATIC_RENDERER_ANISOTROPY_MATERIAL_BYTES = 48;

export interface StaticRendererAnisotropyMaterial {
  /** Strength, cosine/sine of rotation, map flag, and two affine UV rows. */
  readonly values: Float32Array;
  /** Linear RGB direction and strength data. */
  readonly textureIndex: number | null;
}

function validateAnisotropyTangentFrame(primitive: StaticPrimitive, label: string): void {
  const count = primitive.positions.length / 3;
  const { NORMAL: normal, TANGENT: tangent } = primitive.attributes;
  if (!primitive.normals || !normal || normal.componentType !== 5126 || normal.normalized ||
      normal.componentsPerElement !== 3 || normal.count !== count || primitive.normals.length !== count * 3 ||
      !tangent || tangent.componentType !== 5126 || tangent.normalized || tangent.componentsPerElement !== 4 ||
      tangent.count !== count || tangent.values.length !== count * 4) {
    throw new TerraStaticGlbRendererError(`${label} needs authored FLOAT VEC3 NORMAL and FLOAT VEC4 TANGENT for anisotropy`);
  }
  for (let vertex = 0; vertex < count; vertex += 1) {
    const normalOffset = vertex * 3;
    const tangentOffset = vertex * 4;
    const nx = primitive.normals[normalOffset]!;
    const ny = primitive.normals[normalOffset + 1]!;
    const nz = primitive.normals[normalOffset + 2]!;
    const tx = tangent.values[tangentOffset]!;
    const ty = tangent.values[tangentOffset + 1]!;
    const tz = tangent.values[tangentOffset + 2]!;
    const handedness = tangent.values[tangentOffset + 3]!;
    const normalLength = Math.hypot(nx, ny, nz);
    const tangentLength = Math.hypot(tx, ty, tz);
    const cosine = (nx * tx + ny * ty + nz * tz) / (normalLength * tangentLength);
    if (!Number.isFinite(cosine) || normalLength < 1e-8 || Math.abs(tangentLength - 1) > 0.05 ||
        Math.abs(cosine) > 0.05 || Math.abs(handedness) !== 1) {
      throw new TerraStaticGlbRendererError(`${label} has an invalid anisotropy tangent frame at vertex ${vertex}`);
    }
  }
  for (let triangle = 0; triangle < primitive.indices.length; triangle += 3) {
    const handedness = tangent.values[primitive.indices[triangle]! * 4 + 3];
    if (tangent.values[primitive.indices[triangle + 1]! * 4 + 3] !== handedness ||
        tangent.values[primitive.indices[triangle + 2]! * 4 + 3] !== handedness) {
      throw new TerraStaticGlbRendererError(`${label} has inconsistent anisotropy tangent handedness within triangle ${triangle / 3}`);
    }
  }
}

function packMaterial(descriptor: GltfAnisotropyMaterialDescriptor): StaticRendererAnisotropyMaterial {
  const { strength, rotation, texture } = descriptor;
  const values = new Float32Array([
    strength, Math.cos(rotation), Math.sin(rotation), texture ? 1 : 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
  ]);
  const transform = texture?.textureTransform;
  if (transform) {
    const [ox, oy] = transform.offset;
    const [sx, sy] = transform.scale;
    const cosine = Math.cos(transform.rotation);
    const sine = Math.sin(transform.rotation);
    values.set([
      cosine * sx, -sine * sy, ox, 0,
      sine * sx, cosine * sy, oy, 0,
    ], 4);
  }
  return { values, textureIndex: texture?.index ?? null };
}

export function prepareStaticRendererAnisotropyMaterials(
  scene: StaticSceneGLB,
  document: GltfMaterialDocument,
): ReadonlyMap<number, StaticRendererAnisotropyMaterial> {
  let descriptors: ReturnType<typeof resolveGltfAnisotropyMaterialDescriptors>;
  try {
    descriptors = resolveGltfAnisotropyMaterialDescriptors(document);
  } catch (error) {
    throw new TerraStaticGlbRendererError(error instanceof Error ? error.message : String(error), { cause: error });
  }
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const materials = new Map<number, StaticRendererAnisotropyMaterial>();
  for (const primitive of scene.primitives) {
    const { meshIndex, materialIndex } = primitive;
    if (!selectedMeshes.has(meshIndex) || materialIndex === undefined) continue;
    const descriptor = descriptors.get(materialIndex);
    if (!descriptor) continue;

    const material = scene.materials[materialIndex];
    if (!material || material.alphaMode !== 'OPAQUE' || material.doubleSided) {
      throw new TerraStaticGlbRendererError(`materials[${materialIndex}] anisotropy requires a single-sided OPAQUE material`);
    }
    const label = `mesh ${meshIndex} / primitive ${primitive.primitiveIndex}`;
    if (descriptor.texture && !primitive.attributes.TEXCOORD_0) {
      throw new TerraStaticGlbRendererError(`${label} needs TEXCOORD_0 for its anisotropy texture`);
    }
    validateAnisotropyTangentFrame(primitive, label);
    if (!materials.has(materialIndex)) materials.set(materialIndex, packMaterial(descriptor));
  }
  return materials;
}
