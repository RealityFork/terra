import { KHR_MATERIALS_CLEARCOAT } from '../../gltf/materials/gltf-clearcoat-materials.ts';
import { packTerraGltfClearcoatTextureUniformTail } from '../../gltf/materials/gltf-clearcoat-texture-pbr.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../../gltf/materials/gltf-emissive-strength.ts';
import type { GltfMaterialImageResolution } from '../../gltf/gltf-images.ts';
import { KHR_MATERIALS_IOR } from '../../gltf/materials/gltf-ior-materials.ts';
import { resolveGltfTexturedIorClearcoatDescriptors, type GltfMaterialDocument } from '../../gltf/materials/gltf-materials.ts';
import { planGltfLinearTexture, uploadGltfLinearTexture } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import { KHR_MATERIALS_SPECULAR } from '../../gltf/materials/gltf-specular-materials.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { KHR_TEXTURE_TRANSFORM } from '../../gltf/materials/gltf-texture-transform.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { TerraTexture } from '../../materials/texture.ts';

export interface TexturedIorClearcoatMaterial {
  readonly materialIndex: number;
  /** 16 bytes of IOR data followed by the 112-byte clearcoat tail. */
  readonly values: Float32Array;
  readonly clearcoatTextureIndex: number | null;
  readonly clearcoatRoughnessTextureIndex: number | null;
  readonly clearcoatNormalTextureIndex: number | null;
}

interface TexturedIorClearcoatPreparationOptions {
  readonly preferIorSpecularForIorOnly?: boolean;
  readonly tripleHandled?: boolean;
}

function record(value: unknown): Readonly<Record<string, unknown>> | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Readonly<Record<string, unknown>>
    : undefined;
}

export function prepareTexturedIorClearcoatMaterials(
  scene: StaticSceneGLB,
  document: GltfMaterialDocument,
  options: TexturedIorClearcoatPreparationOptions = {},
): ReadonlyMap<number, TexturedIorClearcoatMaterial> {
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const rawMaterials = Array.isArray(document.materials) ? document.materials : [];
  const result = new Map<number, TexturedIorClearcoatMaterial>();
  let descriptors: ReturnType<typeof resolveGltfTexturedIorClearcoatDescriptors> | undefined;

  for (const primitive of scene.primitives) {
    const { meshIndex, materialIndex } = primitive;
    if (!selectedMeshes.has(meshIndex) || materialIndex === undefined) continue;
    const material = scene.materials[materialIndex];
    const extensions = record(record(rawMaterials[materialIndex])?.extensions);
    if (!extensions) continue;
    const hasIor = Object.hasOwn(extensions, KHR_MATERIALS_IOR);
    const hasClearcoat = Object.hasOwn(extensions, KHR_MATERIALS_CLEARCOAT);
    const hasSpecular = Object.hasOwn(extensions, KHR_MATERIALS_SPECULAR);
    if (hasSpecular && hasClearcoat) {
      if (options.tripleHandled) continue;
      throw new TerraStaticGlbRendererError('same-material IOR+specular+clearcoat requires the explicit factor-only combined capability');
    }
    if (!hasClearcoat && (!hasIor || hasSpecular || options.preferIorSpecularForIorOnly || material?.transmission)) continue;
    if (!material) throw new TerraStaticGlbRendererError('IOR+clearcoat material is missing from parsed scene');
    if (material.alphaMode !== 'OPAQUE' || material.doubleSided) {
      throw new TerraStaticGlbRendererError('textured IOR+clearcoat requires single-sided OPAQUE materials');
    }
    const unsupported = Object.keys(extensions).filter((name) =>
      name !== KHR_MATERIALS_IOR && name !== KHR_MATERIALS_CLEARCOAT && name !== KHR_MATERIALS_EMISSIVE_STRENGTH);
    if (unsupported.length > 0) {
      throw new TerraStaticGlbRendererError('textured IOR+clearcoat has unsupported material extensions: ' + unsupported.join(', '));
    }
    let row = result.get(materialIndex);
    if (!row) {
      for (const info of Object.values(material.textureInfos ?? {})) {
        if (!info) continue;
        const transform = record(record(info.extensions)?.[KHR_TEXTURE_TRANSFORM]);
        if ((transform?.texCoord ?? info.texCoord ?? 0) !== 0) {
          throw new TerraStaticGlbRendererError('textured IOR+clearcoat supports only TEXCOORD_0 material textures');
        }
      }
      try {
        descriptors ??= resolveGltfTexturedIorClearcoatDescriptors(document);
        const indexOfRefraction = descriptors.ior[materialIndex];
        const coat = descriptors.clearcoat[materialIndex];
        if (!indexOfRefraction || !coat) throw new Error('missing glTF IOR or clearcoat descriptor');
        if (indexOfRefraction.specularGlossinessCompatibility) {
          throw new Error('IOR=0 specular-glossiness compatibility mode is unsupported by textured IOR+clearcoat');
        }
        const values = new Float32Array(32);
        values[0] = indexOfRefraction.dielectricF0;
        values.set(packTerraGltfClearcoatTextureUniformTail(coat), 4);
        row = {
          materialIndex,
          values,
          clearcoatTextureIndex: coat.textures.clearcoat?.textureIndex ?? null,
          clearcoatRoughnessTextureIndex: coat.textures.roughness?.textureIndex ?? null,
          clearcoatNormalTextureIndex: coat.textures.normal?.textureIndex ?? null,
        };
        result.set(materialIndex, row);
      } catch (error) {
        throw new TerraStaticGlbRendererError(error instanceof Error ? error.message : String(error), { cause: error });
      }
    }
    if ((row.clearcoatTextureIndex !== null || row.clearcoatRoughnessTextureIndex !== null ||
        row.clearcoatNormalTextureIndex !== null) && !primitive.attributes.TEXCOORD_0) {
      throw new TerraStaticGlbRendererError('clearcoat textures require TEXCOORD_0 on every selected primitive using the material');
    }
  }
  return result;
}

function clearcoatTexturePlans(
  materials: ReadonlyMap<number, TexturedIorClearcoatMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  maxDimension?: number,
  textureFeatures?: Pick<GPUSupportedFeatures, 'has'>,
) {
  const indices = new Set<number>();
  for (const material of materials.values()) {
    if (material.clearcoatTextureIndex !== null) indices.add(material.clearcoatTextureIndex);
    if (material.clearcoatRoughnessTextureIndex !== null) indices.add(material.clearcoatRoughnessTextureIndex);
    if (material.clearcoatNormalTextureIndex !== null) indices.add(material.clearcoatNormalTextureIndex);
  }
  const plans = [...indices].map((index) => planGltfLinearTexture(resolution, index, maxDimension, textureFeatures));
  const byteSize = plans.reduce((total, plan) => total + plan.byteSize, 0);
  if (!Number.isSafeInteger(byteSize) || byteSize > maxTextureBytes) {
    throw new TerraStaticGlbRendererError('clearcoat textures exceed the scene texture budget');
  }
  return { plans, byteSize };
}

export function estimateTexturedIorClearcoatTextures(
  materials: ReadonlyMap<number, TexturedIorClearcoatMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  textureFeatures?: Pick<GPUSupportedFeatures, 'has'>,
): number {
  return clearcoatTexturePlans(materials, resolution, maxTextureBytes, undefined, textureFeatures).byteSize;
}

export async function uploadTexturedIorClearcoatTextures(
  device: GPUDevice,
  materials: ReadonlyMap<number, TexturedIorClearcoatMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  assertReady: () => void,
): Promise<ReadonlyMap<number, TerraTexture>> {
  const { plans } = clearcoatTexturePlans(materials, resolution, maxTextureBytes, device.limits.maxTextureDimension2D, device.features);
  const textures = new Map<number, TerraTexture>();
  try {
    for (const { index, source } of plans) {
      assertReady();
      textures.set(index, await uploadGltfLinearTexture(device, source));
    }
    assertReady();
    return textures;
  } catch (error) {
    for (const texture of textures.values()) texture.destroy();
    throw error;
  }
}
