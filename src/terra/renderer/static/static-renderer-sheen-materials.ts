import type { GltfMaterialImageResolution } from '../../gltf/gltf-images.ts';
import { resolveGltfStaticSheenDescriptors, type GltfMaterialDocument } from '../../gltf/materials/gltf-materials.ts';
import { planGltfLinearTexture, uploadGltfLinearTexture } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import { prepareGltfSheenGpuMaterialInputs } from '../../gltf/materials/gltf-sheen-gpu-input.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { KHR_TEXTURE_TRANSFORM } from '../../gltf/materials/gltf-texture-transform.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { TerraTexture } from '../../materials/texture.ts';

export interface StaticRendererSheenMaterial {
  /** 16 bytes containing linear sheen RGB and roughness. */
  readonly values: Float32Array;
  readonly colorTextureIndex: number | null;
  readonly roughnessTextureIndex: number | null;
}

export function prepareStaticRendererSheenMaterials(
  scene: StaticSceneGLB,
  document: GltfMaterialDocument,
): ReadonlyMap<number, StaticRendererSheenMaterial> {
  try {
    const descriptors = resolveGltfStaticSheenDescriptors(document);
    const rows = new Map<number, StaticRendererSheenMaterial>();
    if (descriptors.size === 0) return rows;

    const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
    const textureCount = Array.isArray(document.textures) ? document.textures.length : 0;
    for (const primitive of scene.primitives) {
      const { meshIndex, materialIndex } = primitive;
      if (!selectedMeshes.has(meshIndex) || materialIndex === undefined) continue;
      const descriptor = descriptors.get(materialIndex);
      if (!descriptor) continue;
      let row = rows.get(materialIndex);
      if (!row) {
        const material = scene.materials[materialIndex];
        if (!material || material.alphaMode !== 'OPAQUE' || material.doubleSided) {
          throw new Error(`materials[${materialIndex}]: sheen requires a single-sided OPAQUE material`);
        }
        for (const info of Object.values(material.textureInfos ?? {})) {
          if (!info) continue;
          const extensions = info.extensions as Record<string, { texCoord?: unknown }> | undefined;
          const texCoord = extensions?.[KHR_TEXTURE_TRANSFORM]?.texCoord ?? info.texCoord ?? 0;
          if (texCoord !== 0) {
            throw new Error(`materials[${materialIndex}]: sheen supports only TEXCOORD_0 material textures`);
          }
        }
        const { uniforms, textures } = prepareGltfSheenGpuMaterialInputs(descriptor, textureCount);
        row = {
          values: new Float32Array([...uniforms.sheenColorFactor, uniforms.sheenRoughnessFactor]),
          colorTextureIndex: textures.color?.textureIndex ?? null,
          roughnessTextureIndex: textures.roughness?.textureIndex ?? null,
        };
        rows.set(materialIndex, row);
      }
      if ((row.colorTextureIndex !== null || row.roughnessTextureIndex !== null) && !primitive.attributes.TEXCOORD_0) {
        throw new Error(`materials[${materialIndex}]: sheen textures require TEXCOORD_0 on every selected primitive using the material`);
      }
    }
    return rows;
  } catch (error) {
    throw new TerraStaticGlbRendererError(error instanceof Error ? error.message : String(error), { cause: error });
  }
}

function sheenRoughnessTexturePlans(
  materials: ReadonlyMap<number, StaticRendererSheenMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  maxDimension?: number,
  features?: Pick<GPUSupportedFeatures, 'has'>,
) {
  const colorIndices = new Set<number>();
  const roughnessIndices = new Set<number>();
  for (const material of materials.values()) {
    if (material.colorTextureIndex !== null) colorIndices.add(material.colorTextureIndex);
    if (material.roughnessTextureIndex !== null) roughnessIndices.add(material.roughnessTextureIndex);
  }
  // sRGB sampling leaves alpha linear, so the color upload also supplies roughness.
  for (const index of colorIndices) roughnessIndices.delete(index);

  const plans = [...roughnessIndices].map((index) => planGltfLinearTexture(resolution, index, maxDimension, features));
  const byteSize = plans.reduce((total, plan) => total + plan.byteSize, 0);
  if (!Number.isSafeInteger(byteSize) || byteSize > maxTextureBytes) {
    throw new TerraStaticGlbRendererError('sheen roughness textures exceed the scene texture budget');
  }
  return { plans, byteSize };
}

export function estimateStaticRendererSheenRoughnessTextures(
  materials: ReadonlyMap<number, StaticRendererSheenMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  features?: Pick<GPUSupportedFeatures, 'has'>,
): number {
  return sheenRoughnessTexturePlans(materials, resolution, maxTextureBytes, undefined, features).byteSize;
}

export async function uploadStaticRendererSheenRoughnessTextures(
  device: GPUDevice,
  materials: ReadonlyMap<number, StaticRendererSheenMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  assertReady: () => void,
): Promise<ReadonlyMap<number, TerraTexture>> {
  const { plans } = sheenRoughnessTexturePlans(
    materials,
    resolution,
    maxTextureBytes,
    device.limits.maxTextureDimension2D,
    device.features,
  );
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
