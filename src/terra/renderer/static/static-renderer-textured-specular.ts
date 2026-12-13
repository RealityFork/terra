import { KHR_MATERIALS_CLEARCOAT } from '../../gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH } from '../../gltf/materials/gltf-emissive-strength.ts';
import type { GltfMaterialImageResolution } from '../../gltf/gltf-images.ts';
import { KHR_MATERIALS_IOR } from '../../gltf/materials/gltf-ior-materials.ts';
import {
  resolveGltfTexturedIorSpecularDescriptors,
  type GltfMaterialDocument,
  type GltfTextureInfoDescriptor,
} from '../../gltf/materials/gltf-materials.ts';
import { planGltfLinearTexture, uploadGltfLinearTexture } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import { KHR_MATERIALS_SPECULAR } from '../../gltf/materials/gltf-specular-materials.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { KHR_TEXTURE_TRANSFORM } from '../../gltf/materials/gltf-texture-transform.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { TerraTexture } from '../../materials/texture.ts';

export interface TexturedIorSpecularMaterial {
  /** 96 bytes: factor and IOR vec4s, then two affine rows each for color and strength UVs. */
  readonly values: Float32Array;
  /** RGB sampled as sRGB. */
  readonly colorTextureIndex: number | null;
  /** Alpha sampled as linear data. */
  readonly strengthTextureIndex: number | null;
}

interface TexturedIorSpecularPreparationOptions {
  readonly preferIorClearcoatForIorOnly?: boolean;
  readonly tripleHandled?: boolean;
}

function record(value: unknown): Readonly<Record<string, unknown>> | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Readonly<Record<string, unknown>>
    : undefined;
}

function writeUvRows(values: Float32Array, start: number, info: GltfTextureInfoDescriptor | null): void {
  if (info && info.texCoord !== 0) {
    throw new TerraStaticGlbRendererError('specular color and strength textures support only TEXCOORD_0');
  }
  const transform = info?.textureTransform;
  const [offsetX, offsetY] = transform?.offset ?? [0, 0];
  const [scaleX, scaleY] = transform?.scale ?? [1, 1];
  const cosine = Math.cos(transform?.rotation ?? 0);
  const sine = Math.sin(transform?.rotation ?? 0);
  values.set([
    cosine * scaleX, -sine * scaleY, offsetX, 0,
    sine * scaleX, cosine * scaleY, offsetY, 0,
  ], start);
}

export function prepareTexturedIorSpecularMaterials(
  scene: StaticSceneGLB,
  document: GltfMaterialDocument,
  options: TexturedIorSpecularPreparationOptions = {},
): ReadonlyMap<number, TexturedIorSpecularMaterial> {
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const rawMaterials = Array.isArray(document.materials) ? document.materials : [];
  const result = new Map<number, TexturedIorSpecularMaterial>();
  let descriptors: ReturnType<typeof resolveGltfTexturedIorSpecularDescriptors> | undefined;

  for (const primitive of scene.primitives) {
    const { meshIndex, materialIndex } = primitive;
    if (!selectedMeshes.has(meshIndex) || materialIndex === undefined) continue;
    const material = scene.materials[materialIndex];
    const extensions = record(record(rawMaterials[materialIndex])?.extensions);
    if (!extensions) continue;
    const hasIor = Object.hasOwn(extensions, KHR_MATERIALS_IOR);
    const hasSpecular = Object.hasOwn(extensions, KHR_MATERIALS_SPECULAR);
    const hasClearcoat = Object.hasOwn(extensions, KHR_MATERIALS_CLEARCOAT);
    if (hasSpecular && hasClearcoat) {
      if (options.tripleHandled) continue;
      throw new TerraStaticGlbRendererError('same-material IOR+specular+clearcoat requires the explicit factor-only combined capability');
    }
    if (!hasSpecular && (!hasIor || hasClearcoat || options.preferIorClearcoatForIorOnly || material?.transmission)) continue;

    let row = result.get(materialIndex);
    if (!row) {
      if (!material) throw new TerraStaticGlbRendererError('IOR+specular material is missing from parsed scene');
      if (material.alphaMode !== 'OPAQUE') {
        throw new TerraStaticGlbRendererError('textured IOR+specular requires OPAQUE materials');
      }
      const unsupported = Object.keys(extensions).filter((name) =>
        name !== KHR_MATERIALS_IOR && name !== KHR_MATERIALS_SPECULAR && name !== KHR_MATERIALS_EMISSIVE_STRENGTH);
      if (unsupported.length > 0) {
        throw new TerraStaticGlbRendererError('textured IOR+specular has unsupported material extensions: ' + unsupported.join(', '));
      }
      for (const info of Object.values(material.textureInfos ?? {})) {
        if (!info) continue;
        const transform = record(record(info.extensions)?.[KHR_TEXTURE_TRANSFORM]);
        if ((transform?.texCoord ?? info.texCoord ?? 0) !== 0) {
          throw new TerraStaticGlbRendererError('textured IOR+specular supports only TEXCOORD_0 material textures');
        }
      }
      try {
        descriptors ??= resolveGltfTexturedIorSpecularDescriptors(document);
      } catch (error) {
        throw new TerraStaticGlbRendererError(error instanceof Error ? error.message : String(error), { cause: error });
      }
      const descriptor = descriptors[materialIndex];
      if (!descriptor) throw new TerraStaticGlbRendererError('missing glTF IOR or specular descriptor');
      if (descriptor.factors.ior.specularGlossinessCompatibility) {
        throw new TerraStaticGlbRendererError('IOR=0 specular-glossiness compatibility mode is unsupported by textured IOR+specular');
      }

      const { factors: { ior, specular }, colorTexture, strengthTexture } = descriptor;
      const values = new Float32Array(24);
      values.set(specular.specularColorFactor);
      values[3] = specular.specularFactor;
      values[4] = ior.dielectricF0;
      writeUvRows(values, 8, colorTexture);
      writeUvRows(values, 16, strengthTexture);
      row = {
        values,
        colorTextureIndex: colorTexture?.index ?? null,
        strengthTextureIndex: strengthTexture?.index ?? null,
      };
      result.set(materialIndex, row);
    }
    if ((row.colorTextureIndex !== null || row.strengthTextureIndex !== null) && !primitive.attributes.TEXCOORD_0) {
      throw new TerraStaticGlbRendererError('specular textures require TEXCOORD_0 on every selected primitive using the material');
    }
  }
  return result;
}

function strengthTexturePlans(
  materials: ReadonlyMap<number, TexturedIorSpecularMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  textureFeatures?: Pick<GPUSupportedFeatures, 'has'>,
  sharedColorIndexes?: ReadonlySet<number>,
  maxDimension?: number,
) {
  const indices = new Set<number>();
  for (const { strengthTextureIndex } of materials.values()) {
    // Sampling the alpha channel of the shared sRGB view returns linear alpha.
    if (strengthTextureIndex !== null && !sharedColorIndexes?.has(strengthTextureIndex)) {
      indices.add(strengthTextureIndex);
    }
  }
  const plans = [];
  let byteSize = 0;
  for (const index of indices) {
    const plan = planGltfLinearTexture(resolution, index, maxDimension, textureFeatures);
    byteSize += plan.byteSize;
    if (!Number.isSafeInteger(byteSize) || byteSize > maxTextureBytes) {
      throw new TerraStaticGlbRendererError('specular strength textures exceed the scene texture budget');
    }
    plans.push(plan);
  }
  return { plans, byteSize };
}

export function estimateTexturedIorSpecularStrengthTextures(
  materials: ReadonlyMap<number, TexturedIorSpecularMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  textureFeatures?: Pick<GPUSupportedFeatures, 'has'>,
  sharedColorIndexes?: ReadonlySet<number>,
): number {
  return strengthTexturePlans(materials, resolution, maxTextureBytes, textureFeatures, sharedColorIndexes).byteSize;
}

export async function uploadTexturedIorSpecularStrengthTextures(
  device: GPUDevice,
  materials: ReadonlyMap<number, TexturedIorSpecularMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  assertReady: () => void,
  sharedColorIndexes?: ReadonlySet<number>,
): Promise<ReadonlyMap<number, TerraTexture>> {
  const { plans } = strengthTexturePlans(
    materials, resolution, maxTextureBytes, device.features, sharedColorIndexes, device.limits.maxTextureDimension2D,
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
