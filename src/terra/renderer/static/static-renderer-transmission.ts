import type { GltfMaterialImageResolution } from '../../gltf/gltf-images.ts';
import { planGltfLinearTexture, uploadGltfLinearTexture } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { TerraTexture } from '../../materials/texture.ts';
import {
  packTerraViewerTransmissionUniform,
  TERRA_VIEWER_TRANSMISSION_BINDINGS as bindings,
  TERRA_VIEWER_TRANSMISSION_UNIFORM_BYTES,
} from '../../viewer/materials/viewer-transmission-shader.ts';

export interface StaticRendererTransmissionMaterial {
  readonly values: Float32Array;
  readonly transmissionTextureIndex: number | null;
  readonly thicknessTextureIndex: number | null;
  readonly volume: boolean;
  readonly refractive: boolean;
}

export function prepareStaticRendererTransmissionMaterials(
  scene: StaticSceneGLB,
): ReadonlyMap<number, StaticRendererTransmissionMaterial> {
  const selectedMeshes = new Set(scene.scene.meshInstances.map((instance) => instance.meshIndex));
  const result = new Map<number, StaticRendererTransmissionMaterial>();
  for (const primitive of scene.primitives) {
    if (!selectedMeshes.has(primitive.meshIndex) || primitive.materialIndex === undefined) continue;
    const material = scene.materials[primitive.materialIndex];
    const transmission = material?.transmission;
    if (!material || !transmission) continue;
    if (material.alphaMode === 'BLEND') {
      throw new TerraStaticGlbRendererError('transmission supports OPAQUE and MASK coverage');
    }
    if ((transmission.transmissionTexture || transmission.thicknessTexture) && !primitive.attributes.TEXCOORD_0) {
      throw new TerraStaticGlbRendererError('transmission and thickness textures require a TEXCOORD_0 stream on every selected primitive');
    }
    if (result.has(primitive.materialIndex)) continue;
    try {
      result.set(primitive.materialIndex, {
        values: packTerraViewerTransmissionUniform(transmission),
        transmissionTextureIndex: transmission.transmissionTexture?.index ?? null,
        thicknessTextureIndex: transmission.thicknessTexture?.index ?? null,
        volume: transmission.thicknessFactor > 0,
        refractive: transmission.transmissionFactor > 0 && (material.metallicFactor < 1 || material.textureInfos?.metallicRoughness != null),
      });
    } catch (error) {
      throw new TerraStaticGlbRendererError(error instanceof Error ? error.message : String(error));
    }
  }
  return result;
}

function transmissionTexturePlans(
  materials: ReadonlyMap<number, StaticRendererTransmissionMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  maxDimension?: number,
  textureFeatures?: Pick<GPUSupportedFeatures, 'has'>,
) {
  const indices = new Set<number>();
  for (const material of materials.values()) {
    if (material.transmissionTextureIndex !== null) indices.add(material.transmissionTextureIndex);
    if (material.thicknessTextureIndex !== null) indices.add(material.thicknessTextureIndex);
  }
  const plans = [...indices].map((index) => planGltfLinearTexture(resolution, index, maxDimension, textureFeatures));
  const byteSize = plans.reduce((total, plan) => total + plan.byteSize, 0);
  if (!Number.isSafeInteger(byteSize) || byteSize > maxTextureBytes) {
    throw new TerraStaticGlbRendererError('transmission textures exceed the scene texture budget');
  }
  return { plans, byteSize };
}

export function estimateStaticRendererTransmissionTextures(
  materials: ReadonlyMap<number, StaticRendererTransmissionMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  textureFeatures?: Pick<GPUSupportedFeatures, 'has'>,
): number {
  return transmissionTexturePlans(materials, resolution, maxTextureBytes, undefined, textureFeatures).byteSize;
}

export async function uploadStaticRendererTransmissionTextures(
  device: GPUDevice,
  materials: ReadonlyMap<number, StaticRendererTransmissionMaterial>,
  resolution: GltfMaterialImageResolution,
  maxTextureBytes: number,
  assertReady: () => void,
): Promise<ReadonlyMap<number, TerraTexture>> {
  const { plans } = transmissionTexturePlans(materials, resolution, maxTextureBytes, device.limits.maxTextureDimension2D, device.features);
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

export function staticRendererTransmissionMaterialLayoutEntries(): GPUBindGroupLayoutEntry[] {
  const visibility = GPUShaderStage.FRAGMENT;
  return [
    { binding: bindings.uniform, visibility, buffer: { type: 'uniform', minBindingSize: TERRA_VIEWER_TRANSMISSION_UNIFORM_BYTES } },
    { binding: bindings.transmissionTexture, visibility, texture: { sampleType: 'float' } },
    { binding: bindings.transmissionSampler, visibility, sampler: { type: 'filtering' } },
    { binding: bindings.thicknessTexture, visibility, texture: { sampleType: 'float' } },
    { binding: bindings.thicknessSampler, visibility, sampler: { type: 'filtering' } },
  ];
}

export function staticRendererTransmissionBackgroundLayoutEntries(): GPUBindGroupLayoutEntry[] {
  const visibility = GPUShaderStage.FRAGMENT;
  return [
    { binding: bindings.backgroundTexture, visibility, texture: { sampleType: 'float' } },
    { binding: bindings.backgroundSampler, visibility, sampler: { type: 'filtering' } },
  ];
}
