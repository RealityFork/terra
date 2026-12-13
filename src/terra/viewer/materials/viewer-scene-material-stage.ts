import type { StaticMaterial, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { GltfUnlitMaterialDescriptors } from '../../gltf/materials/gltf-unlit-materials.ts';
import type { GltfTextureTransformGpuInputs } from '../../gltf/materials/gltf-texture-transform.ts';
import { packViewerEmissiveFactor } from './viewer-emissive-strength.ts';
import { packViewerBaseColorUvTransform } from './viewer-base-color-uv.ts';
import { packViewerPbrTextureUvTransforms, type ViewerPbrTextureUvTransforms } from './viewer-pbr-texture-uv.ts';
import { packViewerPbrUv1MaterialRows, withTerraViewerPbrTextureUv1, type ViewerPbrUv1Material } from './viewer-pbr-texture-uv1.ts';
import { packViewerNormalOcclusionUvRows, withTerraViewerNormalOcclusionTextureUv, type ViewerNormalOcclusionUvMaterial } from './viewer-normal-occlusion-texture-uv.ts';
import { createTerraViewerNormalOcclusionMaterialOwner, disposeTerraViewerNormalOcclusionMaterialOwners,
  packTerraViewerNormalOcclusionMaterialPayload, type TerraViewerNormalOcclusionMaterialOwner } from './viewer-material-uniform-owner.ts';
import { makeViewerBuffer as makeBuffer } from '../viewer-buffer.ts';
import { terraViewerShader as viewerShader } from './viewer-shader.ts';
import type { TerraTexture } from '../../materials/texture.ts';

export type ViewerSceneMaterialResource = {
  materialBuffer: GPUBuffer;
  isUnlit: boolean;
  materialBindGroup: GPUBindGroup;
  doubleSided: boolean;
  alphaMode: StaticMaterial['alphaMode'];
  hasNormalMap: boolean;
  usesPbrUv1: boolean;
  usesNormalOcclusionUv: boolean;
  usesNormalOcclusionUv1: boolean;
  normalOcclusionOwner?: TerraViewerNormalOcclusionMaterialOwner;
  textures: readonly TerraTexture[];
};


export interface ViewerSceneMaterialStageOptions {
  readonly device: GPUDevice;
  readonly materials: readonly StaticMaterial[];
  readonly textureDescriptors: readonly GltfMaterialDescriptor[];
  readonly getTexture: (index: number, colorSpace: 'srgb' | 'linear') => Promise<TerraTexture>;
  readonly fallbackTexture: TerraTexture;
  readonly fallbackNormalTexture: TerraTexture;
  readonly baseColorUvTransforms: ReadonlyMap<number, GltfTextureTransformGpuInputs>;
  readonly pbrTextureUvTransforms: ReadonlyMap<number, ViewerPbrTextureUvTransforms>;
  readonly pbrUv1Materials?: ReadonlyMap<number, ViewerPbrUv1Material>;
  readonly normalOcclusionMaterials?: ReadonlyMap<number, ViewerNormalOcclusionUvMaterial>;
  readonly defaultEmissiveStrength: number;
  readonly emissiveStrengthF32: readonly number[];
  readonly unlitDescriptors?: GltfUnlitMaterialDescriptors;
  readonly materialLayout: GPUBindGroupLayout;
  readonly normalOcclusionMaterialLayout?: GPUBindGroupLayout;
  readonly trackBuffer: (buffer: GPUBuffer) => GPUBuffer;
  readonly isCurrentRequest: () => boolean;
}
export interface ViewerSceneMaterialStageFactories {
  readonly createNormalOcclusionOwner: typeof createTerraViewerNormalOcclusionMaterialOwner;
}

export function materialFor(primitive: StaticPrimitive, materials: readonly StaticMaterial[]): StaticMaterial {
  if (primitive.materialIndex !== undefined) return materials[primitive.materialIndex]!;
  return {
    baseColorFactor: new Float32Array([1, 1, 1, 1]),
    metallicFactor: 1,
    roughnessFactor: 1,
    emissiveFactor: new Float32Array([0, 0, 0]),
    alphaMode: 'OPAQUE',
    alphaCutoff: 0.5,
    doubleSided: false,
  };
}


function makeMaterialUniform(
  material: StaticMaterial,
  normalScale: number,
  occlusionStrength: number,
  baseColorUvTransform?: GltfTextureTransformGpuInputs,
  emissiveStrength = 1,
  pbrTextureUvTransforms?: ViewerPbrTextureUvTransforms,
  pbrUv1Material?: ViewerPbrUv1Material,
): Float32Array {
  return new Float32Array([
    material.baseColorFactor[0]!, material.baseColorFactor[1]!, material.baseColorFactor[2]!, material.baseColorFactor[3]!,
    ...packViewerEmissiveFactor(material.emissiveFactor, emissiveStrength),
    material.metallicFactor, material.roughnessFactor, material.doubleSided ? 1 : 0, normalScale,
    material.alphaMode === 'MASK' ? 1 : material.alphaMode === 'BLEND' ? 2 : 0, material.alphaCutoff, occlusionStrength, 0,
    ...packViewerBaseColorUvTransform(baseColorUvTransform),
    ...(pbrUv1Material
      ? packViewerPbrUv1MaterialRows(pbrUv1Material)
      : packViewerPbrTextureUvTransforms(pbrTextureUvTransforms)),
  ]);
}

/** Owns staged 224-byte material owners; texture and baseline buffers are borrowed from peer stages. */
export function createViewerSceneMaterialStage(
  options: ViewerSceneMaterialStageOptions,
  factories: ViewerSceneMaterialStageFactories = { createNormalOcclusionOwner: createTerraViewerNormalOcclusionMaterialOwner },
) {
  const { device } = options;
  const materialResources = new Map<number, ViewerSceneMaterialResource>();
  const pendingMaterialOwners = new Set<TerraViewerNormalOcclusionMaterialOwner>();
  let state: 'staging' | 'transferred' | 'rolled-back' = 'staging';
  const assertCurrent = () => {
    if (state !== 'staging' || !options.isCurrentRequest()) throw new Error('Viewer material stage was cancelled or closed.');
  };
  const ownNormalOcclusionOwner = (owner: TerraViewerNormalOcclusionMaterialOwner) => {
    if (state !== 'staging' || !options.isCurrentRequest()) {
      owner.dispose();
      throw new Error('Viewer material stage was cancelled or closed.');
    }
    pendingMaterialOwners.add(owner);
  };

  async function getMaterial(primitive: StaticPrimitive): Promise<ViewerSceneMaterialResource> {
    assertCurrent();
    const materialKey = primitive.materialIndex ?? -1;
    let materialResource = materialResources.get(materialKey);
    if (!materialResource) {
      const material = materialFor(primitive, options.materials);
      const descriptor = primitive.materialIndex === undefined
        ? undefined
        : options.textureDescriptors[primitive.materialIndex];
      const baseColorTexture = descriptor?.textures.baseColor
        ? await options.getTexture(descriptor.textures.baseColor.index, 'srgb')
        : options.fallbackTexture;
      const metallicRoughnessTexture = descriptor?.textures.metallicRoughness
        ? await options.getTexture(descriptor.textures.metallicRoughness.index, 'linear')
        : options.fallbackTexture;
      const emissiveTexture = descriptor?.textures.emissive
        ? await options.getTexture(descriptor.textures.emissive.index, 'srgb')
        : options.fallbackTexture;
      const normalTexture = descriptor?.textures.normal
        ? await options.getTexture(descriptor.textures.normal.index, 'linear')
        : options.fallbackNormalTexture;
      const occlusionTexture = descriptor?.textures.occlusion
        ? await options.getTexture(descriptor.textures.occlusion.index, 'linear')
        : options.fallbackTexture;
      assertCurrent();
      const normalScale = descriptor?.textures.normal?.scale ?? 0;
      const occlusionStrength = descriptor?.textures.occlusion?.strength ?? 0;
      const baseMaterialPayload = makeMaterialUniform(
        material,
        normalScale,
        occlusionStrength,
        primitive.materialIndex === undefined ? undefined : options.baseColorUvTransforms.get(primitive.materialIndex),
        primitive.materialIndex === undefined
          ? options.defaultEmissiveStrength
          : options.emissiveStrengthF32[primitive.materialIndex] ?? 1,
        primitive.materialIndex === undefined ? undefined : options.pbrTextureUvTransforms.get(primitive.materialIndex),
        primitive.materialIndex === undefined ? undefined : options.pbrUv1Materials?.get(primitive.materialIndex),
      );
      const normalOcclusionMaterial = primitive.materialIndex === undefined
        ? undefined
        : options.normalOcclusionMaterials?.get(primitive.materialIndex);
      const materialUsesPbrUv1 = primitive.materialIndex !== undefined && (() => {
        const binding = options.pbrUv1Materials?.get(primitive.materialIndex);
        return binding?.metallicRoughness?.texCoord === 1 || binding?.emissive?.texCoord === 1;
      })();
      const materialUsesNormalOcclusionUv1 = normalOcclusionMaterial?.normal?.texCoord === 1 ||
        normalOcclusionMaterial?.occlusion?.texCoord === 1;
      const materialNeedsUv1 = materialUsesPbrUv1 || materialUsesNormalOcclusionUv1;
      const textureAndSamplerEntries: GPUBindGroupEntry[] = [
        { binding: 1, resource: baseColorTexture.view },
        { binding: 2, resource: baseColorTexture.sampler },
        { binding: 3, resource: metallicRoughnessTexture.view },
        { binding: 4, resource: metallicRoughnessTexture.sampler },
        { binding: 5, resource: emissiveTexture.view },
        { binding: 6, resource: emissiveTexture.sampler },
        { binding: 7, resource: normalTexture.view },
        { binding: 8, resource: normalTexture.sampler },
        { binding: 9, resource: occlusionTexture.view },
        { binding: 10, resource: occlusionTexture.sampler },
      ];
      let materialBuffer: GPUBuffer;
      let materialBindGroup: GPUBindGroup;
      let normalOcclusionOwner: TerraViewerNormalOcclusionMaterialOwner | undefined;
      if (normalOcclusionMaterial) {
        let composedShader = materialNeedsUv1
          ? withTerraViewerPbrTextureUv1(viewerShader)
          : viewerShader;
        composedShader = withTerraViewerNormalOcclusionTextureUv(composedShader, {
          allowTexCoord1: materialNeedsUv1,
        });
        const payload = packTerraViewerNormalOcclusionMaterialPayload(
          baseMaterialPayload,
          packViewerNormalOcclusionUvRows(normalOcclusionMaterial),
        );
        normalOcclusionOwner = await factories.createNormalOcclusionOwner(
          device,
          composedShader,
          payload,
          `GLB material ${primitive.materialIndex ?? 'default'} 224-byte uniforms`,
          options.normalOcclusionMaterialLayout,
        );
        ownNormalOcclusionOwner(normalOcclusionOwner);
        materialBuffer = normalOcclusionOwner.buffer;
        materialBindGroup = await normalOcclusionOwner.createBindGroup(textureAndSamplerEntries);
        assertCurrent();
      } else {
        materialBuffer = makeBuffer(
          device,
          baseMaterialPayload,
          GPUBufferUsage.UNIFORM,
          `GLB material ${primitive.materialIndex ?? 'default'} uniforms`,
        );
        options.trackBuffer(materialBuffer);
        materialBindGroup = device.createBindGroup({
          layout: options.materialLayout,
          entries: [
            { binding: 0, resource: { buffer: materialBuffer } },
            ...textureAndSamplerEntries,
          ],
        });
      }
      materialResource = {
        materialBuffer,
        isUnlit: primitive.materialIndex !== undefined &&
          options.unlitDescriptors?.materials[primitive.materialIndex] !== null &&
          options.unlitDescriptors?.materials[primitive.materialIndex] !== undefined,
        materialBindGroup,
        doubleSided: material.doubleSided,
        alphaMode: material.alphaMode,
        hasNormalMap: Boolean(descriptor?.textures.normal),
        usesPbrUv1: materialUsesPbrUv1,
        usesNormalOcclusionUv: normalOcclusionMaterial !== undefined,
        usesNormalOcclusionUv1: materialUsesNormalOcclusionUv1,
        ...(normalOcclusionOwner ? { normalOcclusionOwner } : {}),
        textures: [...new Set([baseColorTexture, metallicRoughnessTexture, emissiveTexture, normalTexture, occlusionTexture])],
      };
      materialResources.set(materialKey, materialResource);
    }
    return materialResource;
  }
  return {
    getMaterial,
    get state() { return state; },
    transferOwnership(): void {
      if (state !== 'staging') throw new Error('Viewer material stage is no longer active.');
      state = 'transferred';
      pendingMaterialOwners.clear();
    },
    rollback(): void {
      if (state !== 'staging') return;
      state = 'rolled-back';
      disposeTerraViewerNormalOcclusionMaterialOwners(pendingMaterialOwners);
      pendingMaterialOwners.clear();
    },
  };
}
