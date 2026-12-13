import type { GLTFDocument } from '../gltf/glb.ts';
import type { StaticMaterial, StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { GltfUnlitMaterialDescriptors } from '../gltf/materials/gltf-unlit-materials.ts';
import type { GltfTextureTransformGpuInputs } from '../gltf/materials/gltf-texture-transform.ts';
import { prepareViewerBaseColorTextureTransforms } from './materials/viewer-base-color-texture-transform.ts';
import { prepareViewerPbrTextureUvTransforms, type ViewerPbrTextureUvTransforms } from './materials/viewer-pbr-texture-uv.ts';
import { prepareViewerPbrTextureUv1, MAX_VIEWER_PBR_UV1_PREPARED_BYTES } from './materials/viewer-pbr-texture-uv1.ts';
import { prepareViewerNormalOcclusionTextureUv, prepareViewerNormalOcclusionUv1Streams } from './materials/viewer-normal-occlusion-texture-uv.ts';
import { calculateBounds, prepareInstanceTransforms, type ViewerSceneData } from './viewer-scene-geometry.ts';

export interface ViewerSceneLoadPreparationOptions {
  readonly parsed: ViewerSceneData;
  readonly gltfDocument: GLTFDocument;
  readonly hasAnimations: boolean;
  readonly sceneHasSkins: boolean;
  readonly sceneHasMorphTargets: boolean;
  readonly unlitDescriptors?: GltfUnlitMaterialDescriptors;
  readonly textureTransformEnabled: boolean;
  readonly pbrUv1Enabled: boolean;
  readonly normalOcclusionUvEnabled: boolean;
  readonly normalOcclusionPipelineReady: boolean;
  readonly normalOcclusionPipelineUnavailableReason: string;
  readonly pbrUv1PipelineReady: boolean;
  readonly pbrUv1PipelineUnavailableReason: string;
}

function validateMaterials(materials: readonly StaticMaterial[]): void {
  for (let index = 0; index < materials.length; index += 1) {
    const alphaMode: unknown = materials[index]?.alphaMode;
    if (alphaMode !== 'OPAQUE' && alphaMode !== 'MASK' && alphaMode !== 'BLEND') {
      throw new Error(`Material at index ${index} has unsupported alphaMode ${String(alphaMode)}.`);
    }
  }
}

/** Prepare selected scene state and bounded UV streams before allocating GPU resources. */
export function prepareViewerSceneLoad(options: ViewerSceneLoadPreparationOptions) {
  const { parsed, gltfDocument, hasAnimations, sceneHasSkins, sceneHasMorphTargets, unlitDescriptors } = options;
  let baseColorUvTransforms = new Map<number, GltfTextureTransformGpuInputs>();
  let pbrTextureUvTransforms = new Map<number, ViewerPbrTextureUvTransforms>();
  let pbrTextureUv1Preparation: ReturnType<typeof prepareViewerPbrTextureUv1> | undefined;
  let normalOcclusionUvPreparation: ReturnType<typeof prepareViewerNormalOcclusionTextureUv> | undefined;
  let normalOcclusionUv1Preparation: ReturnType<typeof prepareViewerNormalOcclusionUv1Streams> | undefined;
  let sceneHasPbrUv1 = false;
  let sceneHasNormalOcclusionUv = false;
  if (parsed.primitives.length === 0) {
    throw new Error('The selected scene has no visible mesh instances to render.');
  }
  validateMaterials(parsed.materials);
  const usedMeshIndices = new Set(parsed.scene.meshInstances.map((instance) => instance.meshIndex));
  baseColorUvTransforms = new Map(prepareViewerBaseColorTextureTransforms(
    gltfDocument,
    parsed.primitives,
    {
      enabled: options.textureTransformEnabled,
      usedMeshIndices,
      allowPbrUv1: options.pbrUv1Enabled,
      allowNormalOcclusionUv: options.normalOcclusionUvEnabled,
    },
  ));
  pbrTextureUvTransforms = options.pbrUv1Enabled
    ? new Map()
    : new Map(prepareViewerPbrTextureUvTransforms(
      gltfDocument,
      parsed.primitives,
      {
        enabled: options.textureTransformEnabled,
        usedMeshIndices,
        allowNormalOcclusionTransforms: options.normalOcclusionUvEnabled,
        allowNormalOcclusionUv1: options.normalOcclusionUvEnabled,
      },
    ));
  const firstClip = parsed.animations[0];
  firstClip?.update(0, { loop: true });
  const prepared = prepareInstanceTransforms(parsed);
  if (prepared.transforms.length === 0) {
    throw new Error('The selected scene has no visible mesh instances to render.');
  }
  if (!firstClip && prepared.skippedSingular === prepared.transforms.length) {
    throw new Error(
      `All ${prepared.skippedSingular} mesh instance${prepared.skippedSingular === 1 ? ' has' : 's have'} a singular transform; none can be rendered.`,
    );
  }
  const frameTransforms = prepared.transforms.filter((transform) => !transform.singular);
  const bounds = calculateBounds(
    parsed.primitives,
    frameTransforms.length > 0 ? frameTransforms : prepared.transforms,
  );
  const primitivesByMesh = new Map<number, StaticPrimitive[]>();
  for (const primitive of parsed.primitives) {
    const list = primitivesByMesh.get(primitive.meshIndex) ?? [];
    list.push(primitive);
    primitivesByMesh.set(primitive.meshIndex, list);
  }
  const usedPrimitives = new Set<StaticPrimitive>();
  for (const instance of prepared.transforms) {
    const primitives = primitivesByMesh.get(instance.meshIndex);
    if (!primitives?.length) {
      throw new Error(`Node ${instance.nodeIndex} references mesh ${instance.meshIndex}, which has no renderable primitives.`);
    }
    for (const primitive of primitives) usedPrimitives.add(primitive);
  }
  if (options.normalOcclusionUvEnabled) {
    if ((gltfDocument.extensions as Record<string, unknown> | undefined)?.KHR_lights_punctual !== undefined) {
      throw new Error('224-byte normal/occlusion UV scenes do not support KHR_lights_punctual.');
    }
    normalOcclusionUvPreparation = prepareViewerNormalOcclusionTextureUv(
      gltfDocument,
      [...usedPrimitives],
      {
        enabled: true,
        isStatic: !hasAnimations,
        hasSkin: sceneHasSkins,
        hasMorphTargets: sceneHasMorphTargets,
        renderPath: 'direct',
        usedMeshIndices,
        allowTexCoord1: true,
      },
    );
    sceneHasNormalOcclusionUv = normalOcclusionUvPreparation.size > 0;
    if (sceneHasNormalOcclusionUv && !options.normalOcclusionPipelineReady) {
      throw new Error(options.normalOcclusionPipelineUnavailableReason || '224-byte normal/occlusion pipelines are unavailable.');
    }
  }
  if (options.pbrUv1Enabled) {
    if (hasAnimations || sceneHasSkins || sceneHasMorphTargets) {
      throw new Error('TEXCOORD_1 metallic-roughness/emissive textures support static, non-skinned, non-morph scenes only.');
    }
    pbrTextureUv1Preparation = prepareViewerPbrTextureUv1(
      gltfDocument,
      [...usedPrimitives],
      {
        enabled: true,
        isStatic: true,
        usedMeshIndices,
        allowNormalOcclusionTransforms: options.normalOcclusionUvEnabled,
        allowNormalOcclusionTexCoord1: options.normalOcclusionUvEnabled,
      },
    );
    sceneHasPbrUv1 = pbrTextureUv1Preparation.streams.size > 0;
    if (sceneHasPbrUv1 && !options.pbrUv1PipelineReady) {
      throw new Error(options.pbrUv1PipelineUnavailableReason || 'TEXCOORD_1 PBR pipelines are unavailable.');
    }
    if (sceneHasPbrUv1 && (gltfDocument.extensions as Record<string, unknown> | undefined)?.KHR_lights_punctual !== undefined) {
      throw new Error('TEXCOORD_1 PBR scenes do not support KHR_lights_punctual.');
    }
    if (sceneHasPbrUv1 && [...pbrTextureUv1Preparation.materials.keys()].some((materialIndex) => {
      const binding = pbrTextureUv1Preparation!.materials.get(materialIndex);
      const usesUv1 = binding?.metallicRoughness?.texCoord === 1 || binding?.emissive?.texCoord === 1;
      return usesUv1 && unlitDescriptors?.materials[materialIndex] != null;
    })) {
      throw new Error('TEXCOORD_1 PBR textures do not support KHR_materials_unlit.');
    }
  }
  if (sceneHasNormalOcclusionUv && normalOcclusionUvPreparation) {
    const pbrUv1PreparedBytes = [...(pbrTextureUv1Preparation?.streams.values() ?? [])].reduce(
      (sum, stream) => sum + stream.geometry.vertices.byteLength + stream.geometry.indices.byteLength + stream.byteLength,
      0,
    );
    if (!Number.isSafeInteger(pbrUv1PreparedBytes) || pbrUv1PreparedBytes > MAX_VIEWER_PBR_UV1_PREPARED_BYTES) {
      throw new Error('PBR TEXCOORD_1 preparation exceeded the shared 64 MiB packed-output cap.');
    }
    const remainingSidecarBytes = MAX_VIEWER_PBR_UV1_PREPARED_BYTES - pbrUv1PreparedBytes;
    const pbrUv1Primitives = new Set(pbrTextureUv1Preparation?.streams.keys() ?? []);
    const normalOcclusionUv1Primitives = [...usedPrimitives].filter((primitive) => !pbrUv1Primitives.has(primitive));
    const needsAdditionalUv1 = normalOcclusionUv1Primitives.some((primitive) => {
      if (primitive.materialIndex === undefined) return false;
      const material = normalOcclusionUvPreparation!.get(primitive.materialIndex);
      return material?.normal?.texCoord === 1 || material?.occlusion?.texCoord === 1;
    });
    if (needsAdditionalUv1 && remainingSidecarBytes < 8) {
      throw new Error('Normal/occlusion TEXCOORD_1 sidecars exceed the shared 64 MiB packed-output cap.');
    }
    normalOcclusionUv1Preparation = prepareViewerNormalOcclusionUv1Streams(
      normalOcclusionUv1Primitives,
      normalOcclusionUvPreparation,
      { maxStreamBytes: Math.max(8, remainingSidecarBytes) },
    );
  }
  return { baseColorUvTransforms, pbrTextureUvTransforms, pbrTextureUv1Preparation,
    normalOcclusionUvPreparation, normalOcclusionUv1Preparation, sceneHasPbrUv1,
    sceneHasNormalOcclusionUv, firstClip, prepared, bounds, primitivesByMesh, usedPrimitives };
}
