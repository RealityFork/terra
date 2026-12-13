/**
 * Terra.js standalone rendering and asset APIs.
 *
 * These independent pieces do not yet constitute a complete renderer or a
 * complete glTF implementation. See the Terra experimental package README for current limitations.
 */
export { TerraDevice, terraGpuDeviceDescriptor, terraGpuShaderSource,
  type TerraDeviceOptions, type TerraDeviceState } from './gpu/device.ts';
export { Node } from './scene/scene-graph.ts';
export type { TerraProgrammaticSceneOptions, TerraProgrammaticInstanceHandle, TerraProgrammaticInstanceChanges,
  TerraProgrammaticInstanceCreate, TerraProgrammaticInstanceUpdate } from './scene/programmatic-instances.ts';
export { TerraRenderTarget } from './gpu/render-target.ts';
export { createTerraTerrainClipmap, type TerraTerrainClipmapOptions, type TerraTerrainClipmapWindow,
  type TerraTerrainGridRect, type TerraTerrainMesh, type TerraTerrainMeshCapacity } from './world/terrain/terrain-clipmap.ts';
export { createTerraTerrainDraw, type TerraTerrainDraw, type TerraTerrainDrawFrame } from './world/terrain/terrain-draw.ts';
export { encodeTerraHeightTile } from './world/terrain/terrain-height.ts';
export type { TerraWorldEffect, TerraWorldEffectMask } from './scene/world-effects.ts';
export { projectTerraSprite, type TerraSprite3D, type TerraHudSprite, type TerraSpriteLayers } from './scene/sprites.ts';
export {
  TerraWorldHierarchy, terraWorldCellAddress, terraWorldCellKey, terraWorldRelativeOrigin,
  type TerraWorldPoint, type TerraWorldCellAddress, type TerraWorldBounds, type TerraWorldNode,
  type TerraWorldCamera, type TerraWorldQuality, type TerraWorldSelection,
} from './world/world-streaming-hierarchy.ts';
export {
  TerraWorldResidencyManager, type TerraWorldResource, type TerraWorldResourceDemand,
  type TerraWorldResidencyOptions, type TerraWorldFrameBudget, type TerraWorldResourceAdapter,
} from './world/world-residency.ts';
export { planTerraWorldPrefetch, type TerraWorldCameraForecast, type TerraWorldPrefetchBudget } from './world/world-prefetch.ts';
export { openTerraWorldPack, parseTerraWorldPackCatalog, type TerraWorldPackCatalog, type TerraWorldPackFile, type TerraWorldPackResource } from './world/world-pack.ts';
export type { TerraProgrammaticMesh, TerraProgrammaticLight, TerraProgrammaticSceneInput, TerraProgrammaticSceneUpdate } from './renderer/static/static-renderer-programmatic-scene.ts';
export type { TerraSceneGpuPoseSource, TerraSceneGpuPoseBinding } from './renderer/static/static-renderer-gpu-poses.ts';
export type { TerraMixedSceneOptions, TerraSceneAssetInput, TerraSceneAssetHandle, TerraSceneAssetAnimationClip,
  TerraSceneInstanceHandle, TerraSceneInstanceAnimation,
  TerraSceneInstanceCreate, TerraSceneInstanceChanges } from './renderer/static/static-renderer-mixed-scene.ts';
export { createTerraBox, createTerraPlane, createTerraSphere } from './scene/programmatic-primitives.ts';
export { createTerraPbrMaterial, type TerraPbrMaterialOptions, type TerraProgrammaticMaterial,
  type TerraProgrammaticMaterialChanges, type TerraProgrammaticMaterialUpdate, type TerraProgrammaticTexture,
  type TerraProgrammaticTextureSlot, type TerraProgrammaticTextures } from './renderer/static/static-renderer-programmatic-materials.ts';
export { ViewerOrbitCamera as TerraOrbitCamera, type TerraOrbitCameraOptions, type ViewerOrbitPose as TerraOrbitPose } from './viewer/viewer-orbit-camera.ts';
export { terraFitCameraBounds, terraOrbitPerspectiveFrame, terraPanCameraTarget, type TerraCameraVec3, type TerraCameraFit } from './scene/perspective-camera.ts';
export { parseGLB, GLBError, type GLB, type GLTFDocument } from './gltf/glb.ts';
export { decodeTerraMeshoptGlb, EXT_MESHOPT_COMPRESSION, type TerraMeshoptDecoder, type TerraMeshoptDecoderSource } from './gltf/gltf-meshopt.ts';
export { decodeTerraDracoGlb, type TerraDracoDecoder, type TerraDracoDecoderSource, type TerraDracoDecodeRequest } from './gltf/gltf-draco.ts';
export { createTerraDracoDecoder, type TerraDracoModule } from './gltf/gltf-draco-codec.ts';
export { loadGltfUrlToGlb, type GltfUrlLoadOptions } from './gltf/gltf-url.ts';
export { createTerraPointerDispatcher, type TerraPointerInputType, type TerraPointerEventType,
  type TerraPointerInput, type TerraPointerCamera, type TerraPointerHit, type TerraPointerEvent, type TerraPointerDispatcherOptions } from './interaction/pointer-dispatcher.ts';
export { readAccessor, AccessorError, MAX_ACCESSOR_DECODED_BYTES, type AccessorData, type AccessorReadOptions } from './gltf/gltf-accessor.ts';
export { parseStaticGLB, StaticMeshError, type StaticMeshGLB, type StaticMeshOptions, type StaticPrimitive, type StaticMaterial, type StaticTextureInfos } from './gltf/gltf-static-mesh.ts';
export { importGltfScene, type ImportedGltfScene, type GltfMeshInstance, type GltfSceneImportOptions } from './gltf/gltf-scene.ts';
export {
  parseStaticSceneGLB, parseAnimatedSceneGLB,
  type StaticSceneGLB, type AnimatedSceneGLB, type AnimatedSceneGLBOptions, type StaticSceneGLBOptions,
} from './gltf/gltf-static-scene.ts';
export {
  createTerraStaticGlbRenderer, validateTerraStaticGlbRendererScene, TerraStaticGlbRendererError,
  validateTerraStaticGlbRendererFormat, terraStaticRendererLinearToSrgbCpu,
  TERRA_STATIC_GLB_RENDERER_MAX_SCENE_TEXTURE_BYTES, TERRA_STATIC_GLB_RENDERER_MAX_SCENE_IMAGE_BYTES,
  type TerraStaticGlbRenderer, type TerraProgrammaticSceneState, type TerraStaticGlbRendererOptions, type TerraStaticLocalGltfLimits, type TerraStaticGlbRendererFrame, type TerraStaticGlbRendererStatus, type TerraStaticGlbRendererFormat,
  type TerraStaticGlbRendererDirectLight, type TerraStaticGlbRendererDirectFrameOptions, type TerraWorldSurfaceGiOptions,
  type TerraStaticGlbRendererInstance, type TerraStaticGlbRendererPickHit, type TerraStaticAlphaPickResult, type TerraStaticGlbRendererWorldBounds, type TerraStaticMorphBoundsResult, type TerraStaticMorphPixelPickResult,
  type TerraStaticGlbRendererGpuLodFrame, type TerraStaticGlbRendererGpuLodStatus, type TerraStaticGlbRendererFrameDiagnostics,
  type TerraDirectGpuTimingStatus, type TerraDirectGpuTimingSample, type TerraLodGpuTimingSample, type TerraLodPassGpuTimingSample, type TerraLodShadowPassGpuTimingSample,
} from './renderer/static/static-glb-renderer.ts';
export type {
  TerraStaticCpuTimingOptions, TerraStaticCpuTimingStatus, TerraStaticCpuFrameTimingSample,
  TerraStaticCpuFramePhase, TerraStaticRendererSetupPhase, TerraStaticRendererSetupTimingSample,
} from './renderer/static/static-renderer-cpu-timing.ts';
export {
  parseTexturedSceneGltfFiles, parseAnimatedSceneGltfFiles, resolveLocalGltfFilesToGlb, GltfLocalFilesError,
  type GltfLocalResourceFile, type GltfLocalFilesLimits,
  type ParseTexturedSceneGltfFilesOptions, type ParseAnimatedSceneGltfFilesOptions,
} from './gltf/gltf-local-files.ts';
export {
  resolveGltfFileListPackage, GltfFileListPackageError,
  type GltfPackageFile, type GltfPackageFileList, type GltfFileListPackageOptions, type ResolvedGltfFileListPackage,
} from './gltf/gltf-filelist-package.ts';
export {
  normalizeGltfMaterialParameters,
  type GltfMaterialParameters,
  type GltfMaterialParametersInput,
  type GltfPbrMetallicRoughness,
  type GltfPbrMetallicRoughnessInput,
  type GltfAlphaMode,
} from './materials/pbr.ts';
export {
  sampleAnimationSampler, prepareAnimationSampler, AnimationSamplingError,
  type AnimationSampler, type PreparedAnimationSampler,
  type AnimationInterpolation, type AnimationTargetPath,
} from './animation/animation.ts';
export { AnimationPlayer, AnimationPlayerError, type AnimationPlayerChannel, type AnimationPlayerOptions } from './animation/animation-player.ts';
export { prepareGltfAnimation, createGltfAnimationMixer, GltfAnimationError, type GltfAnimationMixer,
  type GltfAnimationClip, type GltfAnimationUpdateOptions, type GltfAnimationPreparationOptions } from './gltf/animation/gltf-animation.ts';
export { AnimationMixer, AnimationMixerError, type AnimationMixerTarget, type AnimationMixerChannel,
  type AnimationMixerClip, type AnimationMixerLayer, type AnimationMixerPose } from './animation/animation-mixer.ts';
export { prepareSceneAnimations } from './gltf/animation/gltf-animated-scene.ts';
export { readGltfSkins, computeSkinJointMatrices, GltfSkinError, type GltfSkin, type ImportedGltfSkins, type GltfNodeResolver } from './gltf/animation/gltf-skinning.ts';
export { createTerraGpuCrowd, TERRA_CROWD_PHASES, TERRA_CROWD_INSTANCE_FLOATS,
  type TerraCrowdAsset, type TerraCrowdDraw } from './gltf/animation/gltf-crowd-draw.ts';
export { parseSkinnedSceneGLB, GltfSkinnedSceneError, type GltfSkinnedSceneOptions, type GltfSkinnedPrimitive, type GltfSkinnedMeshInstance, type ImportedGltfSkinnedScene } from './gltf/animation/gltf-skinned-scene.ts';
export { skinVertexAttributesCpu, GltfCpuSkinningError, type GltfSkinAttributeAccessors, type CpuSkinnedVertexData } from './gltf/animation/gltf-cpu-skinning.ts';
export { createGltfComputeSkinningContext, GltfComputeSkinningError, type GltfComputeSkinningInput, type GltfComputeSkinningContext } from './gltf/animation/gltf-compute-skinning.ts';
export { createGltfGpuSkinningDeformer, validateGltfGpuSkinningSource, validateGltfGpuSkinningPose, GltfGpuSkinningError, type GltfGpuSkinningSource, type GltfGpuSkinningOptions, type GltfGpuSkinningDeformer } from './gltf/animation/gltf-skinning-gpu.ts';
export { createGltfIndirectSkinningDeformer, GltfIndirectSkinningError, type GltfIndirectSkinningSource, type GltfIndirectSkinningOptions, type GltfIndirectSkinningPassTimestamps, type GltfIndirectSkinningDeformer } from './gltf/animation/gltf-skinning-indirect.ts';
export { uploadImageBitmap, uploadImageBitmapWithMipmaps, createGltfSamplerDescriptor, type TerraTexture, type TerraTextureOptions, type TerraMipmappedTextureOptions, type GltfSamplerSettings } from './materials/texture.ts';
export { parseKtx2Basis, selectKtx2TranscodeTarget, estimateKtx2TextureBytes, uploadKtx2BasisTexture,
  KTX2_WEBGPU_FEATURES, Ktx2TextureError, type Ktx2BasisLimits, type Ktx2BasisTexture, type Ktx2GpuOptions,
  type Ktx2TranscodeTarget, type BasisTextureTranscoder } from './materials/ktx2.ts';
export { createTerraBasisTranscoder, type TerraBasisModule } from './materials/basis-transcoder.ts';
export {
  createTerraMaskAlphaMipChain, MAX_TERRA_MASK_ALPHA_MIP_TEXELS, TerraMaskAlphaMipError,
  type TerraMaskAlphaMipLevel, type TerraMaskAlphaMipOptions,
} from './materials/mask-alpha-mipmap.ts';
export { resolveGltfTextureImages, resolveGltfMaterialImages, GltfImageError, type GltfImageResolution, type GltfImageOptions,
  type GltfMaterialImageResolution, type GltfMaterialTextureImageDescriptor, type GltfBasisTextureImageDescriptor } from './gltf/gltf-images.ts';
export { resolveGltfMaterialDescriptors, GltfMaterialError, type GltfMaterialDescriptor, type GltfMaterialDescriptors } from './gltf/materials/gltf-materials.ts';
export {
  createGltfPbrMaterialTextureSet, resolveGltfPbrEffectiveTextureParameters,
  GltfPbrTextureGpuError, TERRA_GLTF_PBR_TEXTURE_GPU_DEFAULT_MAX_BYTES,
  type GltfPbrTextureGpuOptions, type GltfPbrTextureBinding, type GltfPbrMaterialTextureSet,
  type GltfPbrTextureSamples, type GltfPbrEffectiveTextureParameters,
} from './gltf/materials/gltf-pbr-texture-gpu.ts';
export {
  resolveGltfTextureTransform, transformGltfUv, prepareGltfTextureTransformGpuInputs,
  KHR_TEXTURE_TRANSFORM, TERRA_GLTF_TEXTURE_TRANSFORM_WGSL, GltfTextureTransformError,
  type GltfTextureTransformDocument, type GltfTextureTransformDescriptor, type GltfTextureTransformGpuInputs,
} from './gltf/materials/gltf-texture-transform.ts';
export {
  prepareGltfTextureTransformBinding, GltfTextureTransformBindingError,
  type GltfTextureTransformBinding,
} from './gltf/materials/gltf-texture-transform-binding.ts';
export {
  KHR_MATERIALS_IOR, gltfDielectricF0FromIor, resolveGltfIorMaterialDescriptors,
  TERRA_GLTF_IOR_WGSL, GltfIorMaterialError,
  type GltfIorMaterialDescriptor, type GltfIorMaterialDocument, type GltfIorMaterialDescriptors,
} from './gltf/materials/gltf-ior-materials.ts';
export {
  KHR_MATERIALS_EMISSIVE_STRENGTH, resolveGltfEmissiveStrengthDescriptors,
  gltfEmissiveStrengthToF32, gltfEmissiveSrgbToLinearRgb, evaluateGltfEmissiveRadiance,
  TERRA_GLTF_EMISSIVE_STRENGTH_WGSL, GltfEmissiveStrengthError,
  type GltfEmissiveStrengthDescriptor, type GltfEmissiveStrengthDocument,
  type GltfEmissiveStrengthDescriptors,
} from './gltf/materials/gltf-emissive-strength.ts';
export { parseTexturedSceneGLB, parseAnimatedTexturedSceneGLB, TexturedSceneError, type TexturedSceneGLB, type AnimatedTexturedSceneGLB, type TexturedSceneGLBOptions } from './gltf/gltf-textured-scene.ts';
export { determinant3x3, inverseTranspose3x3 } from './geometry/normal-transform.ts';
export { generateGltfTangents, GltfTangentGenerationError, type GltfTangentInput } from './gltf/gltf-tangents.ts';
export { selectMeshLod, LodSelectionError, type MeshLodLevel, type MeshLodSet, type LodBoundingSphere, type PerspectiveLodCamera, type MeshLodSelectionOptions, type MeshLodSelection } from './geometry/lod.ts';
export { clusterTriangleMesh, MeshClusterError, type MeshClusterOptions, type MeshClusterDescriptor, type MeshClusterResult } from './geometry/mesh-clusters.ts';
export { simplifyIndexedMesh as experimentalSimplifyIndexedMesh, MeshSimplifyError, type MeshSimplifyOptions, type MeshSimplifyResult } from './geometry/mesh-simplify.ts';
export { preparePositionLodSet, selectPreparedPositionLod, PositionLodPreparationError, type PreparedPositionLodSet, type PreparedPositionLodLevel, type SelectedPositionLod } from './geometry/mesh-lod-preparation.ts';
export { extractFrustumPlanes, classifySphere, classifyWorldAabb, type Frustum, type FrustumRelation } from './geometry/frustum.ts';
export { selectVisibleClusters, type ClusterVisibilityResult, type VisibleMeshCluster } from './geometry/cluster-visibility.ts';
export { buildClusterHierarchy, type ClusterHierarchy, type ClusterHierarchyNode } from './geometry/cluster-hierarchy.ts';
export { prepareClusterHierarchyVisibility, selectVisibleClustersHierarchically, type ClusterHierarchyVisibilityResult } from './geometry/cluster-hierarchy-visibility.ts';
export { prepareGltfClusterScene, GltfClusterSceneError, type GltfClusterSceneInput, type GltfClusterSceneOptions, type PreparedGltfClusterScene, type PreparedGltfInstanceCluster, type PreparedGltfPrimitiveClusters } from './gltf/gltf-cluster-scene.ts';
export { createClusterCullGpuResources, packClusterCullInputs, packFrustumPlanes, type ClusterCullGpuResources, type ClusterCullInput } from './geometry/cluster-cull-gpu.ts';
export { createClusterIndexCompactionResources, prepareCompactIndexLayout, ClusterIndexCompactionError, type ClusterIndexCompactionResources } from './geometry/cluster-index-compaction.ts';
export { createClusterIndexWorkgroupCompactionResources, type ClusterIndexWorkgroupCompactionResources } from './geometry/cluster-index-compaction-workgroup.ts';
export { TERRA_PBR_LIGHTING_WGSL, composeTerraPbrLightingShader } from './lighting/pbr-lighting.ts';
export { projectDiffuseEnvironmentSH, evaluateDiffuseIrradianceSH, evaluateLambertianEnvironmentRadiance, packDiffuseEnvironmentSHForGpu, type DiffuseEnvironmentSH } from './lighting/environment/diffuse-ibl.ts';
export { terraDiffuseIblShader } from './lighting/environment/diffuse-ibl-shader.ts';
export { projectTerraRgbeDiffuseEnvironment, TerraRgbeDiffuseError, type TerraRgbeDiffuseOptions } from './lighting/environment/rgbe-diffuse-ibl.ts';
export { TerraRgbeError, type TerraRgbeLimits } from './lighting/environment/rgbe.ts';
export { terraBloomCpu, validateTerraBloom, TerraBloomError, type TerraBloomOptions, type TerraBloomLimits, type TerraBloomResult } from './postprocess/bloom.ts';
export { parseGltfPunctualLights, inspectGltfExtensionSupport, KHR_LIGHTS_PUNCTUAL, GltfPunctualLightsError, type PunctualLightType, type PunctualSpot, type PunctualLight, type PunctualLightNodeBinding, type PunctualLightParseResult, type ExtensionSupport } from './gltf/lighting/gltf-punctual-lights.ts';
export { transformPunctualLightNode, PunctualLightTransformError, type PunctualLightWorldTransform } from './lighting/punctual-light-transform.ts';
export { evaluatePunctualLighting, PunctualLightingError, type PunctualLighting, type PunctualLightingResult, type DirectionalLighting, type PointLighting, type SpotLighting, type PunctualLightingBase, type LightingVec3 } from './lighting/punctual-lighting.ts';
export {
  createGltfPunctualLightGpuBuffer, prepareGltfPunctualLightGpuData,
  validateTerraGltfPunctualLightGpuCapacity, TerraGltfPunctualLightGpuError,
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES, TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES,
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_MAX_COUNT, TERRA_GLTF_PUNCTUAL_LIGHT_GPU_LAYOUT_VERSION,
  TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL,
  type TerraGltfPunctualLightGpuLimits, type TerraGltfPunctualLightGpuCapacity,
  type PreparedGltfPunctualLightGpuData, type TerraGltfPunctualLightGpuBuffer,
  type TerraGltfPunctualLightGpuStatus, type TerraGltfPunctualLightGpuKind,
} from './gltf/lighting/gltf-punctual-light-gpu.ts';
export {
  evaluateGltfPunctualPbrDirectSum, TerraGltfPunctualPbrError,
  TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS, TERRA_GLTF_PUNCTUAL_PBR_WGSL,
  TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX,
  type TerraGltfPunctualPbrMaterial, type TerraGltfPunctualPbrRgb,
} from './gltf/lighting/gltf-punctual-pbr.ts';
export {
  composeTerraGltfPunctualPbrViewerShader, createTerraGltfPunctualPbrRendererPipeline,
  TerraGltfPunctualPbrRendererError,
  type TerraGltfPunctualPbrPipelineOptions, type TerraGltfPunctualPbrSceneBuffers,
  type TerraGltfPunctualPbrFallback, type TerraGltfPunctualPbrLightingMode,
  type TerraGltfPunctualPbrSceneSelection, type TerraGltfPunctualPbrRendererPipeline,
} from './gltf/lighting/gltf-punctual-pbr-renderer.ts';
export {
  createTerraPunctualLightSceneController,
  type TerraPunctualLightSceneController, type TerraPunctualLightSceneControllerOptions,
  type TerraPunctualLightSceneControllerStatus, type TerraPunctualLightSceneFrame,
  type TerraPunctualLightSceneFrameOptions,
} from './gltf/lighting/gltf-punctual-light-scene-controller.ts';
export {
  createTerraPunctualLightViewerIntegration,
  TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  type TerraPunctualViewerModeState, type TerraPunctualViewerFrameInput,
  type TerraPunctualViewerFrame, type TerraPunctualLightViewerIntegration,
  type CreateTerraPunctualLightViewerIntegrationOptions,
} from './gltf/lighting/gltf-punctual-light-viewer-integration.ts';
export { morphVertexAttributesCpu, GltfMorphCpuError, type GltfMorphTargetAccessors, type GltfMorphAttributeAccessors, type CpuMorphedVertexData } from './gltf/animation/gltf-morph-cpu.ts';
export { createGltfGpuMorphDeformer, validateGltfGpuMorphSource, validateGltfGpuMorphWeights, GltfGpuMorphError, GltfGpuMorphStatus, type GltfGpuMorphTarget, type GltfGpuMorphSource, type GltfGpuMorphLimits, type ValidatedGltfGpuMorphSource, type GltfGpuMorphDeformer } from './gltf/animation/gltf-morph-gpu.ts';
export { prepareGltfGpuMorphPrimitive, GltfGpuMorphAdapterError, type GltfGpuMorphSelection, type GltfGpuMorphAdapterOptions, type PreparedGltfGpuMorphPrimitive } from './gltf/animation/gltf-morph-gltf-adapter.ts';
export { prepareGltfMorphWeightsChannel, GltfMorphWeightsAnimationError, type GltfMorphWeightsAnimationSelection, type PreparedGltfMorphWeightsChannel } from './gltf/animation/gltf-morph-weights-animation.ts';
export { createCursorWorldRay, invertWebGpuViewProjection, CursorRayError, type CursorRayInput, type CursorRayViewport, type WorldRay } from './interaction/cursor-ray.ts';
export { rayPickIndexedMesh, RayPickingError, type RayPickIndexedMeshInput, type RayPickHit } from './interaction/ray-picking.ts';
export { pickStaticScene, SceneRayPickingError, type StaticSceneRayPickInput, type StaticRayPickObject, type StaticSceneRayHit } from './interaction/scene-ray-picking.ts';
export { buildIndexedMeshBvh, intersectIndexedMeshBvh, MeshBvhError, type IndexedMeshBvh, type MeshBvhBuildOptions, type MeshBvhRayOptions, type MeshBvhHit } from './geometry/mesh-bvh.ts';
export { rayPickBvhInstance, MeshBvhInstanceError, type MeshBvhInstanceRayOptions, type MeshBvhInstanceHit } from './geometry/mesh-bvh-instance.ts';
export { pickBvhSceneAtCursor, MeshBvhScenePickingError, type StaticBvhInstance, type BvhScenePickInput, type BvhScenePickHit } from './geometry/mesh-bvh-scene-picking.ts';

// Standalone experimental GPU helpers. These do not compose into an integrated renderer.
export {
  SsaoGpuPass, validateSsaoGpuSize, computeSsaoGpuInputReference,
  type SsaoGpuLimits, type SsaoGpuSizePlan,
} from './postprocess/ssao-gpu.ts';
export { type SsaoInput, type SsaoOptions, TERRA_SSAO_MAX_PIXELS } from './postprocess/ssao.ts';
export {
  createTerraBloomGpuResources, TerraBloomGpuError,
  type TerraBloomGpuFormat, type TerraBloomGpuConfig, type TerraBloomGpuResources,
} from './postprocess/bloom-gpu.ts';
export {
  createEdgeAaGpuPass, validateEdgeAaGpuConfig, validateEdgeAaLdrPixels,
  EdgeAaGpuError, EDGE_AA_GPU_PARAMS_BYTES, EDGE_AA_GPU_RGBA_STRIDE_BYTES,
  type EdgeAaGpuConfig, type EdgeAaGpuValidatedConfig, type EdgeAaGpuLimits, type EdgeAaGpuPass,
} from './postprocess/edge-aa-gpu.ts';
export { type EdgeAaColorSpace, type EdgeAaOptions } from './postprocess/edge-aa.ts';
export {
  createGpuTimingProfiler, GpuTimingError,
  type GpuTimingStatus, type GpuTimingOptions, type GpuPassTiming, type GpuTimingResult, type GpuTimingProfiler,
} from './gpu/gpu-timing.ts';
export {
  createTerraPatchDiffuseGiGpuPass, validateTerraPatchGiGpuCapacity, TerraPatchGiGpuError,
  type TerraPatchGiGpuLimits, type TerraPatchGiGpuCapacity, type TerraPatchDiffuseGiGpuPass,
} from './gi/patch/patch-diffuse-gi-gpu.ts';
export {
  TERRA_PATCH_GI_MAX_PATCHES, TERRA_PATCH_GI_MAX_TRIANGLES,
  type TerraDiffusePatch, type TerraGiTriangle,
} from './gi/patch/patch-diffuse-gi.ts';
export {
  createTerraTemporalHistoryGpu, TerraTemporalHistoryGpuError,
  type TerraTemporalHistoryGpu, type TerraTemporalHistoryGpuConfig, type TerraTemporalHistoryCurrentBuffers,
} from './gi/temporal/gi-temporal-history-gpu.ts';
export {
  accumulateTerraTemporalRadiance,
  type TerraTemporalRadianceFrame, type TerraTemporalAccumulationInput,
  type TerraTemporalAccumulationOptions, type TerraTemporalAccumulationResult,
} from './gi/temporal/gi-temporal-accumulation.ts';
export {
  createTerraTemporalHistoryUvFromMotion, TERRA_TEMPORAL_REPROJECTION_MAX_PIXELS,
} from './gi/temporal/gi-temporal-reprojection.ts';
export {
  createTerraParticleSimulation, createTerraParticleEmitterSimulation,
  validateTerraParticleConfig, validateTerraParticleStep,
  TerraParticleError,
  type TerraParticle, type TerraParticleLimits, type TerraParticleSimulation, type TerraParticleEmitterSimulation,
  type TerraParticleEncodedStep,
} from './particles/particle-gpu.ts';
export {
  createTerraParticleCompactor, validateTerraParticleCompactionCapacity,
  TerraParticleCompactionError, type TerraParticleCompactionLimits, type TerraParticleCompactor,
} from './particles/particle-compaction.ts';
export {
  createTerraParticleEmitter, sampleTerraParticleSpawn, validateTerraParticleEmitterConfig,
  TerraParticleEmitterConfigError,
  type TerraEmitterVec3, type TerraEmitterRange, type TerraParticleEmitterConfig,
  type TerraPointEmitterConfig, type TerraSphereEmitterConfig, type TerraConeEmitterConfig,
  type TerraParticleSpawnSample, type TerraParticleEmitter,
} from './particles/particle-emitter-config.ts';
export {
  createTerraGltfParticleEmitterRuntime,
  TerraGltfParticleEmitterRuntimeError,
  TERRA_PARTICLE_RUNTIME_MAX_GLB_BYTES,
  TERRA_PARTICLE_RUNTIME_MAX_PENDING_GLB_BYTES,
  TERRA_PARTICLE_RUNTIME_MAX_PENDING_REPLACEMENTS,
  TERRA_PARTICLE_RUNTIME_MAX_RESIDENT_GPU_BYTES,
  type TerraGltfParticleEmitterRuntime,
  type TerraGltfParticleEmitterRuntimeOptions,
  type TerraGltfParticleEmitterRuntimeFrameOptions,
  type TerraGltfParticleEmitterRuntimeFrame,
  type TerraGltfParticleEmitterRuntimeStatus,
} from './gltf/gltf-particle-emitter-runtime.ts';
export {
  createTerraParticleBillboardRenderer,
  terraParticleBillboardStateBytes,
  TerraParticleBillboardRendererError,
  TERRA_PARTICLE_BILLBOARD_STATE_STRIDE,
  TERRA_PARTICLE_BILLBOARD_MAX_EMITTERS,
  TERRA_PARTICLE_BILLBOARD_MAX_PARTICLES,
  TERRA_PARTICLE_BILLBOARD_UNIFORM_BYTES,
  TERRA_PARTICLE_BILLBOARD_MAX_RADIUS,
  TERRA_PARTICLE_BILLBOARD_MAX_LINEAR_COLOR,
  type TerraParticleBillboardRenderer,
  type TerraParticleBillboardRendererOptions,
  type TerraParticleBillboardCamera,
  type TerraParticleBillboardAppearance,
  type TerraParticleBillboardColor,
  type TerraParticleBillboardVec3,
  type TerraParticleBillboardBlendMode,
  type TerraParticleBillboardRenderResult,
} from './particles/particle-billboard-renderer.ts';
export {
  createTerraParticleBillboardOwner,
  TerraParticleBillboardOwnerError,
  TERRA_PARTICLE_BILLBOARD_OWNER_MAX_EMITTERS,
  TERRA_PARTICLE_BILLBOARD_OWNER_MAX_PARTICLES,
  TERRA_PARTICLE_BILLBOARD_OWNER_MAX_ACTIVE_AND_CANDIDATE_GPU_BYTES,
  type TerraParticleBillboardOwner,
  type TerraParticleBillboardOwnerOptions,
  type TerraParticleBillboardOwnerFrameOptions,
  type TerraParticleBillboardOwnerFrame,
  type TerraParticleBillboardOwnerFactories,
} from './gltf/gltf-particle-emitter-billboard-owner.ts';
