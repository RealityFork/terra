import { createStaticRendererLodFrame, gpuLodDraws } from './static-renderer-lod-frame.ts';
import {
  createStaticRendererColorFrame, type StaticFrameDiagnosticsSink,
  type StaticPatchGiShadowReceiver, type WorldSurfaceGiSnapshot,
} from './static-renderer-color-frame.ts';
import { SCENE_BYTES, DIFFUSE_SH_BYTES, snapshotRendererFrame, snapshotStaticDirectionalLight, usesDirectMaterialWithoutDiffuseSh, usesExtendedDirectMaterial } from './static-renderer-frame-input.ts';
import {
  createStaticRendererScenePreparation, createPatchGiDraws,
  prepareCanonicalProgrammaticPatchGi, rebindProgrammaticGiCandidate,
} from './static-renderer-scene-preparation.ts';
import { defaultMaterial } from './static-renderer-material-rows.ts';
import { estimateStaticGlbCpuBytes } from './static-renderer-scene-budget.ts';
import { Node } from '../../scene/scene-graph.ts';
import { createStaticRendererMixedScene, mixedSceneModelStride, type TerraMixedSceneOptions, type TerraSceneAssetHandle, type TerraSceneAssetInput,
  type TerraSceneAssetAnimationClip, type TerraSceneInstanceChanges, type TerraSceneInstanceHandle } from './static-renderer-mixed-scene.ts';
import type { TerraSceneGpuPoseSource, TerraSceneGpuPoseBinding } from './static-renderer-gpu-poses.ts';
import { createStaticRendererSceneOwner, type WorldTile } from './static-renderer-scene-owner.ts';
import { createStaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import { matrixF32, orderedSceneDraws, packModel, prepareDrawModel } from './static-renderer-draw-model.ts';
import { encodeStaticDirectionalShadowDepth, recordStaticDirectionalShadowReceivers } from './static-renderer-directional-shadow-draws.ts';
import type { ActiveScene, DrawPrimitive, PatchGiDraw, PatchGiInputData, StaticLodGiState } from './static-renderer-state.ts';
import { createPatchGiLayouts } from './static-renderer-layouts.ts';
import { createStaticRendererSetup } from './static-renderer-setup.ts';
import type { ProgrammaticInstanceRecord, TerraProgrammaticInstanceHandle, TerraProgrammaticInstanceChanges, TerraProgrammaticSceneOptions } from '../../scene/programmatic-instances.ts';
import { TerraRenderTarget } from '../../gpu/render-target.ts';
import type { TerraSpriteLayers } from '../../scene/sprites.ts';
import type { TerraTerrainDraw } from '../../world/terrain/terrain-draw.ts';
import type { TerraCrowdDraw } from '../../gltf/animation/gltf-crowd-draw.ts';
import { createStaticRendererWorldGi, type TerraWorldGiBvhStatus } from './static-renderer-world-gi.ts';
import { createWorldGiMultiRangeOwner } from '../../gi/world/geometry/world-gi-bvh-multi-owner.ts';
import { createWorldGiSkyVisibility } from '../../gi/world/world-gi-sky-visibility-owner.ts';
import { createWorldGiScreenDonor } from '../../gi/world/world-gi-screen-donor.ts';
import { prepareWorldGiMaskDonorBatches } from '../../gi/world/world-gi-mask-donor-materials.ts';
import { createWorldGiSceneSource, createWorldGiMaskSceneSource, type WorldGiMaskSceneGeometry } from '../../gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import { createWorldGiMaskMaterialResolver } from '../../gi/world/world-gi-mask-scene-materials.ts';
import { prepareWorldGiReceiverSelection } from '../../gi/world/world-gi-receiver-selection.ts';
import { prepareWorldGiSparseTexturedRecords } from '../../gi/world/world-gi-sparse-textured-records.ts';
import { prepareWorldGiPullingProductionCandidate, type WorldGiPullingProductionCandidate, type WorldGiPullingProductionDraw } from '../../gi/world/world-gi-pulling-production-adapter.ts';
import { createWorldGiPullingLayout, createWorldGiPullingPipeline } from '../../gi/world/world-gi-pulling-pipeline.ts';
import { screenScopedSetup } from './static-renderer-screen-scopes.ts';
import { raceAbortThenLoss } from './static-renderer-abort-race.ts';
import type { WorldGiSceneSnapshotSource } from '../../gi/world/geometry/world-gi-bvh-scene-snapshot.ts';
import { prepareStaticWorldGiBounce } from './static-renderer-world-gi-bounce.ts';
import { prepareWorldGiBounceSamples } from './static-renderer-world-gi-samples.ts';
import { createStaticWorldGiGpu, type TerraWorldGiGpuDiagnostics } from './static-renderer-world-gi-gpu.ts';
import { createStaticWorldGiMultiGpu } from './static-renderer-world-gi-multi-gpu.ts';
import { createScreenDiffuseAttachmentOwner } from '../../gi/screen/screen-diffuse-attachments.ts';
import { createStaticScreenDiffuseSource } from './static-renderer-screen-diffuse-source.ts';
import { createStaticScreenDiffuseVisibility } from './static-renderer-screen-diffuse-visibility.ts';
import { submitStaticScreenFirstFrame } from './static-renderer-screen-first-frame.ts';
import { snapshotScreenDiffuseFrame, type ScreenDiffuseFrame } from '../../gi/screen/screen-diffuse-frame.ts';
import { validateScreenDiffuseFlatNormals, validateScreenDiffuseUniformModel } from '../../gi/screen/screen-diffuse-geometry.ts';
import { prepareViewerWorldGiTexturedGeometry } from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import { prepareTerraWorldGiTexturedRasterScene } from '../../gi/patch/patch-gi-pbr-raster.ts';
import { prepareWorldGiTexturedReceiverRecords } from '../../gi/world/world-gi-textured-receiver.ts';
import { snapshotWorldGiOriginalUv0 } from '../../gi/world/geometry/world-gi-original-uv-snapshot.ts';
import { snapshotWorldGiOriginalUvAsync } from '../../gi/world/geometry/world-gi-original-uv-async.ts';
import { snapshotWorldGiOriginalColors } from '../../gi/world/world-gi-original-color-async.ts';
import { prepareWorldGiSparseColorRecords } from '../../gi/world/world-gi-sparse-color-records.ts';
import { prepareWorldGiMixedDrawPlan } from '../../gi/world/world-gi-mixed-draw-plan.ts';
import { inspectWorldGiStaticSceneInventory } from '../../gi/world/world-gi-static-scene-inventory.ts';
import { createWorldGiResourceLedger, type WorldGiResourceLease } from '../../gi/world/world-gi-resource-ledger.ts';
import { prepareStaticLocalGltf } from './static-renderer-local-gltf.ts';
import { prepareWorldGiMaterialBatches } from './static-renderer-world-gi-materials.ts';
import { createStaticRendererProgrammaticMaterialUpdater } from './static-renderer-programmatic-material-update.ts';
import { validateProgrammaticMaterialGeometry, type TerraProgrammaticMaterialUpdate } from './static-renderer-programmatic-materials.ts';
import { snapshotTerraProgrammaticSceneUpdate, prepareTerraProgrammaticSceneUpdate, estimateTerraProgrammaticUpdateWorkspaceBytes, createProgrammaticStagedGiScene, estimateProgrammaticStagedGiWorkspaceBytes, type TerraProgrammaticSceneInput, type TerraProgrammaticSceneUpdate, type TerraProgrammaticLightBinding } from './static-renderer-programmatic-scene.ts';
import { createGltfAnimationMixer, type GltfAnimationMixer } from '../../gltf/animation/gltf-animation.ts';
import { AnimationMixerError, type AnimationMixerLayer } from '../../animation/animation-mixer.ts';
import { getTerraStaticRendererWorldBounds, type TerraStaticGlbRendererWorldBounds } from './static-renderer-world-bounds.ts';
import { prepareTerraStaticGltfLightsFromParsed } from './static-renderer-gltf-lights.ts';
import { transformPunctualLightNode } from '../../lighting/punctual-light-transform.ts';
import type { GltfLocalResourceFile, GltfLocalFilesLimits } from '../../gltf/gltf-local-files.ts';
import type { TerraMeshoptDecoderSource } from '../../gltf/gltf-meshopt.ts';
import type { TerraDracoDecoderSource } from '../../gltf/gltf-draco.ts';
import { pickTerraStaticRendererScene, type TerraStaticGlbRendererPickHit } from './static-renderer-picking.ts';
import type { TerraStaticAlphaPickResult } from './static-renderer-alpha-picking.ts';
import { createStaticRendererDepthTargetOwner } from './static-renderer-depth-target.ts';
import { prepareTerraStaticLodGiMapping, prepareTerraStaticCompactLodGiMapping } from './static-renderer-lod-gi-mapping.ts';
import { createTerraStaticLodGiResources, createTerraStaticCompactLodGiResources, type TerraStaticLodGiResources, type TerraStaticCompactLodGiResources } from './static-renderer-lod-gi-resources.ts';
import type { TerraHdrDistanceFog } from './static-renderer-hdr-tonemap.ts';
import type { TerraTextureBloomOptions } from '../../postprocess/bloom-texture.ts';
import type { CursorRayInput } from '../../interaction/cursor-ray.ts';
export type { TerraStaticAlphaPickResult } from './static-renderer-alpha-picking.ts';
export type { TerraStaticGlbRendererPickHit } from './static-renderer-picking.ts';
import { createTerraMorphBoundsReadback } from './static-renderer-morph-bounds.ts';
import { createTerraMorphPickOwner } from './static-renderer-morph-picking.ts';
import { createTerraCompactLodGiPipelines } from './static-renderer-compact-lod-gi-pipeline.ts';
import type { TerraDirectGpuTimingStatus } from './static-renderer-gpu-timing.ts';
import {
  disabledStaticRendererCpuTiming, measureStaticRendererSetup, type TerraStaticCpuTimingOptions, type TerraStaticCpuTimingStatus,
} from './static-renderer-cpu-timing.ts';
import {
  preflightStaticRendererOptions, resolveStaticRendererOptions, type StaticRendererConfig,
} from './static-renderer-options.ts';
export type { TerraDirectGpuTimingStatus, TerraDirectGpuTimingSample, TerraLodGpuTimingSample, TerraLodPassGpuTimingSample, TerraLodShadowPassGpuTimingSample } from './static-renderer-gpu-timing.ts';



import { packTerraStaticDiffuseSh } from './static-renderer-diffuse-sh.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import { KTX2_WEBGPU_FEATURES, type BasisTextureTranscoder } from '../../materials/ktx2.ts';
import { reserveTerraCanvas, terraGpuDeviceDescriptor } from '../../gpu/device.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import { composeStaticPatchGiDirectionalShadow, createTerraStaticDirectionalShadowResources, type TerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import { createTerraStaticMixedShadowResources } from './static-renderer-mixed-shadow.ts';
import { prepareTerraPunctualSpotShadowFrame, resolveTerraPunctualSpotShadowFrame } from '../../gltf/lighting/gltf-punctual-spot-shadow.ts';
import { bakeSurfaceGiSources, surfaceGiDrawKey, type StaticSurfaceGiOptions } from '../../gi/static-surface-bake.ts';
import { createWorldSurfaceGiLodStreams, SURFACE_GI_VERTEX_BYTES } from './static-renderer-world-surface-gi-lod.ts';
import { extractStaticGeometry } from '../../gi/scene-adapter.ts';
import type { StaticShadowClusterOptions, StaticShadowClusterSample } from './static-shadow-clusters.ts';
import { createTerraStaticShadowCasters, fitTerraStaticDirectionalShadow } from './static-renderer-shadow-casters.ts';
import { createTerraStaticMaskShadowScene } from './static-renderer-mask-shadow-scene.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
export { TerraStaticGlbRendererError } from './static-renderer-error.ts';

export {
  prepareTerraStaticGlbRendererIorClearcoatMaterialRows,
  prepareTerraStaticGlbRendererIorSpecularMaterialRows,
  prepareTerraStaticGlbRendererIorSpecularClearcoatMaterialRows,
} from './static-renderer-material-rows.ts';
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import {
  createTerraPatchGiPbrMultiLightSdrShader, createTerraPatchGiPbrMultiLightLinearShader,
  packTerraFrameDirectLights, packTerraPatchGiPbrDirectLights, snapshotTerraPatchGiPbrBridgeLightOptions,
  TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES, packTerraFrameDirectLightPrefix,
  type TerraPatchGiPbrBridgeFrame,
} from '../../gi/patch/patch-gi-pbr-bridge.ts';
import {
  createTerraStaticRendererPatchGiLightsBinding,
  type TerraStaticRendererPatchGiLightsBinding,
} from './static-renderer-patch-gi-lights.ts';
import type { ViewerPatchGiDirectLight } from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import type { TerraPatchGiGlbGpuFrameCoordinator } from '../../gi/patch/patch-gi-glb-gpu-frame-coordinator.ts';
import { createTerraStaticRendererGpuLodScene, type TerraStaticGpuLodReady } from './static-renderer-gpu-lod-scene.ts';
import type { ViewerHiZLodSceneDiagnostics } from '../../viewer/geometry/viewer-hiz-lod-scene-owner.ts';
export type { TerraStaticGlbRendererWorldBounds } from './static-renderer-world-bounds.ts';

export {
  estimateTerraStaticGlbRendererSceneBytes, validateTerraStaticGlbRendererScene,
} from './static-renderer-scene-budget.ts';
export type TerraStaticGlbRendererStatus = 'ready' | 'lost' | 'disposed';
/** Advisory camera-fit bounds of one committed deformed pose; not conservative GPU culling bounds. */
export type TerraStaticMorphBoundsResult =
  | { readonly state: 'ready'; readonly bounds: import('./static-renderer-world-bounds.ts').TerraStaticGlbRendererWorldBounds; readonly frameId: number; readonly poseRevision: number }
  | { readonly state: 'unavailable' | 'stale'; readonly reason: string };
/** Pixel query against one successfully committed morph+skin frame; no triangle intersection is implied. */
export type TerraStaticMorphPixelPickResult =
  | { readonly state: 'hit'; readonly instanceIndex: number; readonly nodeIndex: number; readonly meshIndex: number; readonly primitiveIndex: number; readonly frameId: number; readonly poseRevision: number }
  | { readonly state: 'miss'; readonly frameId: number; readonly poseRevision: number }
  | { readonly state: 'unavailable' | 'stale'; readonly reason: string };
export type TerraStaticGlbRendererFormat = 'rgba8unorm' | 'bgra8unorm';

export interface TerraStaticLocalGltfLimits extends GltfLocalFilesLimits {
  readonly bakedSurfaceGi?: StaticSurfaceGiOptions;
  readonly dracoDecoder?: TerraDracoDecoderSource;
  readonly basisTranscoder?: BasisTextureTranscoder;
  /** Prepare GPU cluster culling for this static scene's shadowed color pass. */
  readonly shadowClusters?: StaticShadowClusterOptions;
  /** Logical conversion byte-buffer workspace; defaults to 1 GiB and excludes JS/runtime overhead. */
  maxWorkspaceBytes?: number;
}

export interface TerraStaticGlbRendererOptions {
  /** Opt in to independently loaded static scene assets and editable instances. */
  readonly mixedScene?: TerraMixedSceneOptions;
  /** Render a resident cut of independently loaded static GLB tiles. */
  readonly worldStreaming?: true;
  /** Experimental geometry BVH only; does not enable indirect lighting. Logical cap includes scene reservations. */
  readonly worldGiBvh?: { readonly maxBytes: number; readonly maxPackedBytes: number; readonly alphaAwareMask?: { readonly uncertaintyBand:number }; readonly sceneAccounting?: { readonly documentAllowanceBytes:number; readonly decodeWorkspaceBytes:number; readonly rendererAllowanceBytes:number; readonly transientAllowanceBytes:number; readonly allowLargeAggregate?:true }; readonly screenFirst?: { readonly maxBytes: number }; readonly sparseReceivers?: { readonly maxSamples: number; readonly maxBytes: number; readonly diagnosticMetallic?: true; readonly largeWork?: true; readonly reasonDiagnostics?:true }; readonly multiRange?: { readonly maxTrianglesPerRange: number; readonly maxRanges: number; readonly maxGpuBuffers: number }; readonly temporal?: { readonly maxFrames: number } };
  /** Opt in to linear RGBA16F rendering followed by Reinhard and sRGB display conversion. */
  readonly outputColor?: 'hdr-reinhard';
  /** Import and render glTF transmission and volume with static HDR direct lighting and mixed shadows. */
  readonly transmission?: 'screen-space';
  /** Opt-in edge-aware postprocess fused into HDR output; not MSAA or TAA. */
  readonly hdrEdgeAa?: true;
  /** Exponential-squared haze from opaque depth, using the camera’s finite perspective clip planes. */
  readonly hdrDistanceFog?: TerraHdrDistanceFog;
  /** Immutable linear HDR bloom options; requires HDR output. */
  readonly hdrBloom?: TerraTextureBloomOptions;
  /** Logical bloom target cap including active, candidate and retired; default 128 MiB. */
  readonly maxHdrBloomBytes?: number;
  /** Logical cap including active, candidate and retired HDR targets; default 128 MiB. */
  readonly maxHdrTargetBytes?: number;
  /** Request optional GPU pass timestamps; sampleEvery defaults to 30. LOD shadow coverage requires both LOD and directionalShadow. */
  readonly gpuTiming?: { readonly sampleEvery?: number; readonly coverage?: 'lod-passes' | 'lod-passes-and-shadow' };
  /** Sample synchronous CPU frame spans and elapsed renderer setup operations. */
  readonly cpuTiming?: TerraStaticCpuTimingOptions;
  /** Default: caller controls canvas.width/height. CSS sizing requires externally constrained CSS dimensions. */
  readonly canvasSizing?: 'backing-store' | 'css-pixels';
  /** Opt in to static OPAQUE KHR_mesh_quantization POSITION/NORMAL decoding. */
  readonly meshQuantization?: 'position-normal';
  /** Opt in to bounded CPU alpha-aware cursor picking for supported static OPAQUE/MASK scenes. */
  readonly alphaPicking?: true;
  /** Opt in to static selected-scene KHR_lights_punctual; requires directLighting: 'bounded'. */
  readonly gltfPunctualLights?: true;
  /** Opt in to caller-driven core glTF node TRS clips; skinning and morphs require a separate supported path. */
  readonly animation?: 'trs';
  /** Opt in to GPU morph+skin PNT: one draw, or up to 16 selected instance/primitive draws. */
  readonly morphSkinPnt?: 'single-draw' | 'bounded-draws';
  /** Optional already-requested device, primarily useful to applications managing device policy. */
  readonly device?: GPUDevice;
  /** Optional context for tests or hosts that acquired the WebGPU context themselves. */
  readonly context?: GPUCanvasContext;
  /** SDR canvas target only; defaults to navigator.gpu.getPreferredCanvasFormat(). */
  readonly format?: TerraStaticGlbRendererFormat;
  /** Maximum source GLB bytes copied by each setScene call. Defaults to 64 MiB. */
  readonly maxInputBytes?: number;
  /** Maximum decoded and packed scene CPU estimate. Defaults to 256 MiB. */
  readonly maxSceneCpuBytes?: number;
  /** Maximum scene GPU resource estimate. Defaults to 256 MiB. */
  readonly maxSceneGpuBytes?: number;
  /** Maximum scene texture storage and decoded image bytes across all used material slots. Defaults to 128 MiB. */
  readonly maxSceneTextureBytes?: number;
  /** Maximum encoded bytes per PNG/JPEG image; defaults to 32 MiB. */
  readonly maxSceneImageBytes?: number;
  /** Maximum bytes retained by queued GLB snapshots and supplied local glTF Blobs. Conversion workspace is separate. Defaults to 64 MiB. */
  readonly maxPendingInputBytes?: number;
  /** Maximum mesh-instance/primitive indexed draws in one scene. Defaults to 100,000. */
  readonly maxDrawCount?: number;
  /**
   * Opt-in experimental one-bounce diffuse patch approximation. Capacity is
   * limited to 128 patches/surface samples and 256 blocker triangles; expanded
   * PBR geometry is capped at 32 KiB. Static, single-sided, untextured OPAQUE
   * triangles are supported. COLOR_0 is retained by direct PBR and averaged
   * linearly per triangle only for the GI patch albedo. There is no ambient fallback.
   * Omitted keeps the renderer baseline-only.
   */
  readonly patchGi?: {
    readonly radius: number;
    readonly minNormalDot?: number;
    readonly historyWeight?: number;
  };
  /** Opt in to directional shadows; caster and depth-map budgets are additional to scene budgets.
   * Caster budget defaults to 16 MiB, max 256 MiB subject to device limits. */
  readonly directionalShadow?: { readonly mapSize?: number; readonly maxCasterBytes?: number; readonly comparisonFilter?: 'nearest' | 'linear'; readonly bakedSurfaceGi?: true };
  /** Opt in to one imported spot shadow alongside the explicit directional light. Default spot map size is 256. */
  readonly spotShadow?: { readonly mapSize?: number };
  /** Opt in to approximate receiver-plane correction with explicit integer PCF loads. */
  readonly directionalShadowFilter?: 'receiver-plane-pcf';
  /** Opt in to UV transforms; pbr-uv1 supports static OPAQUE base-color/normal/occlusion TEXCOORD_1. */
  readonly textureTransform?: 'base-mr-uv0' | 'pbr-uv0' | 'pbr-uv1';
  /** Opt in to experimental GPU LOD on compatible static scenes; Hi-Z occlusion is currently disabled. */
  readonly gpuLod?: true;
  /** Experimental bounded source patch GI with GPU LOD; requires both gpuLod and patchGi. */
  readonly gpuLodPatchGi?: true;
  /** Experimental opt-in: compact LOD-selected instances into one indirect draw per level and winding. */
  readonly gpuLodCompaction?: true;
  /** Reserved experimental flag; Hi-Z occlusion is currently disabled and no occluders are used. */
  readonly gpuLodSelectedDepth?: true;
  /** Additional GPU LOD allocation estimate cap, including sampled readback; defaults to 256 MiB. */
  readonly maxGpuLodBytes?: number;
  /** Separate logical CPU snapshot workspace cap for compact LOD or LOD with GI; defaults to 2 MiB. */
  readonly maxGpuLodCpuSnapshotBytes?: number;
  /** GPU LOD draw cap, 1–4096; defaults to 2048 and remains subject to device and memory limits. */
  readonly maxGpuLodDrawCount?: number;
  /** Opt in to bounded configurable direct lights on baseline and enabled factor-only extension materials. */
  readonly directLighting?: 'bounded';
  /** Select the direct KHR_materials_ior / KHR_materials_clearcoat route for selected OPAQUE draws. */
  readonly iorClearcoat?: 'factor-only-direct' | 'textured-direct';
  /** Import glTF sheen color and roughness for static directly lit fabrics. */
  readonly sheen?: 'textured-direct';
  /** Combine textured specular, sheen, and clearcoat on the same static directly lit material. */
  readonly layeredMaterials?: 'textured-direct';
  /** Import glTF anisotropic roughness with an authored tangent frame on static metallic-roughness materials. */
  readonly anisotropy?: 'textured-direct';
  /** Import glTF thin-film iridescence strength, IOR, and thickness on static metallic-roughness materials. */
  readonly iridescence?: 'textured-direct';
  /** Select the factor-only or textured KHR_materials_ior / KHR_materials_specular direct path. */
  readonly iorSpecular?: 'factor-only-direct' | 'textured-direct';
  /** Opt in to the composed 208-byte factor-only IOR + specular + clearcoat direct route. */
  readonly iorSpecularClearcoat?: 'factor-only-direct';
}

export interface TerraStaticGlbRendererFrame {
  /** Column-major view-projection matrix. */
  readonly viewProjectionMatrix: ArrayLike<number>;
  readonly cameraPosition: readonly [number, number, number];
  /** Optional double-precision world origin for a world-streaming frame. Camera and lights use coordinates relative to it. */
  readonly worldOrigin?: readonly [number, number, number];
  /** Optional solid linear HDR background; it is not environment lighting. */
  readonly backgroundColorLinear?: readonly [number, number, number];
}

/** One selected mesh instance; indices are stable only until the scene is replaced. */
export interface TerraStaticGlbRendererInstance {
  readonly instanceIndex: number;
  readonly sceneInstanceHandle?: TerraSceneInstanceHandle;
  readonly programmaticHandle?: TerraProgrammaticInstanceHandle;
  readonly nodeIndex: number;
  readonly meshIndex: number;
  /** Copy of the current effective column-major world matrix. */
  readonly worldMatrix: Float32Array;
}

export interface TerraStaticGlbRendererGpuLodFrame {
  readonly viewFromWorld: ArrayLike<number>;
  readonly projectionFromView: ArrayLike<number>;
  readonly cameraPosition: readonly [number, number, number];
  readonly timestampSeconds: number;
  readonly verticalFovRadians: number;
  readonly nearPlane: number;
  readonly pixelTolerance: number;
}

export interface TerraStaticGlbRendererGpuLodStatus {
  readonly state: 'disabled' | 'idle' | 'preparing' | 'ready' | 'fallback' | 'lost' | 'disposed';
  readonly reason: string | null;
  /** Unique primitives kept at source by the work limit, or null until preparation completes. */
  readonly workBudgetSourceOnlyPrimitiveCount: number | null;
}

/** Snapshot of the latest submitted color pass, excluding depth and compute work. */
export interface TerraStaticGlbRendererFrameDiagnostics {
  /** Monotonically increasing submission token; gaps can occur after failed encodes. */
  readonly frameId: number;
  readonly mode: 'direct' | 'direct-fallback' | 'gpu-indirect' | 'patch-gi' | 'directional-shadow' | 'mixed-shadow';
  /** Color draw commands recorded, including indirect commands with zero GPU instance count. */
  readonly colorDrawCalls: number;
  /** Actual instanced draw calls in the mixed-scene color pass. */
  readonly instancedBatchCount?: number;
  /** GPU compaction selected the submitted instances. Exact triangle counts require readback. */
  readonly mixedFrustumCulling?: true;
  /** Source caster submissions in a mixed scene, zero when its shadow map was reused. */
  readonly mixedShadowCasterDrawCalls?: number;
  /** Source triangle count summed per selected primitive instance, before GPU visibility or LOD. */
  readonly sourceTriangleInstances: number;
  /** Direct color triangles submitted, or null for GPU-gated draws (see gpuLodSample for LOD). */
  readonly submittedTriangleInstances: number | null;
  /** Number of streamed tiles rendered through GPU LOD commands, when requested. */
  readonly worldLodTileCount?: number;
  /** Number of streamed tiles in the directional shadow caster cut. */
  readonly worldShadowCasterTileCount?: number;
  readonly worldSurfaceGiTileCount?: number;
  /** Latest matching asynchronous LOD sample; may describe an earlier indirect frame. */
  readonly gpuLodSample: ViewerHiZLodSceneDiagnostics | null;
}

export interface TerraStaticGlbRendererPatchGiStatus {
  readonly state: 'idle' | 'ready' | 'unsupported' | 'lost' | 'disposed';
  readonly reason: string | null;
  readonly patchCount: number;
}

/** Linear RGB point intensity, directional irradiance, or spot color/intensity source. */
export type TerraStaticGlbRendererDirectLight = ViewerPatchGiDirectLight;

export interface TerraStaticGlbRendererDirectFrameOptions {
  /** Feathered visibility cutout for scene instances explicitly marked for it. */
  readonly cameraCutout?: import('./static-renderer-camera-cutout.ts').TerraStaticCameraCutout;
  /** Redirect display output to a surface on the same device and format. */
  readonly target?: TerraRenderTarget;
  /** Depth-tested world billboards and display-space HUD sprites. */
  readonly sprites?: TerraSpriteLayers;
  /** Independently timed clips for this standalone morph+skin draw. Omitting layers uses the selected clip. */
  readonly morphSkinLayers?: readonly AnimationMixerLayer[];
  /** Borrowed opaque terrain drawn into the regular color and depth attachments. */
  readonly terrain?: TerraTerrainDraw;
  /** Borrowed GPU-animated instanced crowd for the direct color pass. */
  readonly crowd?: TerraCrowdDraw;
  /** Up to sixteen raster sources within the device's storage limit; an empty array produces no direct light. */
  readonly directLights?: readonly TerraStaticGlbRendererDirectLight[];
  /** Single shadow-casting sun for a mixed scene. Use directLights to add other sources. */
  readonly directionalShadow?: NonNullable<TerraStaticGlbRendererDirectFrameOptions['worldDirectionalShadow']> & {
    /** Explicit mixed scene shadow coverage. Useful when a large ground mesh surrounds a small play area. */
    readonly coverage?: { readonly center: readonly [number, number, number]; readonly radius: number };
  };
  /** Single sun for a prepared world-streaming renderer. Mutually exclusive with directLights. */
  readonly worldDirectionalShadow?: {
    readonly direction: readonly [number, number, number];
    readonly radiance: readonly [number, number, number];
  };
  /** Select a view of the matching streamed GI bake. Defaults to combined. */
  readonly worldSurfaceGi?: 'combined' | 'direct' | 'indirect';
}

export interface TerraWorldSurfaceGiOptions {
  readonly receivers: readonly string[];
  /** Additional resident tiles included in ray traversal, regardless of the color or shadow cuts. */
  readonly donors?: readonly string[];
  readonly sun: NonNullable<TerraStaticGlbRendererDirectFrameOptions['worldDirectionalShadow']>;
  readonly skylight?: StaticSurfaceGiOptions['skylight'];
  readonly work?: StaticSurfaceGiOptions['work'];
  /** Keep a compatible resident snapshot until the replacement is ready. */
  readonly keepPrevious?: true;
  readonly signal?: AbortSignal;
}

export interface TerraStaticGlbRendererPatchGiFrameOptions {
  /** Legacy singular form, mutually exclusive with directLights. */
  readonly directLight?: ViewerPatchGiDirectLight;
  /** Same canonical sources drive direct PBR and the one-bounce GI solver. */
  readonly directLights?: readonly ViewerPatchGiDirectLight[];
  readonly seed?: number;
}

export interface TerraProgrammaticSceneState {
  readonly sceneGeneration: number;
  readonly poseRevision: number;
  readonly nodes: readonly { readonly nodeIndex: number; readonly parentIndex: number | null; readonly localMatrix: Float32Array }[];
  readonly lights: readonly (TerraProgrammaticLightBinding & { readonly lightIndex: number })[];
}

export interface TerraStaticGlbRenderer {
  readonly device: GPUDevice;
  /** The caller owns the returned texture surface. */
  createRenderTarget(width: number, height: number): TerraRenderTarget;
  readonly status: TerraStaticGlbRendererStatus;
  readonly patchGiStatus: TerraStaticGlbRendererPatchGiStatus;
  /** Experimental geometry BVH status; this is not GI or a radiance result. */
  readonly worldGiStatus: TerraWorldGiBvhStatus;
  /** Aggregate logical reservations; allowances are configured, not physical measurements. */
  readonly worldGiAccountingStatus: Readonly<{maxBytes:number;totalBytes:number;ownerCount:number;phases:Readonly<{candidate:number;active:number;retired:number}>}> | null;
  /** Partial logical scene inventory; missing categories prohibit using it as an admission budget. */
  readonly worldGiSceneInventory: Readonly<{state:'partial';sceneGeneration:number;knownCpuBytes:number;knownGpuBytes:number;gpuEstimateBytes:number;missing:readonly string[]} | {state:'unavailable';reason:string}>;
  prepareWorldGiScene(): Promise<void>;
  /** Borrow a ready MASK-aware immutable scene BVH for sky visibility. Caller owns the returned GPU resources and must dispose them. */
  createWorldSkyVisibility(records:GPUBuffer,count:number,limits:{maxBytes:number;maxDispatches:number;worldBounce?:boolean;closestHitPruning?:boolean;skyDonorBounce?:boolean}):Promise<Awaited<ReturnType<typeof createWorldGiSkyVisibility>>>;
  /** Experimental per-triangle world-ray bounce; requires patchGi and a ready world GI BVH. Performs GPU readback. */
  renderWithWorldGiBounce(frame: TerraStaticGlbRendererFrame, light: { readonly directionToLight: readonly [number, number, number]; readonly irradiance: readonly [number, number, number] }): Promise<void>;
  /** Prepare an experimental GPU-only bounce owner; scene changes require re-preparation. */
  prepareWorldGiBounceGpu(): Promise<void>;
  /** Submit without waiting for status readback. Coverage remains unknown until sampled diagnostics arrive. */
  renderWithWorldGiBounceGpu(frame: TerraStaticGlbRendererFrame, light: { readonly directionToLight: readonly [number, number, number]; readonly irradiance: readonly [number, number, number] }): void;
  /** Experimental single-BVH Lambertian screen-first/world-fallback path. Screen tracing is approximate; it is not the full PBR direct-light model. Coverage and sampled branch counts are asynchronous. */
  renderWithScreenFirstWorldGiGpu(frame: ScreenDiffuseFrame, light: { readonly directionToLight: readonly [number,number,number]; readonly irradiance: readonly [number,number,number] }, trace: { readonly stepLength:number; readonly thickness:number; readonly maxSteps:number }): void;
  /** Retire prepared GPU bounce resources; call prepareWorldGiBounceGpu again after a viewport change. */
  resetWorldGiBounceGpu(): Promise<void>;
  /** Selected/total triangle-instance counts; visible pixel coverage is unknown. */
  readonly worldGiSparseCoverage: Readonly<{totalTriangles:number;selectedTriangles:number;unselectedTriangles:number;visibleCoverage:'unknown';materialModel?:'lambert-base-times-one-minus-metallic';normalModel?:'geometric-approximation';normalMappedMaterialsIgnored?:number;totalOpaqueTriangles?:number;unsupportedOpaqueTriangles?:number;excludedBlendDraws?:number}> | null;
  readonly worldGiBounceDiagnostics: TerraWorldGiGpuDiagnostics | null;
  readonly gpuLodStatus: TerraStaticGlbRendererGpuLodStatus;
  /** Last asynchronous, explicitly scoped GPU pass sample; unavailable does not prevent rendering. */
  readonly gpuTimingStatus: TerraDirectGpuTimingStatus;
  /** Synchronous CPU spans for a sampled frame and the latest elapsed setup operations. */
  readonly cpuTimingStatus: TerraStaticCpuTimingStatus;
  /** Latest asynchronous indirect-command sample, when available. */
  readonly gpuLodDiagnostics: ViewerHiZLodSceneDiagnostics | null;
  /** Immutable snapshot of the latest submitted color frame, or null after scene/lifecycle reset. */
  readonly lastFrameDiagnostics: TerraStaticGlbRendererFrameDiagnostics | null;
  /** Indexed draw count for the current selected scene; useful for minimal host diagnostics. */
  readonly activeDrawCount: number;
  /** Clip snapshots for the selected scene; duration is the last key time in seconds. */
  readonly animations: readonly { readonly index: number; readonly startTime: number; readonly duration: number }[];
  readonly animationState: { readonly clipIndex: number | null; readonly playing: boolean; readonly elapsedSeconds: number; readonly loop: boolean };
  /** Select a clip and sample its start; null restores the imported pose. */
  selectAnimation(index: number | null, options?: { readonly loop?: boolean }): Promise<void>;
  /** Pause or resume the selected clip; advancement is explicitly caller-driven. */
  setAnimationPlaying(playing: boolean): Promise<void>;
  /** Sample elapsed seconds from clip start, independent of play/pause state. */
  sampleAnimation(elapsedSeconds: number): Promise<void>;
  /** Apply one independently timed weighted TRS pose and pause single-clip playback. */
  mixAnimations(layers: readonly AnimationMixerLayer[]): Promise<void>;
  /** Apply a smooth TRS crossfade at caller-supplied progress in [0, 1]. */
  crossfadeAnimations(from: readonly AnimationMixerLayer[], to: readonly AnimationMixerLayer[], progress: number): Promise<void>;
  /** Advance elapsed seconds only while playing. */
  advanceAnimation(deltaSeconds: number): Promise<void>;
  /** Selected single morph+skin clip, or null for other scenes. */
  readonly morphSkinClip: { readonly index: number; readonly startTime: number; readonly duration: number } | null;
  /** Available morph+skin clips; source indices are stable until scene replacement. */
  readonly morphSkinClips: readonly { readonly index: number; readonly startTime: number; readonly duration: number }[];
  /** Select a clip atomically and reset its elapsed time; the pose is drawn on the next render. */
  selectMorphSkinClip(index: number): Promise<void>;
  /** Set elapsed time and looping for the selected clip; sampling occurs on the next deformed render. */
  setMorphSkinTime(elapsedSeconds: number, options?: { readonly loop?: boolean }): Promise<void>;
  /** Parse a self-contained GLB with OPAQUE, MASK or baseline BLEND materials. */
  setScene(glb: ArrayBuffer | Uint8Array | undefined, sceneIndex?: number,
    options?: { readonly meshoptDecoder?: TerraMeshoptDecoderSource; readonly dracoDecoder?: TerraDracoDecoderSource; readonly basisTranscoder?: BasisTextureTranscoder }): Promise<void>;
  /** Prepare one static asset without replacing or changing the current instances. */
  loadSceneAsset(id: string, input: TerraSceneAssetInput, options?: { readonly signal?: AbortSignal }): Promise<TerraSceneAssetHandle>;
  /** Publish create, transform and removal operations together. Returns handles for the creates in input order. */
  getSceneAssetAnimationClips(handle: TerraSceneAssetHandle): readonly TerraSceneAssetAnimationClip[];
  /** Copy of a uniquely named node transform relative to the imported asset root, at its authored pose. */
  getSceneAssetNodeTransform(handle: TerraSceneAssetHandle, name: string): Float32Array | null;
  applySceneInstanceChanges(changes: TerraSceneInstanceChanges): readonly TerraSceneInstanceHandle[];
  /** Drive ordinary rigid instances from GPU translations and uniform scales in handle order. */
  bindSceneInstanceGpuPoses(handles: readonly TerraSceneInstanceHandle[], source: TerraSceneGpuPoseSource): Promise<TerraSceneGpuPoseBinding>;
  /** Release an asset once all its instances have been removed. */
  releaseSceneAsset(handle: TerraSceneAssetHandle): Promise<void>;
  /** Prepare one independent GLB resource while the current world cut remains visible. */
  loadWorldTile(id: string, glb: ArrayBuffer | Uint8Array, options?: {
    readonly sceneIndex?: number; readonly signal?: AbortSignal;
    /** Double-precision translation of the tile's local GLB coordinate system. */
    readonly origin?: readonly [number, number, number];
  }): Promise<void>;
  /** Build optional Nanite Lite levels for a resident tile; its source geometry remains renderable. */
  prepareWorldTileLod(id: string): Promise<{ readonly state: 'ready' } | { readonly state: 'fallback'; readonly reason: string }>;
  /** Render the world cut with per-tile GPU LOD, using source draws wherever reduced levels are unavailable. */
  renderWorldWithGpuLod(frame: TerraStaticGlbRendererGpuLodFrame & Pick<TerraStaticGlbRendererFrame, 'worldOrigin'>,
    options?: TerraStaticGlbRendererDirectFrameOptions): void;
  /** Prepare one reusable directional shadow map for streamed tiles. */
  prepareWorldDirectionalShadows(): Promise<void>;
  /** Set a separate resident caster cut. Undefined follows the visible world cut. */
  setWorldShadowCut(ids?: readonly string[]): void;
  /** Bake a bounded static surface GI snapshot for an explicit set of resident tiles. */
  bakeWorldSurfaceGi(options: TerraWorldSurfaceGiOptions): Promise<{ readonly gpuBytes: number; readonly triangleCount: number }>;
  /** Drop the current snapshot and cancel an in-flight bake. */
  clearWorldSurfaceGi(): void;
  /** Publish an ordered cut of resident tile IDs for the next render. */
  setWorldRenderCut(ids: readonly string[]): void;
  /** Retire a tile outside the current cut after its GPU use completes. */
  releaseWorldTile(id: string): Promise<void>;
  /** Snapshot and atomically install a static OPAQUE programmatic PBR scene. */
  setProgrammaticScene(scene: TerraProgrammaticSceneInput, options?: TerraProgrammaticSceneOptions): Promise<void>;
  /** Atomically change extra instances registered against the active programmatic scene's asset catalog. */
  applyProgrammaticInstanceChanges(changes: TerraProgrammaticInstanceChanges): readonly TerraProgrammaticInstanceHandle[];
  /** Copied programmatic node and light state, or null for another source. */
  getProgrammaticSceneState(): TerraProgrammaticSceneState | null;
  /** Apply a detached partial pose/light snapshot in frame-queue order. Await before synchronous rendering. */
  updateProgrammaticScene(update: TerraProgrammaticSceneUpdate): Promise<void>;
  /** Replace material factors or UV0 textures on the current scene without replacing meshes or instances. */
  updateProgrammaticMaterials(update: TerraProgrammaticMaterialUpdate): Promise<void>;
  /** Resolve local .gltf and supplied Blob resources, then atomically replace the scene. Conversion workspace is separate from maxPendingInputBytes. */
  setSceneFromGltf(gltfFile: Blob, resourceFiles: readonly GltfLocalResourceFile[], limits?: TerraStaticLocalGltfLimits, sceneIndex?: number): Promise<void>;
  /** Set 9 interleaved RGB raw-radiance SH coefficients in Terra's Y-up basis, or null to disable diffuse IBL. Await before synchronous render. */
  setDiffuseEnvironmentSH(coefficients: Float32Array | Float64Array | null): Promise<void>;
  /** Query the nearest OPAQUE source triangle in world space; MASK, BLEND and morph+skin are rejected. */
  pickRay(origin: ArrayLike<number>, direction: ArrayLike<number>): TerraStaticGlbRendererPickHit | null;
  /** Approximate CPU alpha at a cursor ray; returns unsupported for unsupported scenes/samplers. */
  pickAlphaAtCursor(input: CursorRayInput): Promise<TerraStaticAlphaPickResult>;
  /** Snapshot selected mesh instances in scene order. For morph+skin, worldMatrix is from the last submitted pose. */
  getInstances(): readonly TerraStaticGlbRendererInstance[];
  /** Conservative world AABB of source geometry at current TRS/overrides; morph+skin is unsupported. */
  getSceneWorldBounds(): TerraStaticGlbRendererWorldBounds | null;
  /** Read back the last rendered morph+skin pose for camera fitting; one request may be pending. */
  getMorphSkinWorldBounds(options?: { readonly maxReadbackBytes?: number }): Promise<TerraStaticMorphBoundsResult>;
  /** Pick an object at a backing-store pixel, with a top-left origin, from the last committed morph+skin frame. */
  pickMorphSkinPixel(pixel: { readonly x: number; readonly y: number }): Promise<TerraStaticMorphPixelPickResult>;
  /**
   * Set one instance's affine invertible world matrix; undefined restores its
   * imported transform. Descendants and other instances are unaffected.
   * Active overrides disable patch GI and cause GPU LOD to rebuild its bounds.
   */
  setInstanceWorldTransform(instanceIndex: number, matrix?: ArrayLike<number>): Promise<void>;
  /**
   * Draw the current static OPAQUE/MASK scene with its base-color, metallic-roughness,
   * and tangent-space normal maps when present. Occlusion affects enabled diffuse
   * IBL only and never darkens direct lighting. Without directLights, opted-in imported glTF lights
   * are used when present; otherwise the historical fixed point light is used. A supplied list requires directLighting: 'bounded'; opted-in
   * factor-only extension materials use their corresponding bounded-light shader.
   */
  render(frame: TerraStaticGlbRendererFrame, options?: TerraStaticGlbRendererDirectFrameOptions): void;
  /** Prepare the HDR attachment for the current canvas size; call after resizing. */
  prepareHdrTarget(): Promise<void>;
  /** Set a finite HDR exposure multiplier in [0, 64]; await before synchronous render. */
  setHdrExposure(value: number): Promise<void>;
  /**
   * Render one shadowed directional source, or direct fallback with an explicit reason.
   * Direction points from the surface toward the light; radiance is linear RGB.
   * OPAQUE and supported MASK geometry casts shadows; BLEND surfaces receive
   * shadows but do not cast them, and retain approximate primitive-center sorting.
   */
  renderWithDirectionalShadow(frame: TerraStaticGlbRendererFrame, light: {
    readonly direction: readonly [number, number, number];
    readonly radiance: readonly [number, number, number];
  }, options?: {
    readonly bakedSurfaceGi?: 'full' | 'indirect';
    readonly shadowClusters?: { readonly projectionScalePixels: number; readonly errorPixels: number };
    /** Asynchronous color triangle count and optional GPU span including shadows and postprocessing. */
    readonly onShadowClusterSample?: (sample: StaticShadowClusterSample)=>void;
    /**
     * Called synchronously after all supported OPAQUE/MASK casters have been
     * encoded, before the main scene pass. All GPU handles are borrowed for
     * this encoder only; do not retain them or submit a separate encoder.
     * Throw to discard the frame. BLEND is excluded from caster coverage.
     */
    readonly encodeAfterShadow?: (encoder:GPUCommandEncoder, frame:Readonly<{
      sceneGeneration:number;frameRevision:number;lightViewProjection:Float32Array;width:number;height:number;
      direction:readonly number[];radiance:readonly number[];receiverBias:number;
      depthView:GPUTextureView;comparisonSampler:GPUSampler;mapSize:number;
      compositeFormat:GPUTextureFormat;
      materialLayout:GPUBindGroupLayout;modelLayout:GPUBindGroupLayout;
      draws:readonly Readonly<{vertex:GPUBuffer;index:GPUBuffer;indexCount:number;
        materialGroup:GPUBindGroup;modelGroup:GPUBindGroup;
        alphaMode:'OPAQUE'|'MASK';doubleSided:boolean;mirrored:boolean}>[];
    }>)=>void;
    /** Encode a linear additive fullscreen draw after OPAQUE/MASK, before BLEND.
     * Only available with an HDR or sRGB scene attachment. Synchronous only. */
    readonly drawIndirect?: (pass:GPURenderPassEncoder)=>void;
  }): Promise<{ readonly mode: 'shadow' | 'direct-fallback'; readonly reason: string | null;
    readonly clusters?: { readonly active: boolean; readonly lodDraws: number; readonly reason: string | null } }>;
  /** Render directional and spot shadows for OPAQUE GLB materials, including glass receivers on the HDR path. */
  renderWithMixedShadows(frame: TerraStaticGlbRendererFrame, light: {
    readonly direction: readonly [number, number, number];
    readonly radiance: readonly [number, number, number];
  }, options: {
    readonly spotNodeIndex: number;
    /** Frame-local light pose (column-major, forward is -Z). Leaves the glTF nodes and cached casters intact. */
    readonly spotWorldMatrix?: ArrayLike<number>;
  }): Promise<{ readonly mode: 'mixed-shadow' | 'direct-fallback'; readonly reason: string | null }>;
  /** Render GPU LOD with a single directional shadow from source geometry; source and reduced silhouettes can differ. */
  renderWithGpuLodAndDirectionalShadow(frame: TerraStaticGlbRendererGpuLodFrame, light: {
    readonly direction: readonly [number, number, number]; readonly radiance: readonly [number, number, number];
  }): Promise<{ readonly mode: 'gpu-indirect-shadow' | 'shadow-fallback' | 'direct-fallback'; readonly reason: string | null;
    readonly occluderDepthMode?: 'disabled'; readonly compacted?: true; readonly shadowCasterGeometry?: 'source' }>;
  /** Render bounded patch GI with GPU LOD, optionally shadowing the supplied sun from source geometry. */
  renderWithGpuLodAndPatchGi(frame: TerraStaticGlbRendererGpuLodFrame, options?: TerraStaticGlbRendererPatchGiFrameOptions & {
    /** Added to the shared GI and direct-light packet, ahead of any other lights. */
    readonly directionalShadow?: { readonly direction: readonly [number, number, number]; readonly radiance: readonly [number, number, number] };
  }): Promise<{ readonly mode: 'gpu-indirect-gi' | 'gi-fallback'; readonly reason: string | null; readonly occluderDepthMode?: 'disabled'; readonly compacted?: true; readonly shadowCasterGeometry?: 'source' }>;
  /** Render an opt-in GPU LOD frame; occluderDepthMode is disabled until conservative bounds are proven. */
  renderWithGpuLod(frame: TerraStaticGlbRendererGpuLodFrame): Promise<{ readonly mode: 'gpu-indirect' | 'direct-fallback'; readonly reason: string | null; readonly occluderDepthMode?: 'selected-lod' | 'source-only' | 'disabled'; readonly compacted?: true }>;
  /**
   * Runs the bounded one-bounce diffuse approximation for the selected scene,
   * then consumes its exact per-triangle output in the PBR pass. No CPU readback
   * occurs; calls serialize because the coordinator reuses its output buffer.
   * Accepts up to 8 point, directional, or spot sources within a 400-byte packed
   * packet; at most 6 all-spot sources fit. The optional seed is forwarded, but
   * this renderer currently configures a full solve, so it does not affect sampling.
   * With no light/emission, indirect output remains zero; there is no ambient
   * fallback or recursive bounce.
   */
  renderWithPatchGi(
    frame: TerraStaticGlbRendererFrame,
    options?: TerraStaticGlbRendererPatchGiFrameOptions,
  ): Promise<void>;
  /** Idempotent. Waits for submitted work before releasing renderer-owned resources. */
  dispose(): Promise<void>;
}
const WORLD_SURFACE_GI_MAX_TRIANGLES = 32_768;
const WORLD_SURFACE_GI_MAX_RECEIVER_VERTICES = 16_384;
const WORLD_SURFACE_GI_MAX_LOD_BYTES = WORLD_SURFACE_GI_MAX_RECEIVER_VERTICES * SURFACE_GI_VERTEX_BYTES;

export {
  TERRA_STATIC_GLB_RENDERER_MAX_INPUT_BYTES,
  TERRA_STATIC_GLB_RENDERER_MAX_SCENE_CPU_BYTES,
  TERRA_STATIC_GLB_RENDERER_MAX_SCENE_GPU_BYTES,
  TERRA_STATIC_GLB_RENDERER_MAX_SCENE_TEXTURE_BYTES,
  TERRA_STATIC_GLB_RENDERER_MAX_SCENE_IMAGE_BYTES,
  TERRA_STATIC_GLB_RENDERER_MAX_PENDING_INPUT_BYTES,
  TERRA_STATIC_GLB_RENDERER_MAX_DRAW_COUNT,
} from './static-renderer-options.ts';

export function validateTerraStaticGlbRendererFormat(format: string): asserts format is TerraStaticGlbRendererFormat {
  if (format !== 'rgba8unorm' && format !== 'bgra8unorm') {
    throw new TerraStaticGlbRendererError('format must be rgba8unorm or bgra8unorm; this renderer outputs clamped SDR sRGB');
  }
}

export { terraStaticRendererLinearToSrgbCpu } from './static-renderer-hdr-tonemap.ts';

export async function createTerraStaticGlbRenderer(
  canvas: HTMLCanvasElement,
  options: TerraStaticGlbRendererOptions = {},
): Promise<TerraStaticGlbRenderer> {
  if (!canvas || typeof canvas.getContext !== 'function') throw new TerraStaticGlbRendererError('canvas must provide getContext');
  const preflight = preflightStaticRendererOptions(options);
  const gpu = typeof navigator !== 'undefined' ? navigator.gpu : undefined;
  if (!options.device && !gpu) throw new TerraStaticGlbRendererError('WebGPU is unavailable or no adapter/device could be created');
  const context = options.context ?? canvas.getContext('webgpu') as GPUCanvasContext | null;
  if (!context) throw new TerraStaticGlbRendererError('canvas.getContext("webgpu") failed');
  const format = options.format ?? gpu?.getPreferredCanvasFormat();
  if (!format) throw new TerraStaticGlbRendererError('A WebGPU canvas texture format is unavailable');
  validateTerraStaticGlbRendererFormat(format);
  const releaseCanvas = reserveTerraCanvas(canvas, context);
  let device = options.device;
  const ownsDevice = !device;
  let configured = false, released = false;
  const canvasLifetime = {
    configure(configuration: GPUCanvasConfiguration) {
      configured = true;
      context.configure(configuration);
    },
    release() {
      if (released) return;
      released = true;
      try {
        if (configured) context.unconfigure();
      } catch { /* The context may already be lost. */ }
      try {
        if (ownsDevice) device?.destroy();
      } finally {
        releaseCanvas();
      }
    },
  };
  try {
    if (!device) {
      const adapter = await gpu?.requestAdapter({ featureLevel: 'compatibility' });
      if (adapter) {
        const features: GPUFeatureName[] = [...KTX2_WEBGPU_FEATURES];
        if (options.gpuTiming) features.push('timestamp-query');
        const vertexStorageBuffers = options.mixedScene?.instancing || options.gpuLodCompaction ? 2 : 0;
        const descriptor = terraGpuDeviceDescriptor(adapter, features, vertexStorageBuffers);
        try { device = await adapter.requestDevice(descriptor); }
        catch (error) {
          if (!Array.from(descriptor.requiredFeatures ?? []).some(feature => feature !== 'core-features-and-limits')) throw error;
          const retryAdapter = await gpu?.requestAdapter({ featureLevel: 'compatibility' });
          if (!retryAdapter) throw error;
          device = await retryAdapter.requestDevice(terraGpuDeviceDescriptor(retryAdapter, [], vertexStorageBuffers));
        }
      }
    }
    if (!device) throw new TerraStaticGlbRendererError('WebGPU is unavailable or no adapter/device could be created');
    const vertexStorageBuffers = device.limits?.maxStorageBuffersInVertexStage ?? device.limits?.maxStorageBuffersPerShaderStage ?? 8;
    const config = resolveStaticRendererOptions(options, preflight, vertexStorageBuffers);
    return await makeRenderer(canvas, context, canvasLifetime, device, format, config);
  } catch (error) {
    canvasLifetime.release();
    throw error;
  }
}

async function makeRenderer(
  canvas: HTMLCanvasElement,
  context: GPUCanvasContext,
  canvasLifetime: { configure(configuration: GPUCanvasConfiguration): void; release(): void },
  device: GPUDevice,
  format: GPUTextureFormat,
  config: StaticRendererConfig,
): Promise<TerraStaticGlbRenderer> {
  const {
    cpuProfiler, gpuTimingOptions, canvasSizing, worldStreaming, worldGiOptions, patchGiOptions,
    morphSkinCapability, alphaPickingEnabled,
  } = config;
  const {
    maxInputBytes, maxSceneCpuBytes, maxSceneGpuBytes, maxSceneTextureBytes,
    maxPendingInputBytes, maxDrawCount,
  } = config.limits;
  const {
    gpuLodEnabled, gpuLodSelectedDepth, gpuLodCompaction, gpuLodPatchGiEnabled,
    maxGpuLodBytes, maxGpuLodDrawCount, maxGpuLodCpuSnapshotBytes,
  } = config.lod;
  const { normalOcclusionUv, normalOcclusionUv1, texturedIorSpecular } = config.materials;
  const { hdrEnabled, hdrFog } = config.output;
  const { directionalShadowOptions, directionalShadowFilter, spotShadowMapSize } = config.shadows;
  const { mixedDrawCapacity, mixedGpuFrustumCulling, mixedLodTolerance } = config.mixed;

  const viewportSize = (): { width: number; height: number } => {
    const scale = canvasSizing === 'css-pixels' && typeof devicePixelRatio === 'number' ? devicePixelRatio : 1;
    const width = canvasSizing === 'css-pixels' ? Math.max(1, Math.floor(canvas.clientWidth * scale)) : canvas.width;
    const height = canvasSizing === 'css-pixels' ? Math.max(1, Math.floor(canvas.clientHeight * scale)) : canvas.height;
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
        width > device.limits.maxTextureDimension2D || height > device.limits.maxTextureDimension2D) {
      throw new TerraStaticGlbRendererError('Canvas size must be positive and within device.limits.maxTextureDimension2D');
    }
    return { width, height };
  };
  let status: TerraStaticGlbRendererStatus = 'ready';
  let gpuLodStatus: Omit<TerraStaticGlbRendererGpuLodStatus, 'workBudgetSourceOnlyPrimitiveCount'> = gpuLodEnabled
    ? { state: 'idle', reason: null }
    : { state: 'disabled', reason: 'GPU LOD is opt-in' };
  const sceneOwner = createStaticRendererSceneOwner(maxPendingInputBytes, () => waitForSafeGpuRetirement());
  const worldTiles = sceneOwner.tiles;
  let worldCutIds = new Set<string>();
  let worldCut: readonly WorldTile[] = [];
  let worldShadowCut: ReadonlyMap<string, WorldTile> | undefined;
  let worldSurfaceGi: WorldSurfaceGiSnapshot | undefined;
  let worldSurfaceGiLodBytes = 0;
  const availableWorldLodBytes = () => {
    let bytes = maxGpuLodBytes - worldSurfaceGiLodBytes;
    for (const tile of worldTiles.values()) bytes -= tile.scene.gpuLod?.additionalGpuBytes ?? 0;
    return bytes;
  };
  let worldSurfaceGiJob: { controller: AbortController; participants: ReadonlySet<WorldTile>; completion: Promise<unknown> } | undefined;
  let worldSurfaceGiRetirement: Promise<void> | undefined;
  let worldDrawCount = 0;
  let worldTriangleCount = 0;
  const sceneLedger=worldGiOptions?.sceneAccounting?createWorldGiResourceLedger(worldGiOptions.maxBytes):undefined;
  const rendererLease=sceneLedger?.reserve({}, {cpuBytes:0,gpuBufferBytes:0,gpuTextureBytes:0,decodedImageBytes:0,transientBytes:worldGiOptions!.sceneAccounting!.rendererAllowanceBytes+maxPendingInputBytes},'configured renderer and pending-input allowance','active');
  let worldGiLease:WorldGiResourceLease|undefined;
  let worldGiLeaseRetirement:Promise<void>|undefined;
  let worldGiGeneration = 0;
  let shadowFrameRevision = 0;
  const worldGi = worldGiOptions && !worldGiOptions.multiRange ? createStaticRendererWorldGi(device, { ...worldGiOptions, sceneReservedBytes: 3 * maxSceneCpuBytes + 2 * maxSceneGpuBytes + (worldGiOptions.screenFirst?.maxBytes ?? 0) + (worldGiOptions.sparseReceivers?.maxBytes ?? 0) }) : undefined;
  let worldGiMulti: ReturnType<typeof createWorldGiMultiRangeOwner> | undefined;
  let worldGiMultiSource: WorldGiSceneSnapshotSource | undefined;
  let worldGiMaskManifest: readonly WorldGiMaskSceneGeometry[] | undefined;
  let worldGiMultiRetirement: Promise<void> | undefined;
  let worldGiMultiStatus: TerraWorldGiBvhStatus = { state: 'unavailable', reason: 'No geometry prepared', sceneGeneration: null, excludedBlendDraws: 0 };
  let worldGiBounceGpu: Awaited<ReturnType<typeof createStaticWorldGiGpu>> | Awaited<ReturnType<typeof createStaticWorldGiMultiGpu>> | undefined;
  let worldGiBounceDraws: readonly PatchGiDraw[] | undefined;
  let worldGiBounceExtraBuffers: GPUBuffer[] = [];
  let worldGiBounceUvRelease: (()=>void) | undefined;
  let worldGiBouncePreparing = false;
  let worldGiBouncePreparation: Promise<void> | undefined;
  let worldGiBounceCleanupFailed=false;
  let worldGiBounceAbort:AbortController|undefined;
  let worldGiBounceRetirement: Promise<void> | undefined;
  let worldGiSparse: { candidate:WorldGiPullingProductionCandidate; normal:GPURenderPipeline; mirrored:GPURenderPipeline; scene:ActiveScene; generation:number; draws:readonly WorldGiPullingProductionDraw[]; normalMappedMaterialsIgnored:number; mixed?:ReturnType<typeof prepareWorldGiMixedDrawPlan> } | undefined;
  let worldGiScreen: { attachments:ReturnType<typeof createScreenDiffuseAttachmentOwner>; source:Awaited<ReturnType<typeof createStaticScreenDiffuseSource>>; visibility:Awaited<ReturnType<typeof createStaticScreenDiffuseVisibility>>; bounce:Awaited<ReturnType<typeof createStaticWorldGiGpu>>; bounds:TerraStaticGlbRendererWorldBounds; scene:ActiveScene; generation:number } | undefined;
  const retireWorldGiBounce = ():Promise<void> => {
    if (worldGiBounceRetirement) return worldGiBounceRetirement;
    const old=worldGiBounceGpu, screen=worldGiScreen, sparse=worldGiSparse, extra=worldGiBounceExtraBuffers, releaseUv=worldGiBounceUvRelease;
    worldGiBounceGpu=undefined;worldGiScreen=undefined;worldGiSparse=undefined;worldGiBounceExtraBuffers=[];worldGiBounceDraws=undefined;worldGiBounceUvRelease=undefined;
    if(!old&&!screen&&!sparse&&!extra.length&&!releaseUv)return Promise.resolve();
    const task=(async()=>{await sparse?.candidate.dispose();await old?.dispose();await screen?.source.dispose();await screen?.visibility.dispose();await screen?.attachments.dispose();for(const buffer of extra)try{buffer.destroy();}catch{} releaseUv?.();})();
    worldGiBounceRetirement=task;
    void task.then(()=>{if(worldGiBounceRetirement===task)worldGiBounceRetirement=undefined;},()=>{if(worldGiBounceRetirement===task)worldGiBounceRetirement=undefined;});
    return task;
  };
  const invalidateWorldGi = (): void => {
    worldGiBounceAbort?.abort();
    worldGiGeneration++; worldGi?.invalidate();
    worldGiMultiSource = undefined;
    worldGiMaskManifest = undefined;
    worldGiMultiStatus = { state: 'unavailable', reason: 'Scene or pose changed', sceneGeneration: null, excludedBlendDraws: 0 };
    if (worldGiMulti) {
      const old = worldGiMulti; worldGiMulti = undefined;
      const task = old.dispose(); worldGiMultiRetirement = task;
      void task.then(() => { if (worldGiMultiRetirement === task) worldGiMultiRetirement = undefined; }, () => { if (worldGiMultiRetirement === task) worldGiMultiRetirement = undefined; });
    }
    void retireWorldGiBounce();
    const lease=worldGiLease;worldGiLease=undefined;
    if(lease){
      const preparation=worldGiBouncePreparation?.catch(()=>{if(worldGiBounceCleanupFailed)throw new Error('World GI preparation cleanup failed');});
      const retirement=Promise.all([worldGiMultiRetirement,preparation,worldGiBounceRetirement].filter((p):p is Promise<void>=>!!p))
        .then(()=>{lease.release();});
      worldGiLeaseRetirement=retirement;
      void retirement.then(()=>{if(worldGiLeaseRetirement===retirement)worldGiLeaseRetirement=undefined;},()=>undefined);
    }
  };
  let gpuLodGeneration = 0;

  let diagnosticsToken = 0;
  let lastFrame: Omit<TerraStaticGlbRendererFrameDiagnostics, 'gpuLodSample'> | null = null;
  let directionalShadowResources: TerraStaticDirectionalShadowResources | undefined;
  let mixedShadowResources: Awaited<ReturnType<typeof createTerraStaticMixedShadowResources>> | undefined;
  let mixedShadowFrameVersion = 0;
  let patchGiShadowReceiver: StaticPatchGiShadowReceiver | undefined;
  let patchGiLightBinding: TerraStaticRendererPatchGiLightsBinding | undefined;
  let diffuseEnvironmentEnabled = false;
  let disposedPromise: Promise<void> | undefined;
  let disposing = false;
  let alphaPickPending = false;
  let morphBoundsPending = false;
  let morphPixelPickPending = false;


  const gpuLifetime = createStaticRendererGpuLifetime(device, () => {
    if (status !== 'ready') return;
    status = 'lost';
    lastFrame = null;
    diagnosticsToken += 1;
    sceneOwner.detachOnDeviceLoss();
  });
  const { raceDeviceLoss, waitForQueue, waitForSafeGpuRetirement } = gpuLifetime;
  const canvasDepth = createStaticRendererDepthTargetOwner(device, waitForSafeGpuRetirement, hdrFog !== undefined);
  const retireWorldSurfaceGi = (previous: WorldSurfaceGiSnapshot | undefined) => {
    if (!previous) return;
    previous.packedReceivers.clear();
    worldSurfaceGiRetirement = Promise.all([worldSurfaceGiRetirement, waitForSafeGpuRetirement()]).then(() => {
      for (const streams of previous.lodReceivers.values()) streams.destroy();
      for (const draws of previous.receivers.values()) for (const buffer of draws.values()) buffer.destroy();
      worldSurfaceGiLodBytes -= previous.lodGpuBytes;
    });
  };
  const buildWorldSurfaceGiLodStreams = async (
    snapshot: WorldSurfaceGiSnapshot, tile: WorldTile, availableBytes: number, isCurrent: () => boolean,
  ) => {
    const source = snapshot.packedReceivers.get(tile);
    const lod = tile.scene.gpuLod;
    if (!source || !lod || snapshot.lodReceivers.has(tile)) return undefined;
    const budget = Math.min(WORLD_SURFACE_GI_MAX_LOD_BYTES - snapshot.lodGpuBytes, availableBytes);
    return createWorldSurfaceGiLodStreams(device, lod, source, budget, isCurrent);
  };
  const dropWorldSurfaceGi = () => {
    const previous = worldSurfaceGi;
    worldSurfaceGi = undefined;
    retireWorldSurfaceGi(previous);
  };
  const clearWorldSurfaceGi = () => {
    worldSurfaceGiJob?.controller.abort();
    dropWorldSurfaceGi();
  };
  const setup = await createStaticRendererSetup({
    device, format, config, gpuLifetime, viewportSize, configureCanvas: canvasLifetime.configure,
  });
  const {
    layouts, sceneFormat, mixedBatchPipelines, lodPipelines,
    patchGiLayouts, compactGiPipelines, compactGiUnavailableReason,
    hdrOwner, hdrToneMap, hdrBloomOwner, timingProfiler, dispose: disposeSetup,
  } = setup;
  let { patchGiCoordinator, patchGiUnavailableReason } = setup;
  const { compactLodPipelines } = lodPipelines;
  if (gpuLifetime.deviceLost || status !== 'ready') {
    await disposeSetup();
    throw new TerraStaticGlbRendererError('WebGPU device was lost during renderer initialization');
  }

  const assertReady = (): void => {
    if (disposing || status !== 'ready') {
      throw new TerraStaticGlbRendererError('Renderer is ' + (disposing ? 'disposing' : status));
    }
  };
  const publishActiveScene = (scene: ActiveScene | undefined, admission?: ActiveScene['giAdmission']): ActiveScene | undefined => {
    patchGiCoordinator?.invalidate();
    const previous = sceneOwner.publish(scene, admission);
    lastFrame = null;
    diagnosticsToken += 1;
    gpuLodGeneration += 1;
    timingProfiler?.invalidate();
    if (gpuLodEnabled) gpuLodStatus = { state: 'idle', reason: null };
    return previous;
  };

  const releasePatchGiLightBinding = (): void => {
    patchGiLightBinding?.dispose();
    patchGiLightBinding = undefined;
  };

  const assertHdrViewport = (width: number, height: number): void => {
    if (!hdrOwner) return;
    const now = viewportSize(), target = hdrOwner.current;
    if (now.width !== width || now.height !== height || !target || target.width !== width || target.height !== height) {
      throw new TerraStaticGlbRendererError('HDR target size changed; await prepareHdrTarget() before rendering');
    }
    const bloom = hdrBloomOwner?.current;
    if (hdrBloomOwner && (!bloom || bloom.source !== target.texture || bloom.width !== width || bloom.height !== height)) {
      throw new TerraStaticGlbRendererError('HDR bloom target is not ready; await prepareHdrTarget() before rendering');
    }
  };

  const frameDiagnostics: StaticFrameDiagnosticsSink = {
    get currentFrameId() { return diagnosticsToken; },
    get generation() { return gpuLodGeneration; },
    nextFrameId: () => ++diagnosticsToken,
    publish: frame => { lastFrame = frame; },
  };
  const sceneLimits = { maxSceneCpuBytes, maxSceneGpuBytes, maxSceneTextureBytes, maxDrawCount };
  const mixedScene = mixedDrawCapacity === undefined ? undefined :
    createStaticRendererMixedScene(device, layouts, mixedDrawCapacity, sceneLimits, gpuLifetime, sceneOwner.retire,
      mixedBatchPipelines, mixedGpuFrustumCulling, mixedLodTolerance === undefined ? undefined :
        { pixelTolerance: mixedLodTolerance, maxBytes: maxGpuLodBytes }, directionalShadowOptions !== undefined);
  const colorFrame = createStaticRendererColorFrame({
    device, canvas, context, format, layouts, sceneOwner, canvasDepth, hdrOwner, hdrBloomOwner, hdrToneMap, mixedScene,
    get morphSkinPipeline() { return scenePreparation.morphSkinPipeline; },
    get morphSkinBoundedPipeline() { return scenePreparation.morphSkinBoundedPipeline; },
    gpuLodEnabled, worldStreaming, gpuTimingOptions, timingProfiler,
    cpuProfiler, diagnostics: frameDiagnostics, viewportSize, assertHdrViewport, assertReady, patchGiLayouts,
    get linearBlend() { return scenePreparation.linearBlend; },
    get world() { return { worldCut, worldShadowCut, worldSurfaceGi, worldDrawCount, worldTriangleCount, directionalShadowResources }; },
  });
  const { renderFrameInternal, snapshotWorldSun } = colorFrame;



  const prepareLodGiResources = async (
    scene: ActiveScene, lod: TerraStaticGpuLodReady, maxGpuBytes: number, maxCpuBytes: number,
    compactGpuBytes: number, compactCpuBytes: number, isCurrent: () => boolean,
  ): Promise<StaticLodGiState> => {
    const input = scene.patchGiInput, giDraws = scene.patchGiDraws, reduced = lod.giReducedGeometry;
    if (!input || !giDraws || !reduced || input.surfaceSamples.length !== input.raster.patchCount ||
        giDraws.length !== scene.draws.length) throw new TerraStaticGlbRendererError('LOD GI source mapping is unavailable');
    const sources = scene.draws.map(draw => ({
      identity:draw, instanceIdentity:draw.instance, primitiveIdentity:draw.primitive, materialIdentity:draw.materialGroup,
      worldMatrix:matrixF32(scene.worldOverrides.get(draw.instance) ?? draw.instance.node.worldMatrix, 'LOD GI world matrix'),
      indexCount:draw.indexCount,
    }));
    const mapping = prepareTerraStaticLodGiMapping(sources, giDraws, input.surfaceSamples, reduced, maxCpuBytes);
    const compactMapping = gpuLodCompaction ? prepareTerraStaticCompactLodGiMapping(sources, mapping,
      lod.drawsByGroup.map((group, groupIndex) => ({ drawIdentities:group.map(draw => draw.identity),
        levelCount:lod.adapter.buildInput.groups[groupIndex]!.levels.length })),
      { maxCpuBytes:compactCpuBytes, maxGpuBytes:compactGpuBytes }) : undefined;
    const prepared = mapping.geometry;
    if (prepared.gpuBytes > maxGpuBytes) throw new TerraStaticGlbRendererError('LOD GI reduced geometry exceeds GPU budget');
    const resources = await createTerraStaticLodGiResources(device, prepared, {
      maxBytes:maxGpuBytes, isCurrent, waitForRetirement:waitForSafeGpuRetirement,
    });
    if (!isCurrent()) { await resources.dispose(); throw new TerraStaticGlbRendererError('LOD GI resources became stale'); }
    const reducedDraws = new Map<DrawPrimitive, TerraStaticLodGiResources['draws'][number]>();
    for (const draw of resources.draws) {
      const source = scene.draws[draw.sourceDrawIndex];
      if (!source || reducedDraws.has(source)) { await resources.dispose(); throw new TerraStaticGlbRendererError('LOD GI reduced draw mapping changed'); }
      reducedDraws.set(source, draw);
    }
    let compactResources: TerraStaticCompactLodGiResources | undefined;
    try {
      let compact: StaticLodGiState['compact'];
      if (compactMapping) {
        if (!compactGiPipelines || !lod.compactModelBuffers) throw new TerraStaticGlbRendererError(compactGiUnavailableReason ?? 'Compact GI pipeline is unavailable');
        compactResources = await createTerraStaticCompactLodGiResources(device, compactMapping, {
          maxBytes:compactGpuBytes, isCurrent, waitForRetirement:waitForSafeGpuRetirement,
        });
        const bindings: GPUBindGroup[] = [];
        let scopes = 0;
        try {
          device.pushErrorScope('out-of-memory'); scopes++;
          device.pushErrorScope('validation'); scopes++;
          for (const bucket of lod.owner.compactBuckets) {
            const level = compactResources.levels.find(value => value.groupIndex === bucket.groupIndex && value.levelIndex === bucket.levelIndex);
            const original = lod.adapter.buildInput.groups[bucket.groupIndex]?.levels[bucket.levelIndex];
            const model = lod.compactModelBuffers[bucket.groupIndex];
            const count = lod.drawsByGroup[bucket.groupIndex]?.length;
            if (!level || !original || level.indexCount !== original.indexCount || !model || !count ||
                level.bases.size !== count * 4 || bucket.mapByteLength !== count * 4 ||
                bucket.mapByteOffset % device.limits.minStorageBufferOffsetAlignment !== 0 ||
                bucket.mapByteOffset + bucket.mapByteLength > bucket.mapBuffer.size) {
              throw new TerraStaticGlbRendererError('Compact GI bucket mapping changed');
            }
            bindings.push(device.createBindGroup({ label:'Terra compact LOD GI bucket binding', layout:compactGiPipelines.modelLayout, entries:[
              {binding:0,resource:{buffer:model}}, {binding:1,resource:{buffer:bucket.mapBuffer,offset:bucket.mapByteOffset,size:bucket.mapByteLength}},
              {binding:2,resource:{buffer:level.bases}},
            ] }));
          }
          while (scopes > 0) { scopes--; const error = await device.popErrorScope(); if (error) throw new Error('Compact GI binding: ' + error.message); }
        } finally { while (scopes > 0) { scopes--; await device.popErrorScope().catch(() => undefined); } }
        if (!isCurrent()) throw new TerraStaticGlbRendererError('Compact GI resources became stale');
        compact = { resources:compactResources, bindings:Object.freeze(bindings) };
      }
      return { resources, sourceDraws:mapping.sourceDraws as ReadonlyMap<DrawPrimitive, PatchGiDraw>, reducedDraws,
        surfaceSamples:mapping.surfaceSamples, ...(compact ? { compact } : {}) };
    } catch (error) {
      if (compactResources) await compactResources.dispose();
      await resources.dispose();
      throw error;
    }
  };

  const prepareLodGiFrame = async (
    scene: ActiveScene, samples: PatchGiInputData['surfaceSamples'],
    provided: ReturnType<typeof snapshotTerraPatchGiPbrBridgeLightOptions>, explicitLights: boolean,
    isCurrent: () => boolean, lodGi?: StaticLodGiState, sun?: ReturnType<typeof snapshotStaticDirectionalLight>,
  ): Promise<TerraStaticRendererPatchGiLightsBinding> => {
    const input = scene.patchGiInput;
    if (!input || !scene.patchGiDraws || !patchGiLayouts || !patchGiCoordinator) {
      throw new TerraStaticGlbRendererError(scene.patchGiReason ?? 'Patch GI is unavailable');
    }
    const ensureCurrent = () => {
      assertReady();
      if (sceneOwner.current !== scene || !isCurrent() || scene.patchGiInput !== input) {
        patchGiCoordinator?.invalidate();
        throw new TerraStaticGlbRendererError('LOD GI frame became stale');
      }
    };
    ensureCurrent();
    const baseLights = !explicitLights && scene.gltfLights
      ? snapshotTerraPatchGiPbrBridgeLightOptions({ ...provided, directLights: scene.gltfLights.lights })
      : provided;
    const additional = baseLights.directLights ?? (baseLights.directLight === undefined ? [] : [baseLights.directLight]);
    const requested: readonly ViewerPatchGiDirectLight[] = sun ? [
      { kind: 'directional', light: {
        directionToLight: [sun.unit[0]!, sun.unit[1]!, sun.unit[2]!],
        irradiance: [sun.radiance[0]!, sun.radiance[1]!, sun.radiance[2]!],
      } },
      ...additional,
    ] : additional;
    const lights = sun ? snapshotTerraPatchGiPbrBridgeLightOptions({ seed: provided.seed, directLights: requested }) : baseLights;
    packTerraPatchGiPbrDirectLights(requested);
    let frame: Awaited<ReturnType<TerraPatchGiGlbGpuFrameCoordinator['submitFrame']>>;
    try { frame = await patchGiCoordinator.submitFrame(input.scene, samples, lights); }
    catch (error) { patchGiCoordinator.invalidate(); throw error; }
    ensureCurrent();
    if (frame.patchCount !== input.raster.patchCount || frame.surfaceSampleCount !== samples.length) {
      patchGiCoordinator.invalidate();
      throw new TerraStaticGlbRendererError('LOD GI output counts changed');
    }
    const bridge: TerraPatchGiPbrBridgeFrame = Object.freeze({ rasterScene:input.raster, giFrame:frame,
      directLights:packTerraPatchGiPbrDirectLights(frame.directLights) });
    let binding = lodGi?.binding ?? (!lodGi ? patchGiLightBinding : undefined);
    try {
      if (binding) binding.update(bridge);
      else {
        binding = await createTerraStaticRendererPatchGiLightsBinding(device, patchGiLayouts.bindGroupLayout, bridge,
          lodGi ? { surfaceSampleCount:samples.length } : {});
        try { ensureCurrent(); } catch (error) { binding.dispose(); throw error; }
        if (lodGi) lodGi.binding = binding; else patchGiLightBinding = binding;
      }
    } catch (error) {
      patchGiCoordinator.invalidate();
      throw error;
    }
    ensureCurrent();
    return binding;
  };

  const preparePatchGiShadowReceiver = async (resources: TerraStaticDirectionalShadowResources) => {
    if (patchGiShadowReceiver) return patchGiShadowReceiver;
    if (!patchGiLayouts) throw new TerraStaticGlbRendererError('Patch GI pipeline is unavailable');
    const sceneLayout = device.createBindGroupLayout({ label: 'Terra patch GI and directional shadow scene layout', entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: SCENE_BYTES } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: DIFFUSE_SH_BYTES } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
    ] });
    const baseShader = hdrEnabled ? createTerraPatchGiPbrMultiLightLinearShader() : createTerraPatchGiPbrMultiLightSdrShader();
    const shader = composeStaticPatchGiDirectionalShadow(baseShader, directionalShadowFilter === 'receiver-plane-pcf');
    const giLayout = patchGiLayouts.bindGroupLayout;
    const pipelines = await createPatchGiLayouts(device, layouts, sceneFormat, hdrEnabled, { sceneLayout, giLayout, shader });
    const compactPipelines = compactGiPipelines ? await createTerraCompactLodGiPipelines(
      device, sceneFormat, sceneLayout, layouts.material, giLayout, hdrEnabled,
      { shader, modelLayout: compactGiPipelines.modelLayout },
    ) : undefined;
    assertReady();
    const sceneGroup = device.createBindGroup({ label: 'Terra patch GI and directional shadow scene group', layout: sceneLayout, entries: [
      { binding: 0, resource: { buffer: layouts.sceneBuffer, size: SCENE_BYTES } },
      { binding: 1, resource: { buffer: layouts.shBuffer, size: DIFFUSE_SH_BYTES } },
      { binding: 2, resource: { buffer: resources.lightBuffer, size: 64 } },
      { binding: 3, resource: resources.map.depthView },
      { binding: 4, resource: resources.map.comparisonSampler },
    ] });
    patchGiShadowReceiver = { sceneGroup, pipelines, compactPipelines };
    return patchGiShadowReceiver;
  };

  function commitAnimationPose(scene: ActiveScene, sample: () => void): void {
    const nodes = scene.scene.nodes;
    const base = scene.animationBase;
    if (!base || !scene.animations) throw new TerraStaticGlbRendererError('Active scene has no TRS animations');
    const before = nodes.map(node => node.localMatrix);
    let sampledLights = scene.gltfLights;
    try {
      for (let i = 0; i < nodes.length; i += 1) nodes[i]!.setLocalMatrix(base[i]!);
      sample();
      for (const instance of scene.scene.meshInstances) packModel(matrixF32(instance.node.worldMatrix, 'animated world matrix'));
      if (scene.gltfLightSource) sampledLights = prepareTerraStaticGltfLightsFromParsed(scene.gltfLightSource, scene.scene);
    } catch (error) {
      for (let i = 0; i < nodes.length; i += 1) nodes[i]!.setLocalMatrix(before[i]!);
      if (error instanceof AnimationMixerError) throw new TerraStaticGlbRendererError(error.message, { cause: error });
      throw new TerraStaticGlbRendererError('Animation sample must produce finite invertible instance transforms and valid glTF lights', { cause: error });
    }
    scene.gltfLights = sampledLights;
    lastFrame = null;
    diagnosticsToken += 1;
    timingProfiler?.invalidate();
    patchGiCoordinator?.invalidate();
  }
  function applyAnimationPose(scene: ActiveScene, index: number | undefined, elapsed: number, loop: boolean): void {
    commitAnimationPose(scene, () => {
      if (index !== undefined) scene.animations![index]!.update(elapsed, { loop });
    });
    scene.animationClipIndex = index;
    scene.animationElapsed = elapsed;
    scene.animationLoop = loop;
  }
  function applyAnimationMix(scene: ActiveScene, sample: (mixer: GltfAnimationMixer) => void): void {
    const mixer = scene.animationMixer ??= createGltfAnimationMixer(scene.animations!);
    commitAnimationPose(scene, () => sample(mixer));
    scene.animationClipIndex = undefined;
    scene.animationElapsed = 0;
    scene.animationLoop = false;
    scene.animationPlaying = false;
  }
  function snapshotAnimationLayers(layers: readonly AnimationMixerLayer[]): AnimationMixerLayer[] {
    if (!Array.isArray(layers) || layers.length > 64) {
      throw new TerraStaticGlbRendererError('Animation layers must be an array of at most 64 entries');
    }
    return Array.from(layers, layer => {
      if (!layer || typeof layer !== 'object') throw new TerraStaticGlbRendererError('Animation layer must be an object');
      const { clipIndex, elapsedSeconds, weight, loop } = layer;
      return { clipIndex, elapsedSeconds, weight, loop };
    });
  }
  function requireAnimationScene(): ActiveScene {
    assertReady();
    if (!sceneOwner.current?.animations?.length) throw new TerraStaticGlbRendererError('Active scene has no TRS animations');
    return sceneOwner.current;
  }
  function validateAnimationSeconds(value: number, label: string): void {
    if (!Number.isFinite(value) || value < 0) throw new TerraStaticGlbRendererError(label + ' must be finite and non-negative');
  }
  const scenePreparation = createStaticRendererScenePreparation({
    config, context, device, gpuLifetime, format, sceneFormat, layouts, sceneOwner,
    accountedScene: !!sceneLedger,
    mutableInstancesRestricted: !!(gpuLodEnabled || patchGiOptions || worldGiOptions),
    patchGiAvailable: !!(patchGiLayouts && patchGiCoordinator), patchGiUnavailableReason,
    assertReady, isCurrent: () => !disposing && status === 'ready', hasDiffuseEnvironment: () => diffuseEnvironmentEnabled,
    invalidateWorldGi, publishActiveScene, releasePatchGiLightBinding,
  });
  const { loadSceneBytes, prepareProgrammatic } = scenePreparation;
  function requireMixedScene() {
    assertReady();
    if (!mixedScene) throw new TerraStaticGlbRendererError('Enable mixedScene to use scene assets and instances');
    return mixedScene;
  }
  function requireReplaceableScene() {
    assertReady();
    if (mixedScene) throw new TerraStaticGlbRendererError('Use loadSceneAsset for a mixed scene renderer');
  }
  const updateProgrammaticMaterials = createStaticRendererProgrammaticMaterialUpdater({
    device, layouts, lifetime: gpuLifetime, sceneOwner, normalOcclusion: normalOcclusionUv,
    patchGiAvailable: !!(patchGiLayouts && patchGiCoordinator),
    maxPendingInputBytes, maxSceneCpuBytes, maxSceneGpuBytes, maxSceneTextureBytes, assertReady,
    invalidate(scene, retireLod) {
      invalidateWorldGi();
      lastFrame = null;
      diagnosticsToken += 1;
      timingProfiler?.invalidate();
      patchGiCoordinator?.invalidate();
      scene.gpuLodLastSample = undefined;
      scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
      if (retireLod) {
        gpuLodGeneration += 1;
        scene.gpuLodFailure = undefined;
        if (gpuLodEnabled) gpuLodStatus = { state: 'idle', reason: null };
      }
    },
  });

  const renderGpuLod = createStaticRendererLodFrame({
    device, gpuLifetime, canvas, layouts, format, sceneFormat, sceneOwner, diagnostics: frameDiagnostics, renderFrameInternal,
    directionalShadowOptions, directionalShadowFilter, gpuTimingOptions, gpuLodEnabled, gpuLodSelectedDepth, gpuLodPatchGiEnabled,
    gpuLodCompaction, normalOcclusionUv, normalOcclusionUv1, hdrEnabled, maxGpuLodCpuSnapshotBytes, maxSceneCpuBytes,
    maxGpuLodBytes, maxGpuLodDrawCount, timingProfiler, cpuProfiler, compactGiPipelines, patchGiLayouts, ...lodPipelines,
    viewportSize, assertHdrViewport, assertReady, preparePatchGiShadowReceiver, prepareLodGiResources, prepareLodGiFrame,
    isCurrent: () => status === 'ready' && !disposing,
    setGpuLodStatus: value => { gpuLodStatus = value; },
    get directionalShadowResources() { return directionalShadowResources; },
    set directionalShadowResources(value) { directionalShadowResources = value; },
  });

  const prepareOpaqueShadowCasters = (scene: ActiveScene, maxCasterBytes = 16 * 1024 * 1024) =>
    createTerraStaticShadowCasters(device, {
      gpuLifetime,
      draws: scene.draws.filter(draw => !draw.blend && !draw.transmission?.refractive).map(draw => ({
        primitive: draw.primitive, worldMatrix: draw.instance.node.worldMatrix, doubleSided: draw.doubleSided,
      })),
      maxCpuBytes: maxCasterBytes,
      maxGpuBytes: maxCasterBytes,
      isCurrent: () => status === 'ready' && !disposing && sceneOwner.current === scene && scene.worldOverrides.size === 0,
    });

  const renderer: TerraStaticGlbRenderer = {
    device,
    createRenderTarget(width, height) {
      assertReady();
      validateTerraStaticGlbRendererFormat(format);
      return new TerraRenderTarget(device, width, height, format);
    },
    get status() { return status; },
    async setHdrExposure(value) {
      assertReady();
      if (!hdrToneMap) throw new TerraStaticGlbRendererError('HDR exposure requires HDR output');
      if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 64) {
        throw new TerraStaticGlbRendererError('HDR exposure must be a finite number in [0, 64]');
      }
      const snapshot = new Float32Array([value, 0, 0, 0]);
      await sceneOwner.enqueue(async () => {
        assertReady();
        hdrToneMap!.setExposure(snapshot);
      });
    },
    async setDiffuseEnvironmentSH(coefficients) {
      assertReady();
      if (coefficients !== null && morphSkinCapability) {
        throw new TerraStaticGlbRendererError('Diffuse IBL cannot be combined with morph+skin capability');
      }
      const packed = packTerraStaticDiffuseSh(coefficients);
      await sceneOwner.enqueue(async () => {
        assertReady();
        if (coefficients !== null && sceneOwner.current?.draws.some(usesDirectMaterialWithoutDiffuseSh)) {
          throw new TerraStaticGlbRendererError('Diffuse IBL does not support selected extension materials');
        }
        device.queue.writeBuffer(layouts.shBuffer, 0, packed.buffer, packed.byteOffset, packed.byteLength);
        diffuseEnvironmentEnabled = coefficients !== null;
      });
    },
    get worldGiStatus(): TerraWorldGiBvhStatus {
      if (!worldGiOptions) return { state: 'disabled', reason: 'World GI BVH is opt-in', sceneGeneration: null, excludedBlendDraws: 0 };
      if (status !== 'ready' || disposing) return { state: 'unavailable', reason: 'Renderer unavailable', sceneGeneration: null, excludedBlendDraws: 0 };
      return Object.freeze({ ...(worldGiOptions.multiRange ? worldGiMultiStatus : worldGi!.status) });
    },
    get worldGiAccountingStatus() { return sceneLedger?.snapshot()??null; },
    get worldGiSceneInventory() {
      const scene=sceneOwner.current,generation=worldGiGeneration;
      if(!scene||scene.source.kind!=='gltf'||scene.giGpuEstimateBytes===undefined||status!=='ready'||disposing)
        return Object.freeze({state:'unavailable' as const,reason:'No static glTF scene inventory'});
      try{
        const item=inspectWorldGiStaticSceneInventory({parsed:scene.parsed,buffers:scene.buffers,textures:scene.textures,
          pbrTextureSets:scene.pbrTextureSets,gpuEstimateBytes:scene.giGpuEstimateBytes,maxEntries:100000,
          typedLimits:{maxPrimitives:65536,maxNodes:65536,maxMaterials:65536,maxAttributes:262144,maxBytes:0x7fffffff},
          isCurrent:()=>sceneOwner.current===scene&&worldGiGeneration===generation&&status==='ready'&&!disposing});
        return Object.freeze({state:'partial' as const,sceneGeneration:generation,knownCpuBytes:item.charge.cpuBytes,
          knownGpuBytes:item.knownGpuBytes,gpuEstimateBytes:item.gpuEstimateBytes,missing:item.missing});
      }catch(error){return Object.freeze({state:'unavailable' as const,reason:error instanceof Error?error.message:String(error)});}
    },
    async prepareWorldGiScene() {
      assertReady();
      if (!worldGiOptions) throw new TerraStaticGlbRendererError('World GI BVH is opt-in');
      if (sceneOwner.pendingCount) throw new TerraStaticGlbRendererError('Scene operation pending');
      const scene = sceneOwner.current;
      if (!scene) throw new TerraStaticGlbRendererError('No scene is loaded');
      if (scene.morphSkin || scene.animations?.length || scene.worldOverrides.size) throw new TerraStaticGlbRendererError('World GI BVH requires static scene transforms');
      if (scene.draws.length > 2048) throw new TerraStaticGlbRendererError('World GI BVH draw cap exceeded');
      const generation = worldGiGeneration;
      const draws = scene.draws.map((draw, instanceId) => {
        const materialId = draw.primitive.materialIndex ?? scene.materialDescriptors.materials.length;
        const material = draw.primitive.materialIndex === undefined ? scene.materialDescriptors.defaultMaterial : scene.materialDescriptors.materials[materialId];
        if (!material) throw new TerraStaticGlbRendererError('Missing material');
        return { primitive: draw.primitive, instanceId, materialId, doubleSided: draw.doubleSided,
          alphaMode: material.parameters.alphaMode, model: matrixF32(draw.instance.node.worldMatrix, 'world GI model') };
      });
      // MASK BVH packs its UV per range; original full-scene UV snapshots are not created here.
      const captureUv = !worldGiOptions.alphaAwareMask && scene.draws.some(draw => {
        const id = draw.primitive.materialIndex;
        const material = id === undefined ? scene.materialDescriptors.defaultMaterial : scene.materialDescriptors.materials[id];
        return material?.textures.baseColor !== null && material?.textures.baseColor !== undefined;
      });
      const current = () => status === 'ready' && !disposing && sceneOwner.current === scene && generation === worldGiGeneration;
      if (worldGiOptions.multiRange) {
        // The old bounce owns allocations charged to the same multi-range budget.
        if (worldGiMulti || worldGiMultiRetirement || worldGiBouncePreparing || worldGiBounceRetirement)
          throw new TerraStaticGlbRendererError('Multi-range world GI is busy or already prepared');
        const retainedScene = scene;
        const cfg = worldGiOptions.multiRange;
        // Reserve source/instance metadata before constructing the canonical source.
        // 256 logical bytes per possible material cover the additional diagnostic MR uniform and binding records.
        const metallicReservation=worldGiOptions.sparseReceivers?.diagnosticMetallic?32*256:0;
        const accountedBase=sceneLedger?.snapshot().totalBytes;
        if(sceneLedger&&(!scene.giAdmission||worldGiLease||worldGiLeaseRetirement))throw new TerraStaticGlbRendererError('Scene accounting is not ready');
        const baseReservation=(accountedBase??(3*maxSceneCpuBytes+2*maxSceneGpuBytes))+524288+cfg.maxRanges*128+metallicReservation+
          (worldGiOptions.sparseReceivers?.maxBytes??0)+draws.length*(worldGiOptions.alphaAwareMask?896:384);
        if(!Number.isSafeInteger(baseReservation)||baseReservation>worldGiOptions.maxBytes)
          throw new TerraStaticGlbRendererError('Multi-range source exceeds logical budget');
        let admissionAdopted=false;
        const giLease=sceneLedger?.reserve({}, {cpuBytes:0,gpuBufferBytes:0,gpuTextureBytes:0,decodedImageBytes:0,
          transientBytes:worldGiOptions.maxBytes-(accountedBase??0)},'world GI aggregate','candidate');
        try{
        const maskScene=worldGiOptions.alphaAwareMask?createWorldGiMaskSceneSource(draws):undefined;
        const source = maskScene?.source ?? createWorldGiSceneSource(draws);
        const vertices = source.geometries.reduce((sum, geometry) => sum + geometry.positions.length / 3, 0);
        const triangles = source.geometries.reduce((sum, geometry) => sum + geometry.indices.length / 3, 0);
        if (captureUv && (!Number.isSafeInteger(vertices) || !Number.isSafeInteger(triangles) ||
            vertices > (worldGiOptions.sparseReceivers ? 12000000 : 65536) || triangles > (worldGiOptions.sparseReceivers ? 8000000 : 32768)))
          throw new TerraStaticGlbRendererError('Multi-range textured source exceeds bounded UV snapshot limits');
        const uvBytes = captureUv ? vertices * 8 + triangles * 12 + source.geometries.length * 32 : 0;
        const uvMetadata = captureUv && worldGiOptions.sparseReceivers ? source.geometries.length * 256 : 0;
        const colorReservation = captureUv && worldGiOptions.sparseReceivers?.diagnosticMetallic ? 3*vertices*16+source.geometries.length*128 : 0;
        if(colorReservation && vertices*16 > Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,128*1024*1024))
          throw new TerraStaticGlbRendererError('Multi-range original COLOR_0 contiguous binding exceeds device limit');
        if(captureUv && worldGiOptions.sparseReceivers && Math.max(vertices*8,triangles*12,source.geometries.length*32) >
           Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,128*1024*1024))
          throw new TerraStaticGlbRendererError('Multi-range original UV contiguous binding exceeds device limit');
        const sceneReservation = baseReservation + 3 * uvBytes + uvMetadata + colorReservation;
        if (!Number.isSafeInteger(sceneReservation) || sceneReservation > worldGiOptions.maxBytes)
          throw new TerraStaticGlbRendererError('Multi-range textured source exceeds logical budget');
        const candidate = createWorldGiMultiRangeOwner(device, { maxBytes: worldGiOptions.maxBytes,
          sceneReservedBytes: sceneReservation,
          maxPackedBytes: worldGiOptions.maxPackedBytes, maxRanges: cfg.maxRanges, maxGpuBuffers: cfg.maxGpuBuffers,
          ...(maskScene && worldGiOptions.alphaAwareMask ? {resolveMaskRange:createWorldGiMaskMaterialResolver({
            source,manifest:maskScene.manifest,materials:scene.parsed.materials,generation,
            uncertaintyBand:worldGiOptions.alphaAwareMask.uncertaintyBand,
            textureForMaterial:(_materialId,textureIndex)=>{
              if(textureIndex===null)return {textureView:layouts.fallbacks[0]!.createView(),sampler:layouts.sampler};
              const binding=scene.baseColorBindings.get(textureIndex);
              if(!binding)throw new TerraStaticGlbRendererError('MASK scene base-color texture unavailable');
              return {textureView:binding.view,sampler:binding.sampler};
            },
          })}:{}),
          retainSource: () => ({ release() { void retainedScene; } }) });
        worldGiMulti = candidate;
        if(giLease){worldGiLease=giLease;admissionAdopted=true;}
        worldGiMultiStatus = { state: 'preparing', reason: null, sceneGeneration: generation, excludedBlendDraws: 0 };
        try {
          const snapshot = await candidate.prepare(source, {
            maxBytes: Math.min(worldGiOptions.maxBytes, 1024 ** 3), maxNodeBufferBytes: 128 * 1024 * 1024,
            maxTriangles: cfg.maxTrianglesPerRange, maxInstances: 2048,
          }, { generation, isCurrent: current });
          if (!current() || worldGiMulti !== candidate) throw new TerraStaticGlbRendererError('World GI scene changed');
          worldGiMultiSource = source;
          worldGiMaskManifest = maskScene?.manifest;
          worldGiMultiStatus = { state: 'ready', reason: null, sceneGeneration: generation, excludedBlendDraws: snapshot.excludedBlendDraws, rangeCount: snapshot.layout==='mask-mip0' ? snapshot.maskEntries!.length : snapshot.entries.length };
        } catch (error) {
          if (current() && worldGiMulti === candidate) {
            worldGiMultiStatus = { state: 'unavailable', reason: error instanceof Error ? error.message : String(error), sceneGeneration: generation, excludedBlendDraws: 0 };
            worldGiMulti = undefined;
            const retirement = candidate.dispose(); worldGiMultiRetirement = retirement;
            if(giLease&&worldGiLease===giLease){worldGiLease=undefined;const leaseRetirement=retirement.then(()=>{giLease.release();});
              worldGiLeaseRetirement=leaseRetirement;void leaseRetirement.then(()=>{if(worldGiLeaseRetirement===leaseRetirement)worldGiLeaseRetirement=undefined;},()=>undefined);}
            void retirement.then(() => { if (worldGiMultiRetirement === retirement) worldGiMultiRetirement = undefined; }, () => { if (worldGiMultiRetirement === retirement) worldGiMultiRetirement = undefined; });
          }
          throw error;
        }
        }finally{if(giLease&&!admissionAdopted)giLease.release();}
      } else {
        await worldGi!.prepare(draws, generation, current, captureUv);
      }
    },
    async createWorldSkyVisibility(records,count,limits) {
      assertReady();
      const scene=sceneOwner.current,generation=worldGiGeneration,snapshot=worldGiMulti?.current;
      if (!scene || !snapshot || snapshot.layout!=='mask-mip0' || snapshot.excludedBlendDraws!==0 || sceneOwner.pendingCount)
        throw new TerraStaticGlbRendererError('World sky visibility requires a complete static MASK-aware BVH');
      const current=()=>status==='ready'&&!disposing&&sceneOwner.current===scene&&worldGiGeneration===generation&&worldGiMulti?.current===snapshot;
      if(!limits.worldBounce)return createWorldGiSkyVisibility(device,{snapshot,records,count,...limits,isCurrent:current,
        raceDeviceLoss,waitForRetirement:waitForSafeGpuRetirement});
      const source=worldGiMultiSource,manifest=worldGiMaskManifest;
      if(!source||!manifest||scene.source.kind!=='gltf')throw new TerraStaticGlbRendererError('World bounce source unavailable');
      const ids=[...new Set(manifest.map(item=>item.materialId))];
      const materials=prepareWorldGiMaskDonorBatches({snapshot,manifest,generation,ids,materials:scene.materialDescriptors.materials,
        rawDocument:scene.source.shadowDocument,textures:scene.baseColorBindings,
        options:{diagnosticMetallic:true,allowDoubleSidedDonors:true,allowColorEmission:true,normalTransformSupported:true,pbrTextureSets:scene.pbrTextureSets}});
      // The MASK-aware traversal above remains authoritative for visibility. The attribute-only
      // snapshots use the same certified immutable geometry; they do not perform visibility.
      const attributeSource={...source,maskDraws:0};
      const entries=manifest.map(item=>({geometryId:item.geometryId,primitive:item.primitive}));
      let reserved=0;
      const reserve=(bytes:number)=>{if(reserved+bytes>limits.maxBytes)throw Error('World bounce attribute budget exceeded');reserved+=bytes;
        let released=false;return {release(){if(!released){released=true;reserved-=bytes;}}};};
      const common={sceneGeneration:generation,maxBytes:limits.maxBytes,maxBufferBytes:Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,128*1024*1024),
        sceneReservedBytes:0,isCurrent:current,reserve,retainSource:()=>({release(){void scene;}})};
      let uv:Awaited<ReturnType<typeof snapshotWorldGiOriginalUvAsync>>|undefined;
      let colors:Awaited<ReturnType<typeof snapshotWorldGiOriginalColors>>|undefined;
      let donor:Awaited<ReturnType<typeof createWorldGiScreenDonor>>|undefined;
      try{
        uv=await snapshotWorldGiOriginalUvAsync(attributeSource,entries,common);
        colors=await snapshotWorldGiOriginalColors(attributeSource,entries,uv,{...common,maxWork:100_000_000});
        donor=await createWorldGiScreenDonor(device,{records,count,uv:uv.uv,indices:uv.indices,geometry:uv.geometry,colors:colors.colors,
          materials,whiteView:layouts.fallbacks[0]!.createView(),whiteSampler:layouts.sampler,maxBytes:limits.maxBytes-reserved,
          isCurrent:current,raceDeviceLoss,waitForRetirement:waitForSafeGpuRetirement});
        const sky=await createWorldGiSkyVisibility(device,{snapshot,records,count,...limits,donor,isCurrent:current,
          raceDeviceLoss,waitForRetirement:waitForSafeGpuRetirement});
        const originalDispose=sky.dispose,ownedDonor=donor,ownedUv=uv,ownedColors=colors;
        return {...sky,bytes:sky.bytes+donor.bytes+reserved,async dispose(){await originalDispose();await ownedDonor.dispose();ownedUv.release();ownedColors.release();}};
      }catch(error){await donor?.dispose();colors?.release();uv?.release();throw error;}
    },
    get patchGiStatus() {
      if (status === 'lost') return Object.freeze({ state: 'lost', reason: 'WebGPU device lost', patchCount: 0 });
      if (status === 'disposed' || disposing) return Object.freeze({ state: 'disposed', reason: 'Renderer disposed', patchCount: 0 });
      if (!patchGiLayouts || !patchGiCoordinator) return Object.freeze({ state: 'unsupported', reason: patchGiUnavailableReason ?? 'Patch GI pipeline unavailable', patchCount: 0 });
      if (patchGiUnavailableReason) return Object.freeze({ state: 'unsupported', reason: patchGiUnavailableReason, patchCount: 0 });
      if (!sceneOwner.current) return Object.freeze({ state: 'idle', reason: null, patchCount: 0 });
      if (sceneOwner.current.morphSkin) return Object.freeze({ state: 'unsupported', reason: 'Patch GI does not support morph+skin scenes', patchCount: 0 });
      if (sceneOwner.current.animations?.length) return Object.freeze({ state: 'unsupported', reason: 'Patch GI does not support animated scenes', patchCount: 0 });
      if (sceneOwner.current.worldOverrides.size > 0) return Object.freeze({ state: 'unsupported', reason: 'Patch GI does not support instance world overrides', patchCount: 0 });
      if (!sceneOwner.current.patchGiInput) return Object.freeze({ state: 'unsupported', reason: sceneOwner.current.patchGiReason ?? 'Selected scene is outside the patch GI subset', patchCount: 0 });
      if (!sceneOwner.current.patchGiDraws) return Object.freeze({ state: 'unsupported', reason: sceneOwner.current.patchGiReason ?? 'Patch GI geometry is unavailable', patchCount: 0 });
      return Object.freeze({ state: 'ready', reason: null, patchCount: sceneOwner.current.patchGiInput.raster.patchCount });
    },
    get gpuLodStatus(): TerraStaticGlbRendererGpuLodStatus {
      if (status === 'lost') return { state: 'lost', reason: 'WebGPU device lost', workBudgetSourceOnlyPrimitiveCount: null };
      if (status === 'disposed' || disposing) return { state: 'disposed', reason: 'Renderer disposed', workBudgetSourceOnlyPrimitiveCount: null };
      const count = gpuLodStatus.state === 'idle' || gpuLodStatus.state === 'preparing' ? null :
        sceneOwner.current?.gpuLod?.workBudgetSourceOnlyPrimitiveCount ?? sceneOwner.current?.gpuLodFailure?.workBudgetSourceOnlyPrimitiveCount ?? null;
      return Object.freeze({ ...gpuLodStatus, workBudgetSourceOnlyPrimitiveCount: count });
    },
    get gpuLodDiagnostics() { return sceneOwner.current?.gpuLodLastSample ?? null; },
    get gpuTimingStatus() { return timingProfiler?.status ?? Object.freeze({ state: 'disabled' as const, reason: 'GPU timing is opt-in', sample: null }); },
    get cpuTimingStatus() {
      const frameId = status === 'ready' && !disposing ? lastFrame?.frameId : undefined;
      return cpuProfiler?.status(frameId) ?? disabledStaticRendererCpuTiming;
    },
    get lastFrameDiagnostics() {
      if (!lastFrame || status !== 'ready' || disposing) return null;
      return Object.freeze({ ...lastFrame, gpuLodSample: lastFrame.mode === 'gpu-indirect' ? sceneOwner.current?.gpuLodLastSample ?? null : null });
    },
    get activeDrawCount() { return worldStreaming ? worldDrawCount : mixedScene?.drawCount ?? sceneOwner.current?.draws.length ?? 0; },
    get morphSkinClip() { return sceneOwner.current?.morphSkin?.clip ?? null; },
    get morphSkinClips() { return sceneOwner.current?.morphSkin?.clips ?? Object.freeze([]); },
    async selectMorphSkinClip(index) {
      assertReady();
      if (!Number.isSafeInteger(index) || index < 0) throw new TerraStaticGlbRendererError('Morph+skin clip index must be a non-negative safe integer');
      return sceneOwner.enqueue(async () => {
        assertReady();
        const scene = sceneOwner.current;
        if (!scene?.morphSkin) throw new TerraStaticGlbRendererError('Active scene has no morph+skin PNT clip');
        scene.morphSkin.selectClip(index);
        scene.morphSkinPoseRevision = (scene.morphSkinPoseRevision ?? 0) + 1;
        scene.morphSkinElapsed = 0;
        scene.morphSkinLoop = false;
        lastFrame = null;
        diagnosticsToken += 1;
      });
    },
    async setMorphSkinTime(elapsedSeconds, options = {}) {
      assertReady(); validateAnimationSeconds(elapsedSeconds, 'Morph+skin elapsed time');
      if (!options || typeof options !== 'object' || (options.loop !== undefined && typeof options.loop !== 'boolean')) throw new TerraStaticGlbRendererError('Morph+skin loop must be a boolean');
      const loop = options.loop ?? false;
      return sceneOwner.enqueue(async () => {
        assertReady();
        if (!sceneOwner.current?.morphSkin) throw new TerraStaticGlbRendererError('Active scene has no morph+skin PNT clip');
        if ((sceneOwner.current.morphSkinElapsed ?? 0) !== elapsedSeconds || (sceneOwner.current.morphSkinLoop ?? false) !== loop) {
          sceneOwner.current.morphSkinPoseRevision = (sceneOwner.current.morphSkinPoseRevision ?? 0) + 1;
        }
        sceneOwner.current.morphSkinElapsed = elapsedSeconds; sceneOwner.current.morphSkinLoop = loop;
      });
    },
    get animations() { return Object.freeze((sceneOwner.current?.animations ?? []).map(clip => Object.freeze({ index: clip.animationIndex, startTime: clip.startTime, duration: clip.duration }))); },
    get animationState() { return Object.freeze({ clipIndex: sceneOwner.current?.animationClipIndex ?? null, playing: sceneOwner.current?.animationPlaying ?? false, elapsedSeconds: sceneOwner.current?.animationElapsed ?? 0, loop: sceneOwner.current?.animationLoop ?? false }); },
    async selectAnimation(index, options = {}) {
      assertReady();
      if (index !== null && (!Number.isSafeInteger(index) || index < 0)) throw new TerraStaticGlbRendererError('Animation index must be a non-negative safe integer or null');
      if (!options || typeof options !== 'object' || (options.loop !== undefined && typeof options.loop !== 'boolean')) throw new TerraStaticGlbRendererError('Animation loop must be a boolean');
      const loop = options.loop ?? false;
      return sceneOwner.enqueue(async () => {
        const scene = requireAnimationScene();
        if (index !== null && index >= scene.animations!.length) throw new TerraStaticGlbRendererError('Animation index is not available in the active scene');
        applyAnimationPose(scene, index === null ? undefined : index, 0, loop);
        scene.animationPlaying = false;
      });
    },
    async setAnimationPlaying(playing) {
      assertReady();
      if (typeof playing !== 'boolean') throw new TerraStaticGlbRendererError('playing must be a boolean');
      return sceneOwner.enqueue(async () => { const scene = requireAnimationScene(); if (scene.animationClipIndex === undefined) throw new TerraStaticGlbRendererError('Select an animation before changing playback'); scene.animationPlaying = playing; });
    },
    async sampleAnimation(elapsedSeconds) {
      assertReady(); validateAnimationSeconds(elapsedSeconds, 'Animation elapsed time');
      return sceneOwner.enqueue(async () => { const scene = requireAnimationScene(); if (scene.animationClipIndex === undefined) throw new TerraStaticGlbRendererError('Select an animation before sampling'); applyAnimationPose(scene, scene.animationClipIndex, elapsedSeconds, scene.animationLoop ?? false); });
    },
    async mixAnimations(layers) {
      assertReady();
      const snapshot = snapshotAnimationLayers(layers);
      return sceneOwner.enqueue(async () => applyAnimationMix(requireAnimationScene(), mixer => mixer.apply(snapshot)));
    },
    async crossfadeAnimations(from, to, progress) {
      assertReady();
      const start = snapshotAnimationLayers(from);
      const end = snapshotAnimationLayers(to);
      return sceneOwner.enqueue(async () => applyAnimationMix(requireAnimationScene(), mixer => mixer.crossfade(start, end, progress)));
    },
    async advanceAnimation(deltaSeconds) {
      assertReady(); validateAnimationSeconds(deltaSeconds, 'Animation delta time');
      return sceneOwner.enqueue(async () => { const scene = requireAnimationScene(); if (scene.animationClipIndex === undefined) throw new TerraStaticGlbRendererError('Select an animation before advancing'); if (!scene.animationPlaying) return; const elapsed = (scene.animationElapsed ?? 0) + deltaSeconds; validateAnimationSeconds(elapsed, 'Animation elapsed time'); applyAnimationPose(scene, scene.animationClipIndex, elapsed, scene.animationLoop ?? false); });
    },
    pickRay(origin, direction) {
      assertReady();
      if (mixedScene) return mixedScene.pickRay(origin, direction);
      const hit = pickTerraStaticRendererScene(sceneOwner.current, origin, direction);
      const instance = hit && sceneOwner.current?.scene.meshInstances[hit.instanceIndex];
      const handle = instance && sceneOwner.current?.instancePool?.handles.get(instance);
      return hit && handle ? Object.freeze({ ...hit, programmaticHandle: handle }) : hit;
    },
    async pickAlphaAtCursor(input) {
      assertReady();
      if (!alphaPickingEnabled) return { state: 'unsupported', reason: 'Alpha picking is opt-in' };
      const scene = sceneOwner.current;
      if (!scene) return { state: 'unsupported', reason: 'No scene is loaded' };
      if (scene.morphSkin || scene.animations?.length || scene.worldOverrides.size || scene.hasBlend) {
        return { state: 'unsupported', reason: 'Alpha picking supports static OPAQUE/MASK scenes without instance overrides' };
      }
      if (!scene.alphaPicker) return { state: 'unsupported', reason: scene.alphaPickingReason ?? 'Alpha picking is unavailable for this scene' };
      if (alphaPickPending) return { state: 'unsupported', reason: 'An alpha picking request is already pending' };
      let snapshot: CursorRayInput;
      try {
        if (input?.cursor?.length !== 2 || input?.inverseViewProjection?.length !== 16 || !input.viewport) {
          return { state: 'unsupported', reason: 'Invalid cursor ray input' };
        }
        snapshot = { cursor: Array.from(input.cursor), viewport: { ...input.viewport },
          inverseViewProjection: Array.from(input.inverseViewProjection) };
      } catch {
        return { state: 'unsupported', reason: 'Invalid cursor ray input' };
      }
      alphaPickPending = true;
      try {
        const result = await scene.alphaPicker.pick(snapshot);
        if (disposing || status !== 'ready' || sceneOwner.current !== scene || scene.worldOverrides.size) {
          return { state: 'unsupported', reason: 'Scene or device changed while alpha picking was pending' };
        }
        return result;
      } finally {
        alphaPickPending = false;
      }
    },
    getSceneWorldBounds() {
      assertReady();
      return mixedScene ? mixedScene.getWorldBounds() : getTerraStaticRendererWorldBounds(sceneOwner.current);
    },
    getMorphSkinWorldBounds(options = {}) {
      const unavailable = (reason: string): TerraStaticMorphBoundsResult => ({ state: 'unavailable', reason });
      if (disposing || status !== 'ready') return Promise.resolve(unavailable('Renderer is unavailable'));
      if (!options || typeof options !== 'object') return Promise.resolve(unavailable('Invalid morph bounds options'));
      const maxBytes = options.maxReadbackBytes ?? 16 * 1024 * 1024;
      if (!Number.isSafeInteger(maxBytes) || maxBytes < 1 || maxBytes > 64 * 1024 * 1024) {
        return Promise.resolve(unavailable('maxReadbackBytes must be a safe integer in [1, 67108864]'));
      }
      if (morphBoundsPending) return Promise.resolve(unavailable('A morph bounds readback is already pending'));
      const scene = sceneOwner.current, owner = scene?.morphSkin;
      if (!scene || !owner) return Promise.resolve(unavailable('Active scene is not morph+skin'));
      const revision = scene.morphSkinPoseRevision ?? 0, frameId = scene.morphSkinCommittedFrameId;
      if (scene.morphSkinCommittedRevision !== revision || frameId === undefined || !scene.morphSkinWorld) {
        return Promise.resolve(unavailable('Render the current morph+skin pose before requesting bounds'));
      }
      const current = () => !disposing && status === 'ready' && sceneOwner.current === scene && scene.morphSkin === owner &&
        (scene.morphSkinPoseRevision ?? 0) === revision && scene.morphSkinCommittedRevision === revision;
      let readback: ReturnType<typeof createTerraMorphBoundsReadback> | undefined;
      morphBoundsPending = true;
      try {
        const sources = owner.getBoundsSources().map(source => {
          const modelMatrix = scene.morphSkinWorld!.get(source.key.nodeIndex);
          if (!modelMatrix) throw new TerraStaticGlbRendererError('Morph bounds model snapshot is unavailable');
          return { ...source, modelMatrix };
        });
        const encoder = device.createCommandEncoder({ label: 'Terra morph bounds snapshot' });
        readback = createTerraMorphBoundsReadback(device, encoder, sources, { maxBytes, isCurrent: current, lifetime: gpuLifetime });
        // This submission must happen synchronously: a later render reuses deformer buffers.
        device.queue.submit([encoder.finish()]);
      } catch (error) {
        try { readback?.cancel(); } catch { /* Preserve snapshot error. */ }
        morphBoundsPending = false;
        return Promise.resolve(unavailable(error instanceof Error ? error.message : String(error)));
      }
      return readback.finish().then(bounds => {
        if (!current()) return { state: 'stale', reason: 'Morph pose or scene changed during readback' } as const;
        return { state: 'ready', bounds, frameId, poseRevision: revision } as const;
      }, error => {
        if (status === 'ready' && !disposing && !current()) return { state: 'stale', reason: 'Morph pose or scene changed during readback' } as const;
        return unavailable(error instanceof Error ? error.message : String(error));
      }).finally(() => { morphBoundsPending = false; });
    },
    pickMorphSkinPixel(pixel) {
      const unavailable = (reason: string): TerraStaticMorphPixelPickResult => ({ state:'unavailable', reason });
      const stale = (): TerraStaticMorphPixelPickResult => ({ state:'stale', reason:'Morph pose, camera, viewport or scene changed during picking' });
      if (disposing || status !== 'ready') return Promise.resolve(unavailable('Renderer is unavailable'));
      if (morphPixelPickPending) return Promise.resolve(unavailable('A morph pixel pick is already pending'));
      const scene = sceneOwner.current, owner = scene?.morphSkin, pickFrame = scene?.morphSkinPickFrame;
      if (!scene || !owner) return Promise.resolve(unavailable('Active scene is not morph+skin'));
      const revision = scene.morphSkinPoseRevision ?? 0, frameId = scene.morphSkinCommittedFrameId;
      if (!pickFrame || scene.morphSkinCommittedRevision !== revision || frameId === undefined || !scene.morphSkinWorld) {
        return Promise.resolve(unavailable('Render the current morph+skin pose before picking'));
      }
      if (!pixel || !Number.isSafeInteger(pixel.x) || !Number.isSafeInteger(pixel.y) ||
          pixel.x < 0 || pixel.y < 0 || pixel.x >= pickFrame.width || pixel.y >= pickFrame.height) {
        return Promise.resolve(unavailable('Pixel must be inside the committed backing-store viewport'));
      }
      const pixelX = pixel.x, pixelY = pixel.y;
      const models = new Map([...scene.morphSkinWorld].map(([key, value]) => [key, value.slice()]));
      const current = () => {
        if (disposing || status !== 'ready' || sceneOwner.current !== scene || scene.morphSkin !== owner ||
            (scene.morphSkinPoseRevision ?? 0) !== revision || scene.morphSkinCommittedRevision !== revision ||
            !scene.morphSkinPickFrame || !scene.morphSkinWorld) return false;
        const currentFrame = scene.morphSkinPickFrame;
        if (currentFrame.width !== pickFrame.width || currentFrame.height !== pickFrame.height ||
            currentFrame.viewProjection.some((value, index) => !Object.is(value, pickFrame.viewProjection[index])) ||
            models.size !== scene.morphSkinWorld.size) return false;
        for (const [key, model] of models) {
          const next = scene.morphSkinWorld.get(key);
          if (!next || next.some((value, index) => !Object.is(value, model[index]))) return false;
        }
        try { const viewport = viewportSize(); return viewport.width === pickFrame.width && viewport.height === pickFrame.height; }
        catch { return false; }
      };
      let sources: ReturnType<typeof owner.getBoundsSources>;
      const identity: Array<{ instanceIndex:number; nodeIndex:number; meshIndex:number; primitiveIndex:number }> = [];
      let draws: Array<{ objectId:number; positions:GPUBuffer; vertexCount:number; gateBuffer:GPUBuffer; index:GPUBuffer; indexCount:number; modelMatrix:Float32Array }>;
      try {
        if (!current()) return Promise.resolve(stale());
        sources = owner.getBoundsSources();
        if (sources.length !== scene.draws.length || sources.length < 1 || sources.length > 16) throw new Error('Morph pick draw mapping is unavailable');
        const used = new Set<DrawPrimitive>();
        draws = sources.map((source, index) => {
          const key = source.key;
          const draw = scene.draws.find(value => value.instance.nodeIndex === key.nodeIndex &&
            value.meshIndex === key.meshIndex && value.primitiveIndex === key.primitiveIndex);
          const modelMatrix = models.get(key.nodeIndex);
          const instanceIndex = draw ? scene.scene.meshInstances.indexOf(draw.instance) : -1;
          if (!draw || used.has(draw) || !modelMatrix || instanceIndex < 0 || draw.indexCount !== source.indexCount) {
            throw new Error('Morph pick source identity changed');
          }
          used.add(draw);
          identity.push({ instanceIndex, nodeIndex:key.nodeIndex, meshIndex:key.meshIndex, primitiveIndex:key.primitiveIndex });
          return { objectId:index + 1, positions:source.positions, vertexCount:source.vertexCount,
            gateBuffer:source.gateBuffer, index:draw.index, indexCount:source.indexCount, modelMatrix };
        });
      } catch (error) {
        return Promise.resolve(unavailable(error instanceof Error ? error.message : String(error)));
      }
      morphPixelPickPending = true;
      return (async (): Promise<TerraStaticMorphPixelPickResult> => {
        let picker: Awaited<ReturnType<typeof createTerraMorphPickOwner>> | undefined;
        try {
          picker = await createTerraMorphPickOwner(device, gpuLifetime);
          if (!current()) return status === 'ready' && !disposing ? stale() : unavailable('Renderer is unavailable');
          // Owner records and submits before its returned promise yields, so later renders cannot overwrite this snapshot first.
          const result = await picker.pick({ viewProjection:pickFrame.viewProjection, pixelX, pixelY,
            viewportWidth:pickFrame.width, viewportHeight:pickFrame.height, draws, isCurrent:current });
          if (!current()) return status === 'ready' && !disposing ? stale() : unavailable('Renderer is unavailable');
          if (result.state === 'stale') return stale();
          if (result.state === 'unavailable') return unavailable(result.reason);
          if (result.state === 'miss') return { state:'miss', frameId, poseRevision:revision };
          const hit = identity[result.objectId - 1];
          return hit ? { state:'hit', ...hit, frameId, poseRevision:revision } : unavailable('Morph pick returned an invalid object ID');
        } catch (error) {
          if (status === 'ready' && !disposing && !current()) return stale();
          return unavailable(error instanceof Error ? error.message : String(error));
        } finally {
          try { await picker?.dispose(); } finally { morphPixelPickPending = false; }
        }
      })();
    },
    getInstances() {
      assertReady();
      if (mixedScene) return mixedScene.getInstances();
      return Object.freeze((sceneOwner.current?.scene.meshInstances ?? []).map((instance, instanceIndex) => {
        const handle = sceneOwner.current?.instancePool?.handles.get(instance);
        return Object.freeze({ instanceIndex, nodeIndex: instance.nodeIndex, meshIndex: instance.meshIndex,
          ...(handle ? { programmaticHandle: handle } : {}),
          worldMatrix: new Float32Array(sceneOwner.current?.morphSkinWorld?.get(instance.nodeIndex) ?? sceneOwner.current?.worldOverrides.get(instance) ?? instance.node.worldMatrix),
        });
      }));
    },
    async setInstanceWorldTransform(instanceIndex, matrix) {
      assertReady();
      invalidateWorldGi();
      if (!Number.isSafeInteger(instanceIndex) || instanceIndex < 0) {
        throw new TerraStaticGlbRendererError('instanceIndex must be a non-negative safe integer');
      }
      let snapshot: Float32Array | undefined;
      if (matrix !== undefined) {
        if (matrix === null || typeof matrix !== 'object') {
          throw new TerraStaticGlbRendererError('world matrix must contain 16 finite values');
        }
        snapshot = matrixF32(matrix, 'world matrix');
        if (snapshot[3] !== 0 || snapshot[7] !== 0 || snapshot[11] !== 0 || snapshot[15] !== 1) {
          throw new TerraStaticGlbRendererError('world matrix must be affine');
        }
        try { packModel(snapshot); } catch (error) {
          throw new TerraStaticGlbRendererError('world matrix must have an invertible Float32 normal transform', { cause: error });
        }
      }
      return sceneOwner.enqueue(async () => {
        assertReady();
        const scene = sceneOwner.current;
        const instance = scene?.scene.meshInstances[instanceIndex];
        if (!scene || !instance) throw new TerraStaticGlbRendererError('instanceIndex is not in the active selected scene');
        if (scene.instancePool?.handles.has(instance)) throw new TerraStaticGlbRendererError('Use applyProgrammaticInstanceChanges for mutable instances');
        if (scene.morphSkin || scene.animations?.length) throw new TerraStaticGlbRendererError('Instance overrides are unsupported for animated scenes');
        const original = matrixF32(instance.node.worldMatrix, 'imported world matrix');
        const desired = snapshot ?? original;
        const current = scene.worldOverrides.get(instance) ?? original;
        if (desired.every((value, index) => value === current[index])) return;
        const restore = desired.every((value, index) => value === original[index]);

        // The LOD owner borrows scene buffers and captures world-space bounds.
        // Retire its readback and owner before changing the effective transform.
        gpuLodGeneration += 1;
        timingProfiler?.invalidate();
        if (gpuLodEnabled) gpuLodStatus = { state: 'idle', reason: null };
        scene.gpuLodFailure = undefined;
        scene.gpuLodLastSample = undefined;
        scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
        await scene.gpuLodReadbackTask;
        if (scene.gpuLod) {
          const oldLod = scene.gpuLod;
          scene.gpuLod = undefined;
          scene.gpuLodViewport = undefined;
          await oldLod.dispose();
          scene.gpuLodGi = undefined;
        }
        assertReady();
        if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('scene changed during instance transform update');
        if (scene.shadowMaskCasters) {
          const oldMask = scene.shadowMaskCasters;
          scene.shadowMaskCasters = undefined;
          await oldMask.dispose();
          assertReady();
          if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('scene changed during instance transform update');
        }
        if (scene.shadowCasters) {
          const oldShadow = scene.shadowCasters;
          scene.shadowCasters = undefined;
          await oldShadow.dispose();
          assertReady();
          if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('scene changed during instance transform update');
        }
        if (restore) scene.worldOverrides.delete(instance);
        else scene.worldOverrides.set(instance, new Float32Array(desired));
        patchGiCoordinator?.invalidate();
      });
    },
    async setSceneFromGltf(gltfFile, resourceFiles, limits = {}, sceneIndex) {
      requireReplaceableScene();
      if (worldStreaming) throw new TerraStaticGlbRendererError('Use loadWorldTile for a world-streaming renderer');
      if (sceneLedger && sceneOwner.pendingCount) {
        throw new TerraStaticGlbRendererError('Accounted scene mode permits one pending mutation');
      }
      invalidateWorldGi();
      const input = prepareStaticLocalGltf(gltfFile, resourceFiles, limits, {
        sceneIndex, limits: config.limits, assertReady, loadSceneBytes,
        accounting: sceneLedger && worldGiOptions?.sceneAccounting
          ? { ledger: sceneLedger, allowances: worldGiOptions.sceneAccounting } : undefined,
      });
      return sceneOwner.enqueue(async () => {
        assertReady();
        if (worldGiLeaseRetirement) await worldGiLeaseRetirement;
        await input.load();
      }, input.retainedBytes);
    },
    async setScene(glb, sceneIndex, options) {
      requireReplaceableScene();
      if (worldStreaming) throw new TerraStaticGlbRendererError('Use loadWorldTile for a world-streaming renderer');
      if(sceneLedger&&glb!==undefined)throw new TerraStaticGlbRendererError('Accounted scene mode requires local glTF input');
      invalidateWorldGi();
      if (glb === undefined) {
        return sceneOwner.enqueue(async () => {
          assertReady();
          if(sceneLedger&&worldGiLeaseRetirement)await worldGiLeaseRetirement;
          await sceneOwner.retire(publishActiveScene(undefined));
          releasePatchGiLightBinding();
        });
      }
      const byteLength = glb.byteLength;
      if (!Number.isSafeInteger(byteLength) || byteLength <= 0 || byteLength > maxInputBytes) {
        throw new TerraStaticGlbRendererError('GLB input must be non-empty and at most ' + maxInputBytes + ' bytes');
      }
      return sceneOwner.enqueueSnapshot(byteLength, () => {
        const bytes = glb instanceof Uint8Array ? new Uint8Array(glb) : new Uint8Array(glb.slice(0));
        const cpuEstimate = estimateStaticGlbCpuBytes(bytes);
        if (cpuEstimate > maxSceneCpuBytes) throw new TerraStaticGlbRendererError('Scene decoded/packed CPU estimate exceeds configured limit');
        return {
          bytes, cpuEstimate, sceneIndex,
          meshoptDecoder: options?.meshoptDecoder, dracoDecoder: options?.dracoDecoder, basisTranscoder: options?.basisTranscoder,
        };
      }, loadSceneBytes);
    },
    async loadSceneAsset(id, input, options) {
      const owner = requireMixedScene();
      const signal = options?.signal;
      signal?.throwIfAborted();
      if (input?.kind === 'programmatic') {
        let handle!: TerraSceneAssetHandle;
        await prepareProgrammatic(input.scene, {}, () => {
          const staged = owner.destination(id, signal);
          handle = staged.handle;
          return staged.destination;
        });
        return handle;
      }
      if (input?.kind !== 'glb') throw new TerraStaticGlbRendererError('Unknown scene asset input');
      const { bytes, sceneIndex, meshoptDecoder, dracoDecoder, basisTranscoder } = input;
      const length = bytes?.byteLength;
      if (!Number.isSafeInteger(length) || length <= 0 || length > maxInputBytes) {
        throw new TerraStaticGlbRendererError('Scene asset GLB exceeds the input limit');
      }
      return sceneOwner.enqueueSnapshot(length, () =>
        bytes instanceof Uint8Array ? new Uint8Array(bytes) : new Uint8Array(bytes.slice(0)), async captured => {
        assertReady();
        signal?.throwIfAborted();
        const { handle, destination } = owner.destination(id, signal);
        const cpuEstimate = estimateStaticGlbCpuBytes(captured);
        if (cpuEstimate > destination.limits.maxSceneCpuBytes) throw new TerraStaticGlbRendererError('Scene asset exceeds the remaining CPU budget');
        await loadSceneBytes({
          bytes: captured, sceneIndex, cpuEstimate, meshoptDecoder, dracoDecoder, basisTranscoder, destination,
        });
        return handle;
      });
    },
    getSceneAssetAnimationClips(handle) {
      return requireMixedScene().getAnimationClips(handle);
    },
    getSceneAssetNodeTransform(handle, name) {
      return requireMixedScene().getNodeTransform(handle, name);
    },
    applySceneInstanceChanges(changes) {
      return requireMixedScene().apply(changes);
    },
    async bindSceneInstanceGpuPoses(handles, source) {
      const owner = requireMixedScene();
      if (!Array.isArray(handles) || !handles.length || handles.length > owner.drawCount || !source?.buffer) {
        throw new TerraStaticGlbRendererError('GPU pose binding requires live handles and a source buffer');
      }
      const snapshot = [...handles];
      const input = { ...source, worldBounds: source.worldBounds && {
        min: [...source.worldBounds.min], max: [...source.worldBounds.max],
      } };
      return sceneOwner.enqueue(async () => {
        assertReady();
        return owner.bindGpuPoses(snapshot, input, assertReady);
      });
    },
    async releaseSceneAsset(handle) {
      const owner = requireMixedScene();
      return sceneOwner.enqueue(async () => {
        assertReady();
        await owner.release(handle);
      });
    },
    async loadWorldTile(id, glb, options) {
      assertReady();
      if (!worldStreaming) throw new TerraStaticGlbRendererError('World streaming is opt-in');
      if (typeof id !== 'string' || !id.trim() || id.length > 256) throw new TerraStaticGlbRendererError('Invalid world tile ID');
      const signal = options?.signal;
      const sceneIndex = options?.sceneIndex;
      const origin: WorldTile['origin'] = options?.origin ? [...options.origin] : [0, 0, 0];
      if (origin.length !== 3 || !origin.every(Number.isFinite)) {
        throw new TerraStaticGlbRendererError('World tile origin requires three finite coordinates');
      }
      signal?.throwIfAborted();
      const byteLength = glb.byteLength;
      if (!Number.isSafeInteger(byteLength) || byteLength <= 0 || byteLength > maxInputBytes) {
        throw new TerraStaticGlbRendererError('World tile GLB exceeds the input limit');
      }
      return sceneOwner.enqueueSnapshot(byteLength, () => (
        glb instanceof Uint8Array ? new Uint8Array(glb) : new Uint8Array(glb.slice(0))
      ), async bytes => {
        assertReady();
        signal?.throwIfAborted();
        if (worldTiles.has(id)) throw new TerraStaticGlbRendererError('World tile is already resident: ' + id);
        const limits = sceneOwner.remainingTileLimits(sceneLimits);
        const cpuEstimate = estimateStaticGlbCpuBytes(bytes);
        if (cpuEstimate > limits.maxSceneCpuBytes || limits.maxDrawCount < 1) {
          throw new TerraStaticGlbRendererError('World tile exceeds remaining CPU or draw budget');
        }
        await loadSceneBytes({ bytes, sceneIndex, cpuEstimate, destination: { id, origin, signal, limits } });
      });
    },
    async prepareWorldTileLod(id) {
      assertReady();
      if (!worldStreaming || !gpuLodEnabled) throw new TerraStaticGlbRendererError('World tile LOD requires worldStreaming and gpuLod');
      return sceneOwner.enqueue(async () => {
        assertReady();
        const tile = worldTiles.get(id);
        if (!tile || tile.retirement) throw new TerraStaticGlbRendererError('World tile is not resident: ' + id);
        const scene = tile.scene;
        const current = () => status === 'ready' && !disposing && worldTiles.get(id) === tile && !tile.retirement;
        const attachSurfaceGi = async () => {
          const snapshot = worldSurfaceGi;
          if (!snapshot) return;
          const isCurrent = () => current() && worldSurfaceGi === snapshot;
          const streams = await buildWorldSurfaceGiLodStreams(snapshot, tile, availableWorldLodBytes(), isCurrent);
          if (!streams) return;
          if (!isCurrent()) { streams.destroy(); return; }
          snapshot.lodReceivers.set(tile, streams);
          snapshot.packedReceivers.delete(tile);
          snapshot.lodGpuBytes += streams.gpuBytes;
          worldSurfaceGiLodBytes += streams.gpuBytes;
        };
        if (scene.gpuLod) {
          await attachSurfaceGi();
          return current() ? { state: 'ready' } : { state: 'fallback', reason: 'World LOD became stale' };
        }
        if (scene.draws.some(draw => usesExtendedDirectMaterial(draw) || (draw.primitive.materialIndex !== undefined &&
            scene.parsed.materials[draw.primitive.materialIndex]?.alphaMode !== 'OPAQUE'))) {
          return { state: 'fallback', reason: 'World LOD uses baseline OPAQUE materials' };
        }
        const available = availableWorldLodBytes();
        if (available <= 0) return { state: 'fallback', reason: 'World LOD budget exhausted' };
        const built = await measureStaticRendererSetup(cpuProfiler, 'lod-scene', () => createTerraStaticRendererGpuLodScene(device, {
          gpuLifetime,
          parsed: scene.parsed, materials: scene.materialDescriptors, draws: gpuLodDraws(scene),
          width: 1, height: 1, initialClipFromWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          sceneGeneration: 0, selectionOnly: true, maxGpuBytes: available,
          ...(directionalShadowOptions?.bakedSurfaceGi ? { surfaceGiVertexMapping: true as const } : {}),
          maxDrawItems: maxGpuLodDrawCount, maxGpuLodCpuSnapshotBytes, isCurrent: current,
        }));
        if (built.state === 'fallback') return { state: 'fallback', reason: built.reason };
        if (!current() || built.additionalGpuBytes > available || !built.owner.encodeSelectionOnly) {
          await built.dispose();
          return { state: 'fallback', reason: 'World LOD could not be published' };
        }
        scene.gpuLod = built;
        await attachSurfaceGi();
        return current() ? { state: 'ready' } : { state: 'fallback', reason: 'World LOD became stale' };
      });
    },
    renderWorldWithGpuLod: colorFrame.renderWorldWithGpuLod,
    async prepareWorldDirectionalShadows() {
      assertReady();
      if (!worldStreaming || !directionalShadowOptions) {
        throw new TerraStaticGlbRendererError('World directional shadows require worldStreaming and directionalShadow');
      }
      return sceneOwner.enqueue(async () => {
        assertReady();
        if (directionalShadowResources) return;
        const resources = await measureStaticRendererSetup(cpuProfiler, 'directional-shadow-pipelines', () => createTerraStaticDirectionalShadowResources(device, sceneFormat, directionalShadowOptions.mapSize ?? 1024, {
          sceneBuffer: layouts.sceneBuffer, sceneBytes: SCENE_BYTES, shBuffer: layouts.shBuffer, shBytes: DIFFUSE_SH_BYTES,
          materialLayout: layouts.material, modelLayout: layouts.model, indexedCasters: true,
          bakedSurfaceGi: directionalShadowOptions.bakedSurfaceGi,
          normalOcclusionUv, receiverPlanePcf: directionalShadowFilter === 'receiver-plane-pcf',
          hdrLinear: hdrEnabled, comparisonFilter: directionalShadowOptions.comparisonFilter,
        }));
        try { assertReady(); } catch (error) { resources.destroy(); throw error; }
        directionalShadowResources = resources;
      });
    },
    setWorldShadowCut(ids) {
      assertReady();
      if (!worldStreaming || !directionalShadowOptions) {
        throw new TerraStaticGlbRendererError('World directional shadows require worldStreaming and directionalShadow');
      }
      const next = ids === undefined ? undefined : new Map<string, WorldTile>();
      if (next && ids) {
        for (const id of ids) {
          const tile = worldTiles.get(id);
          if (!tile || tile.retirement || next.has(id)) throw new TerraStaticGlbRendererError('World shadow cut needs distinct resident tile IDs');
          if (tile.scene.draws.some(usesExtendedDirectMaterial)) throw new TerraStaticGlbRendererError('World shadow cut requires baseline materials');
          next.set(id, tile);
        }
      }
      worldShadowCut = next;
    },
    async bakeWorldSurfaceGi(options) {
      assertReady();
      if (!worldStreaming || !directionalShadowResources?.bakedSurfacePipelines) {
        throw new TerraStaticGlbRendererError('Prepare world directional shadows with bakedSurfaceGi enabled');
      }
      if (worldSurfaceGiJob) throw new TerraStaticGlbRendererError('A world surface GI bake is already running');
      if (!options.receivers.length) throw new TerraStaticGlbRendererError('World surface GI requires at least one receiver');
      options.signal?.throwIfAborted();
      const sun = snapshotStaticDirectionalLight(options.sun);
      const skylight = options.skylight && [...options.skylight] as StaticSurfaceGiOptions['skylight'];
      const work = options.work && { ...options.work };
      const residentTile = (id: string) => {
        const tile = worldTiles.get(id);
        if (!tile || tile.retirement) throw new TerraStaticGlbRendererError('World surface GI requires resident tiles');
        if (tile.scene.quantized || tile.scene.draws.some(draw => draw.blend || draw.doubleSided || usesExtendedDirectMaterial(draw))) {
          throw new TerraStaticGlbRendererError('World surface GI requires one-sided baseline OPAQUE or MASK geometry');
        }
        return tile;
      };
      const receivers = new Set(options.receivers.map(residentTile));
      const participants = new Set([...receivers, ...(options.donors ?? []).map(residentTile)]);
      let triangleCount = 0, vertexCount = 0;
      for (const tile of participants) triangleCount += tile.scene.sourceTriangleInstances;
      for (const tile of receivers) for (const draw of tile.scene.draws) vertexCount += draw.primitive.positions.length / 3;
      if (triangleCount > WORLD_SURFACE_GI_MAX_TRIANGLES || vertexCount > WORLD_SURFACE_GI_MAX_RECEIVER_VERTICES) {
        throw new TerraStaticGlbRendererError('World surface GI exceeds the triangle or receiver vertex budget');
      }
      const anchor = receivers.values().next().value!.origin;
      if (!options.keepPrevious) dropWorldSurfaceGi();
      const controller = new AbortController();
      const signal = options.signal ? AbortSignal.any([options.signal, controller.signal]) : controller.signal;
      const completion = (async () => {
        await worldSurfaceGiRetirement;
        assertReady();
        signal.throwIfAborted();
        const tiles = [...participants];
        const prefixes = tiles.map((_, index) => index + '/');
        const packed = await bakeSurfaceGiSources(device, tiles.map(({ scene, origin }, index) => ({
          prefix: prefixes[index]!,
          source: extractStaticGeometry({ ...scene.parsed, materialDescriptors: scene.materialDescriptors }, {
            maxTriangles: WORLD_SURFACE_GI_MAX_TRIANGLES,
            worldOffset: [origin[0] - anchor[0], origin[1] - anchor[1], origin[2] - anchor[2]],
          }),
          receives: receivers.has(tiles[index]!),
        })), {
          direction: [sun.unit[0]!, sun.unit[1]!, sun.unit[2]!],
          radiance: [sun.radiance[0]!, sun.radiance[1]!, sun.radiance[2]!],
          skylight, work, signal,
        });
        assertReady();
        signal.throwIfAborted();
        return sceneOwner.enqueue(async () => {
          assertReady();
          signal.throwIfAborted();
          const gpuReceivers = new Map<WorldTile, ReadonlyMap<DrawPrimitive, GPUBuffer>>();
          const snapshot: WorldSurfaceGiSnapshot = {
            sun, participants, receivers: gpuReceivers, packedReceivers: new Map(), lodReceivers: new Map(), lodGpuBytes: 0,
          };
          const buffers: GPUBuffer[] = [];
          const scopes = { count: 0 };
          try {
            device.pushErrorScope('out-of-memory'); scopes.count++;
            device.pushErrorScope('validation'); scopes.count++;
            for (const [index, tile] of tiles.entries()) {
              if (!receivers.has(tile)) continue;
              const draws = new Map<DrawPrimitive, GPUBuffer>();
              const packedDraws = new Map<DrawPrimitive, Uint16Array<ArrayBuffer>>();
              for (const draw of tile.scene.draws) {
                const key = prefixes[index]! + surfaceGiDrawKey(draw.instance.nodeIndex, draw.meshIndex, draw.primitiveIndex);
                const coefficients = packed.get(key);
                if (!coefficients || coefficients.byteLength !== draw.primitive.positions.length / 3 * SURFACE_GI_VERTEX_BYTES) {
                  throw new TerraStaticGlbRendererError('World surface GI coefficient count does not match the draw');
                }
                const buffer = device.createBuffer({ label: 'Terra world surface GI coefficients', size: coefficients.byteLength,
                  usage: GPUBufferUsage.VERTEX, mappedAtCreation: true });
                buffers.push(buffer);
                new Uint16Array(buffer.getMappedRange()).set(coefficients);
                buffer.unmap();
                draws.set(draw, buffer);
                if (gpuLodEnabled) packedDraws.set(draw, coefficients);
              }
              gpuReceivers.set(tile, draws);
              if (packedDraws.size) snapshot.packedReceivers.set(tile, packedDraws);
            }
            const error = (await popErrorScopes(device, scopes)).find(Boolean);
            if (error) throw new TerraStaticGlbRendererError('World surface GI upload failed: ' + error.message);
            assertReady();
            signal.throwIfAborted();
            const isCurrent = () => status === 'ready' && !disposing && !signal.aborted;
            const available = snapshot.packedReceivers.size ? availableWorldLodBytes() : 0;
            for (const tile of snapshot.packedReceivers.keys()) {
              const streams = await buildWorldSurfaceGiLodStreams(snapshot, tile, available - snapshot.lodGpuBytes, isCurrent);
              if (streams) {
                snapshot.lodReceivers.set(tile, streams);
                snapshot.packedReceivers.delete(tile);
                snapshot.lodGpuBytes += streams.gpuBytes;
              }
              assertReady();
              signal.throwIfAborted();
            }
            const previous = worldSurfaceGi;
            worldSurfaceGi = snapshot;
            worldSurfaceGiLodBytes += snapshot.lodGpuBytes;
            retireWorldSurfaceGi(previous);
            return { gpuBytes: vertexCount * SURFACE_GI_VERTEX_BYTES + snapshot.lodGpuBytes, triangleCount };
          } catch (error) {
            await popErrorScopes(device, scopes).catch(() => []);
            for (const streams of snapshot.lodReceivers.values()) streams.destroy();
            for (const buffer of buffers) buffer.destroy();
            throw error;
          }
        });
      })();
      worldSurfaceGiJob = { controller, participants, completion };
      try { return await completion; }
      finally { worldSurfaceGiJob = undefined; }
    },
    clearWorldSurfaceGi() {
      assertReady();
      clearWorldSurfaceGi();
    },
    setWorldRenderCut(ids) {
      assertReady();
      if (!worldStreaming) throw new TerraStaticGlbRendererError('World streaming is opt-in');
      const nextIds = new Set<string>();
      const nextCut: WorldTile[] = [];
      let draws = 0, triangles = 0;
      for (const id of ids) {
        const tile = worldTiles.get(id);
        if (!tile || tile.retirement || nextIds.has(id)) throw new TerraStaticGlbRendererError('World cut needs distinct resident tile IDs');
        nextIds.add(id);
        nextCut.push(tile);
        draws += tile.scene.draws.length;
        triangles += tile.scene.sourceTriangleInstances;
      }
      worldCutIds = nextIds;
      worldCut = nextCut;
      worldDrawCount = draws;
      worldTriangleCount = triangles;
      lastFrame = null;
      diagnosticsToken += 1;
      timingProfiler?.invalidate();
    },
    async releaseWorldTile(id) {
      assertReady();
      if (!worldStreaming) throw new TerraStaticGlbRendererError('World streaming is opt-in');
      const tile = worldTiles.get(id);
      if (!tile) return;
      if (worldCutIds.has(id) || worldShadowCut?.has(id)) {
        throw new TerraStaticGlbRendererError('Remove the world tile from the render and shadow cuts before releasing it');
      }
      if (worldSurfaceGi?.participants.has(tile)) dropWorldSurfaceGi();
      if (worldSurfaceGiJob?.participants.has(tile)) worldSurfaceGiJob.controller.abort();
      return sceneOwner.releaseTile(id, tile);
    },
    async setProgrammaticScene(scene, options = {}) {
      requireReplaceableScene();
      return prepareProgrammatic(scene, options);
    },
    updateProgrammaticMaterials,
    applyProgrammaticInstanceChanges(changes) {
      assertReady();
      const scene = sceneOwner.current, pool = scene?.instancePool;
      if (!scene || !pool || scene.source.kind !== 'programmatic') throw new TerraStaticGlbRendererError('Enable programmatic instance capacity when loading the scene');
      const { materialSlots } = scene.source;
      if (sceneOwner.pendingCount) throw new TerraStaticGlbRendererError('A scene operation is pending');
      const plan = pool.entries.prepare(changes, input => {
        const matrix = matrixF32(input, 'programmatic instance world matrix');
        if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
          throw new TerraStaticGlbRendererError('Programmatic instance world matrix must be affine');
        }
        return matrix;
      });
      if (!plan.created.length && !plan.updated.length && !plan.removed.length) return [];
      const prepare = (record: ProgrammaticInstanceRecord, updating: boolean) => {
        const previous = updating ? pool.draws.get(record.handle.id)! : undefined;
        const instance = previous?.instance ?? {
          meshIndex: record.meshIndex, nodeIndex: scene.scene.nodes.length + record.slot,
          node: new Node(record.handle.id, record.worldMatrix),
        };
        const geometry = pool.meshes[record.meshIndex]!;
        validateProgrammaticMaterialGeometry(geometry.primitive, materialSlots.get(record.materialIndex)!.textures);
        const materialGroup = pool.materials.get(record.materialIndex)!;
        const draw: DrawPrimitive = previous?.materialGroup === materialGroup ? previous : {
          ...geometry, instance, meshIndex: record.meshIndex, primitiveIndex: 0,
          programmaticHandle: record.handle, programmaticMaterialIndex: record.materialIndex,
          modelBuffer: pool.buffer, modelGroup: pool.groups[record.slot]!,
          materialGroup, doubleSided: scene.parsed.materials[record.materialIndex]!.doubleSided, blend: false,
          sortCenter: [0,0,0], usesIorClearcoatPipeline: false, usesIorSpecularPipeline: false,
          usesIorSpecularClearcoatPipeline: false, usesSheenPipeline: false, usesLayeredPipeline: false,
        };
        const priorMatrix = previous?.instance.node.localMatrix;
        const changed = !previous || record.worldMatrix.some((value, index) => value !== priorMatrix![index]);
        return { record, draw, previous, model: changed ? Float32Array.from(packModel(record.worldMatrix)) : undefined };
      };
      const updated = plan.updated.map(record => prepare(record, true));
      const created = plan.created.map(record => prepare(record, false));
      // Validation and Float32 model preparation are finished before publishing the batch.
      for (const { handle, slot } of plan.removed) {
        pool.handles.delete(pool.draws.get(handle.id)!.instance);
        pool.draws.delete(handle.id);
        pool.dirtyModels.delete(slot);
      }
      for (const { record, draw, model } of [...updated, ...created]) {
        if (model) {
          draw.instance.node.setLocalMatrix(record.worldMatrix);
          pool.dirtyModels.set(record.slot, model);
        }
        pool.draws.set(record.handle.id, draw);
        pool.handles.set(draw.instance, record.handle);
      }
      pool.entries.commit(plan);
      if (created.length || plan.removed.length || updated.some(item => item.model !== undefined)) pool.shadowBounds = undefined;
      if (created.length || plan.removed.length || updated.some(item => item.draw !== item.previous)) {
        const draws = [...pool.draws.values()];
        const instances = [...pool.authoredInstances, ...draws.map(draw => draw.instance)];
        scene.scene = { ...scene.scene, meshInstances: instances, getNode: index => scene.scene.nodes[index] ??
          draws.find(draw => draw.instance.nodeIndex === index)?.instance.node };
        scene.parsed = { ...scene.parsed, scene: scene.scene };
        scene.draws = [...pool.authoredDraws, ...draws];
        scene.sourceTriangleInstances = scene.draws.reduce((count, draw) => count + draw.indexCount / 3, 0);
      }
      lastFrame = null;
      diagnosticsToken += 1;
      return Object.freeze(plan.created.map(record => record.handle));
    },
    getProgrammaticSceneState() {
      assertReady();
      const source = sceneOwner.current?.source;
      if (!source || source.kind !== 'programmatic') return null;
      return Object.freeze({
        sceneGeneration: source.generation, poseRevision: source.poseRevision,
        nodes: Object.freeze(source.updateState.localMatrices.map((localMatrix, nodeIndex) => Object.freeze({
          nodeIndex, parentIndex: source.updateState.parentIndices[nodeIndex]! < 0 ? null : source.updateState.parentIndices[nodeIndex]!,
          localMatrix: new Float32Array(localMatrix),
        }))),
        lights: Object.freeze(source.updateState.lightBindings.map((light, lightIndex) => Object.freeze({
          ...light, lightIndex, color: Object.freeze([...light.color]) as readonly [number,number,number],
        }))),
      });
    },
    async updateProgrammaticScene(update) {
      assertReady();
      invalidateWorldGi();
      if (sceneOwner.pendingCount >= 16) throw new TerraStaticGlbRendererError('Too many queued scene operations');
      const nodeCount = Array.isArray(update?.nodes) ? update.nodes.length : 0;
      const lightCount = Array.isArray(update?.lights) ? update.lights.length : 0;
      if (nodeCount > 4096 || lightCount > 8 || nodeCount * 80 + lightCount * 64 > maxPendingInputBytes - sceneOwner.pendingInputBytes) {
        throw new TerraStaticGlbRendererError('Programmatic update exceeds pending snapshot budget');
      }
      const input = snapshotTerraProgrammaticSceneUpdate(update);
      const inputBytes = input.nodes.length * 80 + input.lights.length * 64;
      return sceneOwner.enqueue(async () => {
        assertReady();
        const scene = sceneOwner.current;
        if (!scene || scene.source.kind !== 'programmatic' || scene.source.generation !== input.sceneGeneration) {
          throw new TerraStaticGlbRendererError('Programmatic scene generation is stale');
        }
        const source = scene.source;
        if (scene.worldOverrides.size) throw new TerraStaticGlbRendererError('Programmatic updates do not support instance world overrides');
        if (source.poseRevision >= Number.MAX_SAFE_INTEGER) throw new TerraStaticGlbRendererError('Programmatic pose revision exhausted');
        const workspace = estimateTerraProgrammaticUpdateWorkspaceBytes(source.updateState);
        if (!Number.isSafeInteger(workspace) || source.cpuReservation + workspace + inputBytes > maxSceneCpuBytes) {
          throw new TerraStaticGlbRendererError('Programmatic update exceeds configured CPU workspace budget');
        }
        const prepared = prepareTerraProgrammaticSceneUpdate(source.updateState, input);
        const packet = { lights: prepared.lights, packet: packTerraPatchGiPbrDirectLights(prepared.lights) };
        const geometryChanged = input.nodes.some(item => {
          const prior = source.updateState.localMatrices[item.nodeIndex];
          return !prior || item.localMatrix.some((value, index) => !Object.is(value, prior[index]));
        });
        let giCandidate: ReturnType<typeof rebindProgrammaticGiCandidate> | undefined;
        if (geometryChanged && scene.patchGiInput && scene.patchGiDraws) {
          const giWorkspace = estimateProgrammaticStagedGiWorkspaceBytes(scene.parsed, prepared.updateState, scene.patchGiInput.raster.patchCount);
          const stagedCpu = source.cpuReservation + workspace + inputBytes + giWorkspace;
          if (!Number.isSafeInteger(stagedCpu) || stagedCpu > maxSceneCpuBytes) {
            throw new TerraStaticGlbRendererError('Programmatic GI update exceeds configured CPU workspace budget');
          }
          const stagedScene = createProgrammaticStagedGiScene(scene.parsed, prepared.updateState);
          const stagedGi = prepareCanonicalProgrammaticPatchGi(scene, stagedCpu, 0, maxSceneCpuBytes, maxSceneGpuBytes, stagedScene);
          giCandidate = rebindProgrammaticGiCandidate(scene, stagedGi);
        }
        const ensureCurrent = () => {
          assertReady();
          if (sceneOwner.current !== scene || scene.source !== source || source.generation !== input.sceneGeneration) {
            throw new TerraStaticGlbRendererError('Programmatic scene changed during update');
          }
        };
        if (geometryChanged) {
          await scene.gpuLodReadbackTask;
          ensureCurrent();
          if (await waitForQueue() === 'lost') {
            throw new TerraStaticGlbRendererError('Device lost before programmatic update retirement');
          }
          ensureCurrent();
          if (scene.gpuLod) {
            await scene.gpuLod.dispose(); ensureCurrent();
            scene.gpuLod = undefined; scene.gpuLodGi = undefined; scene.gpuLodViewport = undefined;
          }
          if (scene.shadowMaskCasters) {
            await scene.shadowMaskCasters.dispose(); ensureCurrent();
            scene.shadowMaskCasters = undefined;
          }
          if (scene.shadowCasters) {
            await scene.shadowCasters.dispose(); ensureCurrent();
            scene.shadowCasters = undefined;
          }
        }
        ensureCurrent();
        // Every matrix and light has already been validated; publish without an
        // await so synchronous rendering cannot observe a partially updated pose.
        for (let i = 0; i < prepared.updateState.localMatrices.length; i++) {
          scene.scene.nodes[i]!.setLocalMatrix(prepared.updateState.localMatrices[i]!);
        }
        source.updateState = prepared.updateState;
        source.poseRevision += 1;
        scene.gltfLights = layouts.directLighting ? packet : undefined;
        lastFrame = null; diagnosticsToken += 1; timingProfiler?.invalidate();
        scene.gpuLodLastSample = undefined;
        scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
        if (geometryChanged) {
          if (scene.instancePool) scene.instancePool.shadowBounds = undefined;
          if (giCandidate) {
            scene.patchGiInput = giCandidate.input;
            scene.patchGiDraws = giCandidate.draws;
            scene.patchGiReason = undefined;
          } else if (scene.patchGiInput || scene.patchGiDraws) {
            scene.patchGiInput = undefined;
            scene.patchGiDraws = undefined;
            scene.patchGiReason = 'Patch GI requires reinstalling the programmatic scene after a node transform update';
          }
          gpuLodGeneration += 1; scene.gpuLodFailure = undefined;
          if (gpuLodEnabled) gpuLodStatus = { state: 'idle', reason: null };
        }
        patchGiCoordinator?.invalidate();
      }, inputBytes);
    },
    prepareHdrTarget() {
      assertReady();
      if (!hdrOwner) return Promise.reject(new TerraStaticGlbRendererError('HDR output is not enabled'));
      return sceneOwner.enqueue(async () => {
        assertReady();
        const size = viewportSize();
        const target = await hdrOwner.prepare(size.width, size.height, () => {
          const now = viewportSize();
          return !disposing && status === 'ready' && now.width === size.width && now.height === size.height;
        });
        assertReady();
        if (hdrBloomOwner) {
          await hdrBloomOwner.prepare(target, () => {
            const now = viewportSize();
            return !disposing && status === 'ready' && hdrOwner.current === target && now.width === size.width && now.height === size.height;
          });
        }
        assertReady();
        assertHdrViewport(size.width, size.height);
      });
    },
    render(frame, options = {}) {
      assertReady();
      if (options.morphSkinLayers !== undefined) {
        if (!sceneOwner.current?.morphSkin) throw new TerraStaticGlbRendererError('Morph+skin layers require an active morph+skin scene');
        options = { ...options, morphSkinLayers: snapshotAnimationLayers(options.morphSkinLayers) };
      }
      const worldSun = snapshotWorldSun(options);
      if (options.directLights === undefined) {
        const lights = options.directionalShadow !== undefined && layouts.directLighting
          ? packTerraPatchGiPbrDirectLights([])
          : sceneOwner.current?.gltfLights?.packet;
        renderFrameInternal(frame, undefined, lights, undefined, 'direct', !sceneOwner.current?.morphSkin, undefined, worldSun, options.worldSurfaceGi, options);
      } else {
        if (!layouts.directLighting) throw new TerraStaticGlbRendererError('Configurable direct lights require directLighting: bounded');
        const packet = packTerraFrameDirectLights(options.directLights, layouts.directLighting.buffer.size);
        renderFrameInternal(frame, undefined, packet, undefined, 'direct', !sceneOwner.current?.morphSkin, undefined, undefined, undefined, options);
      }
      if (!sceneOwner.current?.morphSkin) colorFrame.countDirectFrame();
      if (sceneOwner.current) {
        sceneOwner.current.gpuLodLastSample = undefined;
        sceneOwner.current.gpuLodSampleEpoch = (sceneOwner.current.gpuLodSampleEpoch ?? 0) + 1;
      }
    },
    async renderWithDirectionalShadow(frame, light, options) {
      assertReady();
      if (!directionalShadowOptions) throw new TerraStaticGlbRendererError('Directional shadow is opt-in; set directionalShadow');
      if (mixedScene) {
        if (options && Object.keys(options).length) throw new TerraStaticGlbRendererError('Mixed scene directional shadows use render frame options');
        renderer.render(frame, { directionalShadow: light });
        return { mode: 'shadow', reason: null };
      }
      if (worldStreaming) {
        if (options && Object.keys(options).length) throw new TerraStaticGlbRendererError('World shadow frames use the streamed tile cuts');
        const snapshot = { ...snapshotRendererFrame(frame), worldOrigin: frame.worldOrigin && [...frame.worldOrigin] as WorldTile['origin'] };
        const sun = snapshotStaticDirectionalLight(light);
        await renderer.prepareWorldDirectionalShadows();
        renderFrameInternal(snapshot, undefined, undefined, undefined, 'direct', false, undefined, sun);
        return { mode: 'shadow', reason: null };
      }
      const shadowViewport = viewportSize();
      assertHdrViewport(shadowViewport.width, shadowViewport.height);
      const clusterFrame = options?.shadowClusters ? {...options.shadowClusters} : undefined;
      if (clusterFrame && (!Number.isFinite(clusterFrame.projectionScalePixels) || clusterFrame.projectionScalePixels <= 0 ||
        !Number.isFinite(clusterFrame.errorPixels) || clusterFrame.errorPixels < 0 || clusterFrame.errorPixels > 8))
        throw new TerraStaticGlbRendererError('Invalid projected cluster LOD error');
      const frameSnapshot = snapshotRendererFrame(frame);
      const { unit, radiance } = snapshotStaticDirectionalLight(light);
      return sceneOwner.enqueue(async () => {
        assertReady();
        assertHdrViewport(shadowViewport.width, shadowViewport.height);
        const scene = sceneOwner.current;
        if (options?.bakedSurfaceGi && !scene?.bakedSurfaceGi) throw new TerraStaticGlbRendererError('No baked surface GI for the active scene');
        const fallback = (reason: string) => {
          if (options?.bakedSurfaceGi) throw new TerraStaticGlbRendererError(reason);
          assertHdrViewport(shadowViewport.width, shadowViewport.height);
          renderFrameInternal(frameSnapshot, undefined, scene?.gltfLights?.packet, undefined, 'direct-fallback');
          if (scene) {
            scene.gpuLodLastSample = undefined;
            scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
          }
          return { mode: 'direct-fallback' as const, reason };
        };
        if (!scene || !scene.draws.length) return fallback('No selected shadow casters');
        if (scene.hasTransmission) return fallback('Glass receives shadows through renderWithMixedShadows');
        if (scene.quantized) return fallback('Directional shadows do not support quantized scenes');
        if (scene.morphSkin) return fallback('Directional shadows do not support morph+skin scenes');
        if (scene.animations?.length) return fallback('Directional shadows do not support animated scenes');
        if (scene.worldOverrides.size) return fallback('Directional shadows do not support instance world overrides');
        const hasMask = scene.draws.some(draw => draw.primitive.materialIndex !== undefined &&
          scene.parsed.materials[draw.primitive.materialIndex]?.alphaMode === 'MASK');
        if (normalOcclusionUv1 && hasMask) return fallback('Directional shadows with TEXCOORD_1 require OPAQUE materials');
        if (normalOcclusionUv1 && scene.draws.some(draw => !draw.uv1Vertex)) {
          throw new TerraStaticGlbRendererError('Directional shadow source UV1 stream is unavailable');
        }
        if (scene.draws.some(usesExtendedDirectMaterial)) {
          return fallback('Directional shadows do not support extension materials');
        }
        if (!hasMask && scene.draws.every(draw => draw.blend)) return fallback('BLEND-only scene has no opaque shadow casters');
        const instancePool = scene.instancePool;
        if (!instancePool && !hasMask && !scene.shadowCasters) {
          const caster = await prepareOpaqueShadowCasters(scene, directionalShadowOptions.maxCasterBytes);
          try { assertReady(); } catch (error) { if (caster.state === 'ready') await caster.dispose(); throw error; }
          if (caster.state !== 'ready') return fallback(caster.reason);
          if (sceneOwner.current !== scene) { await caster.dispose(); throw new TerraStaticGlbRendererError('Scene changed during shadow setup'); }
          scene.shadowCasters = caster;
        }
        if (!directionalShadowResources) {
          let created: TerraStaticDirectionalShadowResources;
          try {
            created = await measureStaticRendererSetup(cpuProfiler, 'directional-shadow-pipelines', () => createTerraStaticDirectionalShadowResources(device, sceneFormat, directionalShadowOptions.mapSize ?? 1024, {
              sceneBuffer: layouts.sceneBuffer, sceneBytes: SCENE_BYTES, shBuffer: layouts.shBuffer, shBytes: DIFFUSE_SH_BYTES,
              materialLayout: layouts.material, modelLayout: layouts.model, normalOcclusionUv, uv1: normalOcclusionUv1,
              receiverPlanePcf: directionalShadowFilter === 'receiver-plane-pcf', hdrLinear: hdrEnabled, comparisonFilter: directionalShadowOptions?.comparisonFilter,
              bakedSurfaceGi: directionalShadowOptions.bakedSurfaceGi,
              indexedCasters: layouts.directLighting && !gpuLodEnabled && !patchGiOptions && !worldGiOptions ? true : undefined,
              blendFormat: hdrEnabled ? sceneFormat : (format + '-srgb') as GPUTextureFormat,
              ...(compactLodPipelines ? { compactModelLayout: compactLodPipelines.modelLayout } : {}),
            }));
          } catch (error) {
            assertReady();
            return fallback('Directional shadow setup failed: ' + (error instanceof Error ? error.message : String(error)));
          }
          try { assertReady(); } catch (error) { created.destroy(); throw error; }
          directionalShadowResources = created;
        }
        assertReady();
        if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('Scene changed during shadow setup');
        const resources = directionalShadowResources;
        if(options?.drawIndirect && (!options.encodeAfterShadow || typeof options.drawIndirect!=='function' ||
          (!hdrEnabled && !scene.hasBlend)))throw new TerraStaticGlbRendererError('Indirect composite requires its source hook and a linear HDR or sRGB attachment');
        if(options?.encodeAfterShadow && (normalOcclusionUv || directionalShadowFilter))
          throw new TerraStaticGlbRendererError('Directional shadow source hook does not support normal/occlusion transforms or receiver-plane PCF');
        if(options?.encodeAfterShadow){
          for(const draw of scene.draws){
            if(draw.blend)continue;
            const material=draw.primitive.materialIndex===undefined?undefined:scene.parsed.materials[draw.primitive.materialIndex];
            if(!material)continue;
            if(material.iorSpecular)throw new TerraStaticGlbRendererError('Screen source extension material unavailable');
            for(const info of Object.values(material.textureInfos??{})){
              if(!info)continue;
              if((info.texCoord!==undefined && info.texCoord!==0) || (info.extensions && Object.keys(info.extensions as object).length))
                throw new TerraStaticGlbRendererError('Screen source requires UV0 textures without extensions');
            }
          }
        }
        if (normalOcclusionUv1 && !resources.uv1Pipelines) return fallback('Directional shadow UV1 receiver pipeline is unavailable');
        if (scene.hasBlend && (!resources.linearPipelines || !resources.blendPipelines)) return fallback('Directional shadow BLEND receiver pipelines are unavailable');
        if (hasMask && !scene.shadowMaskCasters) {
          if (scene.source.kind !== 'gltf') return fallback('MASK directional shadows require a glTF scene');
          const casters = await createTerraStaticMaskShadowScene(device, {
            gpuLifetime,
            scene: scene.parsed,
            document: scene.source.shadowDocument,
            opaqueDraws: scene.draws.filter(draw => draw.primitive.materialIndex === undefined ||
              scene.parsed.materials[draw.primitive.materialIndex]?.alphaMode === 'OPAQUE')
              .map(draw => ({ primitive: draw.primitive, worldMatrix: draw.instance.node.worldMatrix, doubleSided: draw.doubleSided })),
            lightMatrixLayout: resources.lightMatrixLayout,
            resolveTexture: textureIndex => {
              if (textureIndex === null) return { view: layouts.fallbacks[0]!.createView(), sampler: layouts.sampler };
              const binding = scene.baseColorBindings.get(textureIndex);
              if (!binding) throw new TerraStaticGlbRendererError('MASK base-color texture binding is unavailable');
              return binding;
            },
            maxCasterBytes: directionalShadowOptions.maxCasterBytes ?? 16 * 1024 * 1024,
            isCurrent: () => status === 'ready' && !disposing && sceneOwner.current === scene && scene.worldOverrides.size === 0,
          });
          try { assertReady(); } catch (error) { if (casters.state === 'ready') await casters.dispose(); throw error; }
          if (casters.state !== 'ready') return fallback(casters.reason);
          if (sceneOwner.current !== scene) { await casters.dispose(); throw new TerraStaticGlbRendererError('Scene changed during shadow setup'); }
          scene.shadowMaskCasters = casters;
        }
        const cpuFrame = cpuProfiler?.beginFrame();
        cpuFrame?.start('shadowFit');
        let lightMatrix: Float32Array;
        try {
          if (instancePool) {
            instancePool.shadowBounds ??= getTerraStaticRendererWorldBounds(scene)!;
            const { min, max } = instancePool.shadowBounds;
            const center: [number, number, number] = [
              min[0] / 2 + max[0] / 2, min[1] / 2 + max[1] / 2, min[2] / 2 + max[2] / 2,
            ];
            const radius = Math.max(0.001, Math.hypot(max[0] - center[0], max[1] - center[1], max[2] - center[2]));
            lightMatrix = fitTerraStaticDirectionalShadow(center, radius, unit);
          } else {
            const casters = hasMask ? scene.shadowMaskCasters! : scene.shadowCasters!;
            lightMatrix = fitTerraStaticDirectionalShadow(casters.center, casters.radius, unit);
          }
        } catch (error) {
          return fallback('Directional shadow bounds are unsupported: ' + (error instanceof Error ? error.message : String(error)));
        }
        assertHdrViewport(shadowViewport.width, shadowViewport.height);
        cpuFrame?.start('prepare');
        const data = new Float32Array(24);
        data.set(lightMatrix, 0);
        data.set(unit, 16);
        data[19] = options?.bakedSurfaceGi === 'indirect' ? 2 : 0;
        data.set(radiance, 20);
        device.queue.writeBuffer(resources.lightBuffer, 0, data);
        const encoder = device.createCommandEncoder({ label: 'Terra static directional shadow frame' });
        cpuFrame?.start('shadow');
        const clusterOwner = scene.shadowClusters;
        const sampleSink = options?.onShadowClusterSample;
        const clustered = !!(clusterOwner && clusterFrame);
        const reading = !!(sampleSink && clusterOwner?.startSample(encoder));
        if (clustered) clusterOwner!.encode(encoder, frameSnapshot.viewProjectionMatrix as Float32Array,
          clusterFrame!.projectionScalePixels, clusterFrame!.errorPixels);
        const preparedModels = instancePool || options?.encodeAfterShadow ? new Map<DrawPrimitive, boolean>() : undefined;
        encodeStaticDirectionalShadowDepth(device, encoder, resources, scene, lightMatrix, preparedModels);
        if(options?.encodeAfterShadow){
          if(typeof options.encodeAfterShadow!=='function')throw new TerraStaticGlbRendererError('Invalid directional shadow consumer');
          if(shadowFrameRevision>=Number.MAX_SAFE_INTEGER)throw new TerraStaticGlbRendererError('Directional shadow revision exhausted');
          const draws=scene.draws.filter(draw=>!draw.blend).map(draw=>{
            const mirrored = prepareDrawModel(device, scene, draw, undefined, preparedModels);
            const material=draw.primitive.materialIndex===undefined?undefined:scene.parsed.materials[draw.primitive.materialIndex];
            const alphaMode=material?.alphaMode??'OPAQUE';
            if(alphaMode!=='OPAQUE'&&alphaMode!=='MASK')throw new TerraStaticGlbRendererError('Unsupported shadow caster alpha mode');
            return Object.freeze({vertex:draw.vertex,index:draw.index,indexCount:draw.indexCount,
              materialGroup:draw.materialGroup,modelGroup:draw.modelGroup,alphaMode,doubleSided:draw.doubleSided,
              mirrored});
          });
          const result=options.encodeAfterShadow(encoder,Object.freeze({
            sceneGeneration:worldGiGeneration,frameRevision:++shadowFrameRevision,lightViewProjection:new Float32Array(lightMatrix),
            width:shadowViewport.width,height:shadowViewport.height,
            direction:Object.freeze([...unit]),radiance:Object.freeze([...radiance]),receiverBias:0.001,
            depthView:resources.map.depthView,comparisonSampler:resources.map.comparisonSampler,
            mapSize:directionalShadowOptions.mapSize??1024,compositeFormat:hdrEnabled?sceneFormat:(format+'-srgb') as GPUTextureFormat,
            materialLayout:layouts.material,modelLayout:layouts.model,draws:Object.freeze(draws),
          }));
          if(result!==undefined)throw new TerraStaticGlbRendererError('Directional shadow consumer must be synchronous and return void');
        }
        renderFrameInternal(frameSnapshot, undefined, undefined, {
          encoder, cpuFrame,
          recordDraws: (pass, viewProjection) => recordStaticDirectionalShadowReceivers(
            device, pass, resources, scene, viewProjection, normalOcclusionUv1,
            clustered ? clusterOwner : undefined, preparedModels, options,
          ),
        });
        cpuFrame?.start('submit');
        if (reading) clusterOwner!.endSample(encoder, clustered);
        device.queue.submit([encoder.finish()]);
        cpuFrame?.stop();
        if (reading) clusterOwner!.readSample(clustered, sampleSink!);
        lastFrame = Object.freeze({
          frameId: ++diagnosticsToken, mode: 'directional-shadow', colorDrawCalls: scene.draws.length,
          sourceTriangleInstances: scene.sourceTriangleInstances, submittedTriangleInstances: clustered ? null : scene.sourceTriangleInstances,
        });
        cpuFrame?.publish(lastFrame);
        scene.gpuLodLastSample = undefined;
        scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
        return { mode: 'shadow' as const, reason: null,
          ...(clusterFrame || sampleSink ? {clusters:{active:clustered, lodDraws:clusterOwner?.lodDraws ?? 0,
            reason:clusterOwner ? null : (scene.shadowClusterFailure ?? 'Cluster geometry is not prepared')}} : {}) };
      });
    },
    async renderWithMixedShadows(frame, light, options) {
      assertReady();
      const boundedLights = layouts.directLighting;
      if (!directionalShadowOptions || spotShadowMapSize === undefined || !boundedLights) {
        throw new TerraStaticGlbRendererError('Mixed shadows require spotShadow and its renderer capabilities');
      }
      const spotNodeIndex = options?.spotNodeIndex;
      if (!Number.isSafeInteger(spotNodeIndex) || spotNodeIndex < 0 || spotNodeIndex > 0xffff_ffff) {
        throw new TerraStaticGlbRendererError('spotNodeIndex must be a nonnegative glTF node index');
      }
      const pose = options.spotWorldMatrix === undefined ? undefined : matrixF32(options.spotWorldMatrix, 'spotWorldMatrix');
      const moved = pose && transformPunctualLightNode(pose);
      const frameSnapshot = snapshotRendererFrame(frame);
      const { unit, radiance } = snapshotStaticDirectionalLight(light);
      return sceneOwner.enqueue(async () => {
        assertReady();
        const viewport = viewportSize();
        assertHdrViewport(viewport.width, viewport.height);
        const scene = sceneOwner.current;
        const bindings = scene?.gltfLightSource?.nodeBindings;
        const bindingIndex = bindings?.findIndex(binding => binding.nodeIndex === spotNodeIndex && binding.light.type === 'spot') ?? -1;
        // Only active nodes are in the packed lighting buffer.
        const packetIndex = bindings && bindingIndex >= 0 && scene?.scene.getNode(spotNodeIndex)
          ? bindings.slice(0, bindingIndex).filter(binding => scene.scene.getNode(binding.nodeIndex)).length : -1;
        const imported = scene?.gltfLights?.lights ?? [];
        const selected = imported[packetIndex];
        const lights = moved && selected?.kind === 'spot' ? imported.map((item, index) => index === packetIndex
          ? { kind: 'spot' as const, light: { ...selected.light, position: moved.position, emissionDirection: moved.direction } }
          : item) : imported;
        const fallback = (reason: string) => {
          const sunlight: ViewerPatchGiDirectLight = { kind: 'directional', light: {
            directionToLight: [unit[0]!, unit[1]!, unit[2]!], irradiance: [radiance[0]!, radiance[1]!, radiance[2]!],
          } };
          const packet = packTerraFrameDirectLightPrefix([sunlight, ...lights], boundedLights.buffer.size);
          renderFrameInternal(frameSnapshot, undefined, packet, undefined, 'direct-fallback');
          return { mode: 'direct-fallback' as const, reason };
        };
        if (!scene || !scene.draws.length || scene.source.kind !== 'gltf') return fallback('Mixed shadows require a selected static GLB scene with casters');
        if (scene.quantized || scene.morphSkin || scene.animations?.length || scene.worldOverrides.size) {
          return fallback('Mixed shadows require static source geometry without world overrides or quantization');
        }
        if (normalOcclusionUv1 || directionalShadowFilter) return fallback('Mixed shadows require UV0 and the standard directional comparison filter');
        if (scene.draws.some(draw => draw.blend || usesExtendedDirectMaterial(draw) || (draw.primitive.materialIndex !== undefined &&
            scene.parsed.materials[draw.primitive.materialIndex]?.alphaMode !== 'OPAQUE'))) {
          return fallback('Mixed shadows require OPAQUE baseline materials');
        }
        const spotNode = scene.scene.getNode(spotNodeIndex);
        if (!spotNode || bindingIndex < 0 || !scene.gltfLights) return fallback('Selected glTF node is not an active spot light');
        if (selected?.kind !== 'spot') throw new TerraStaticGlbRendererError('Mixed shadow spot binding does not match the light packet');

        if (!scene.shadowCasters) {
          const result = await prepareOpaqueShadowCasters(scene, directionalShadowOptions.maxCasterBytes);
          try { assertReady(); } catch (error) { if (result.state === 'ready') await result.dispose(); throw error; }
          if (result.state !== 'ready') return fallback(result.reason);
          scene.shadowCasters = result;
        }
        const casters = scene.shadowCasters;
        let matrix: Float32Array;
        let spotFrame: ReturnType<typeof prepareTerraPunctualSpotShadowFrame>;
        try {
          matrix = fitTerraStaticDirectionalShadow(casters.center, casters.radius, unit);
          const spotInput = {
            document: scene.source.shadowDocument,
            worldMatrices: new Map([[spotNodeIndex, pose ?? spotNode.worldMatrix]]),
            sceneGeneration: worldGiGeneration, frameVersion: ++mixedShadowFrameVersion,
            lightIndex: bindingIndex, nodeIndex: spotNodeIndex,
          };
          spotFrame = resolveTerraPunctualSpotShadowFrame(prepareTerraPunctualSpotShadowFrame(spotInput), spotInput);
          if (!spotFrame.enabled) return fallback(spotFrame.reason ?? 'Spot shadow projection is unavailable');
        } catch (error) {
          return fallback('Mixed shadow projection failed: ' + (error instanceof Error ? error.message : String(error)));
        }
        if (!mixedShadowResources) {
          let candidate: Awaited<ReturnType<typeof createTerraStaticMixedShadowResources>>;
          try {
            candidate = await measureStaticRendererSetup(cpuProfiler, 'mixed-shadow-pipelines', () => createTerraStaticMixedShadowResources(device, {
              format: sceneFormat, directionalMapSize: directionalShadowOptions.mapSize ?? 1024, spotMapSize: spotShadowMapSize,
              comparisonFilter: directionalShadowOptions.comparisonFilter,
              sceneBuffer: layouts.sceneBuffer, shBuffer: layouts.shBuffer, lightPacketBuffer: boundedLights.buffer,
              materialLayout: layouts.material, modelLayout: layouts.model, hdr: hdrEnabled, normalOcclusionUv,
              transmissionMaterialLayout: layouts.transmission?.material,
            }));
          } catch (error) {
            assertReady();
            return fallback('Mixed shadow setup failed: ' + (error instanceof Error ? error.message : String(error)));
          }
          try { assertReady(); } catch (error) { await candidate.dispose(); throw error; }
          mixedShadowResources = candidate;
        }
        const resources = mixedShadowResources;
        const cpuFrame = cpuProfiler?.beginFrame();
        cpuFrame?.start('prepare');
        resources.writeFrame(matrix, unit, radiance, spotFrame, packetIndex);
        const encoder = device.createCommandEncoder({ label: 'Terra static mixed shadow frame' });
        cpuFrame?.start('shadow');
        resources.directional.encodeCasters(encoder, casters.vertexBuffer, casters.vertexCount, matrix, undefined, casters.drawRanges);
        resources.spot.encodeCasters(encoder, casters.vertexBuffer, casters.vertexCount, spotFrame.lightViewProjection, undefined, casters.drawRanges);
        const packet = moved ? packTerraPatchGiPbrDirectLights(lights) : scene.gltfLights.packet;
        renderFrameInternal(frameSnapshot, undefined, packet, { encoder, cpuFrame, mixedShadows: resources });
        cpuFrame?.start('submit');
        device.queue.submit([encoder.finish()]);
        cpuFrame?.stop();
        lastFrame = Object.freeze({
          frameId: ++diagnosticsToken, mode: 'mixed-shadow', colorDrawCalls: scene.draws.length,
          sourceTriangleInstances: scene.sourceTriangleInstances, submittedTriangleInstances: scene.sourceTriangleInstances,
        });
        cpuFrame?.publish(lastFrame);
        scene.gpuLodLastSample = undefined;
        scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
        return { mode: 'mixed-shadow' as const, reason: null };
      });
    },
    renderWithGpuLod: renderGpuLod,
    async renderWithGpuLodAndPatchGi(frame, options = {}) {
      assertReady();
      if (!gpuLodPatchGiEnabled) throw new TerraStaticGlbRendererError('GPU LOD patch GI is opt-in; set gpuLodPatchGi');
      const provided = snapshotTerraPatchGiPbrBridgeLightOptions(options);
      const explicitLights = options.directLights !== undefined || options.directLight !== undefined;
      if (explicitLights) packTerraPatchGiPbrDirectLights(provided.directLights ?? (provided.directLight === undefined ? [] : [provided.directLight]));
      const result = await renderGpuLod(frame, options.directionalShadow, { provided, explicitLights });
      const shadow = result.shadowed ? { shadowCasterGeometry: 'source' as const } : {};
      return result.mode === 'gpu-indirect'
        ? { mode:'gpu-indirect-gi' as const, reason:null, occluderDepthMode:'disabled' as const, ...shadow, ...(result.compacted ? { compacted:true as const } : {}) }
        : { mode:'gi-fallback' as const, reason:result.reason, ...shadow };
    },
    async renderWithGpuLodAndDirectionalShadow(frame, light) {
      if (!light) throw new TerraStaticGlbRendererError('Directional light is required');
      const result = await renderGpuLod(frame, light);
      if (!result.shadowed) return { mode: 'direct-fallback', reason: result.reason };
      return result.mode === 'gpu-indirect'
        ? { mode: 'gpu-indirect-shadow', reason: null, occluderDepthMode: 'disabled', shadowCasterGeometry: 'source', ...(result.compacted ? { compacted: true as const } : {}) }
        : { mode: 'shadow-fallback', reason: result.reason, shadowCasterGeometry: 'source' };
    },
    get worldGiSparseCoverage() {
      const coverage=worldGiSparse?.candidate.coverage;
      return coverage && worldGiOptions?.sparseReceivers?.diagnosticMetallic
        ? Object.freeze({...coverage,materialModel:'lambert-base-times-one-minus-metallic' as const,normalModel:'geometric-approximation' as const,
          normalMappedMaterialsIgnored:worldGiSparse!.normalMappedMaterialsIgnored,
          ...(worldGiSparse!.mixed?.receiverView ? {totalOpaqueTriangles:worldGiSparse!.mixed.receiverView.coverage.totalOpaqueTriangles,
            unsupportedOpaqueTriangles:worldGiSparse!.mixed.receiverView.coverage.unsupportedTriangles,
            excludedBlendDraws:worldGiSparse!.mixed.receiverView.coverage.excludedBlendDraws}: {})}) : coverage ?? null;
    },
    get worldGiBounceDiagnostics() { return worldGiBounceGpu?.diagnostics ?? null; },
    async prepareWorldGiBounceGpu() {
      assertReady();
      if (!worldGiOptions || !patchGiLayouts || !patchGiCoordinator) throw new TerraStaticGlbRendererError('World GI bounce requires worldGiBvh and patchGi');
      if (sceneOwner.pendingCount || worldGiBouncePreparing || worldGiBounceRetirement || worldGiBounceGpu) throw new TerraStaticGlbRendererError('World GI GPU preparation is busy or already ready');
      const scene = sceneOwner.current, bvh = worldGi?.current, multi = worldGiMulti?.current, generation = worldGiGeneration;
      if(multi?.layout==='mask-mip0')throw new TerraStaticGlbRendererError('MASK-aware BVH requires a MASK-aware bounce pipeline');
      const bvhReady = worldGiOptions.multiRange
        ? !!multi && worldGiMultiStatus.state === 'ready' && multi.generation === generation
        : !!bvh && worldGi?.status.state === 'ready' && bvh.sceneGeneration === generation;
      if (!scene || !bvhReady || scene.morphSkin || scene.animations?.length || scene.worldOverrides.size)
        throw new TerraStaticGlbRendererError('World GI bounce requires a ready static BVH');
      const mixedDiagnostic=!!worldGiOptions.sparseReceivers?.diagnosticMetallic;
      if(mixedDiagnostic&&!layouts.directLighting)throw new TerraStaticGlbRendererError('Diagnostic mixed world GI requires bounded direct lighting');
      const opaqueDraws=mixedDiagnostic?scene.draws.filter(draw=>!draw.blend):scene.draws;
      const firstId = opaqueDraws[0]?.primitive.materialIndex;
      const materialIds = [...new Set(opaqueDraws.map(draw => draw.primitive.materialIndex))];
      if (!opaqueDraws.length || (!mixedDiagnostic&&scene.hasBlend) || opaqueDraws.some(draw =>
        (!mixedDiagnostic&&(draw.doubleSided || draw.primitive.attributes.COLOR_0 !== undefined))))
        throw new TerraStaticGlbRendererError('World GI bounce requires single-sided geometry without vertex colors');
      if (materialIds.length > 32)
        throw new TerraStaticGlbRendererError('World GI material count exceeds the supported subset');
      const material = firstId === undefined ? scene.materialDescriptors.defaultMaterial : scene.materialDescriptors.materials[firstId];
      if (!material || material.parameters.alphaMode !== 'OPAQUE' ||
          (!worldGiOptions.sparseReceivers?.diagnosticMetallic && material.parameters.pbrMetallicRoughness.metallicFactor !== 0) ||
          (!worldGiOptions.sparseReceivers?.diagnosticMetallic && material.parameters.emissiveFactor.some(value => value !== 0)) ||
          scene.draws.some(usesExtendedDirectMaterial))
        throw new TerraStaticGlbRendererError('World GI bounce supports only non-emissive diffuse OPAQUE material');
      const bounds = getTerraStaticRendererWorldBounds(scene);
      if (!bounds || Math.hypot(...bounds.max.map((value, i) => value - bounds.min[i]!)) >= 9999)
        throw new TerraStaticGlbRendererError('World GI bounce scene exceeds bounded ray distance');
      const current = () => status === 'ready' && !disposing && sceneOwner.current === scene && generation === worldGiGeneration &&
        (worldGiOptions.multiRange ? worldGiMulti?.current === multi : worldGi?.current === bvh);
      const textured = materialIds.some(id => id !== undefined && scene.materialDescriptors.materials[id]?.textures.baseColor != null);
      if(worldGiOptions.screenFirst){
        if(!bvh||worldGiOptions.multiRange||textured||materialIds.length!==1||Object.values(material.textures).some(Boolean)||!scene.patchGiInput||!scene.patchGiDraws)
          throw new TerraStaticGlbRendererError('Screen-first requires a single factor-only static OPAQUE material');
        validateScreenDiffuseFlatNormals([...new Set(scene.draws.map(draw=>draw.primitive))]);
        for(const draw of scene.draws)validateScreenDiffuseUniformModel(draw.instance.node.worldMatrix);
        if([...bounds.min,...bounds.max].some(value=>!Number.isFinite(value)||Math.abs(value)>=10000))throw new TerraStaticGlbRendererError('Screen-first bounds exceed supported range');
      }
      const sparseSource=worldGiOptions.sparseReceivers
        ? (worldGiOptions.multiRange && worldGiMultiSource ? {source:worldGiMultiSource,sceneGeneration:generation} : worldGi?.currentSource) : undefined;
      const sparseSourceCurrent=()=>!!sparseSource&&(worldGiOptions.multiRange?worldGiMultiSource===sparseSource.source:worldGi?.currentSource===sparseSource);
      if(worldGiOptions.sparseReceivers && (!sparseSource||sparseSource.sceneGeneration!==generation||(!bvh&&!multi)||firstId===undefined||materialIds.some(id=>id===undefined)||(!textured&&(materialIds.length!==1||Object.values(material.textures).some(Boolean)))))
        throw new TerraStaticGlbRendererError('Sparse receivers require matching static supported materials and BVH');
      if(worldGiOptions.sparseReceivers&&textured&&!worldGiOptions.multiRange)throw new TerraStaticGlbRendererError('Sparse textured preparation requires multi-range BVH');
      const mixedPlanBytes=mixedDiagnostic&&sparseSource?scene.draws.length*128+sparseSource.source.instances.length*256+sparseSource.source.geometries.length*128:0;
      const sparseAuxBytes=(worldGiOptions.sparseReceivers&&textured&&sparseSource
        ?128*(sparseSource.source.geometries.length+sparseSource.source.instances.length)+(mixedDiagnostic?(3*36+28):3*28)*4*worldGiOptions.sparseReceivers.maxSamples:0)+mixedPlanBytes+
        (worldGiOptions.sparseReceivers?.reasonDiagnostics?worldGiOptions.sparseReceivers.maxSamples*464:0);
      if(worldGiOptions.sparseReceivers&&(!Number.isSafeInteger(sparseAuxBytes)||sparseAuxBytes>=worldGiOptions.sparseReceivers.maxBytes))
        throw new TerraStaticGlbRendererError('Sparse textured workspace exceeds budget');
      const sparseDraws:WorldGiPullingProductionDraw[]|undefined=worldGiOptions.sparseReceivers?scene.draws.map((draw,instanceId)=>{
        const id=draw.primitive.materialIndex,mat=id===undefined?undefined:scene.materialDescriptors.materials[id];
        if(id===undefined||!mat)throw new TerraStaticGlbRendererError('Sparse material unavailable');
        return {drawIdentity:draw,instanceId,primitive:draw.primitive,vertex:draw.vertex,index:draw.index,indexCount:draw.indexCount,
          model:matrixF32(draw.instance.node.worldMatrix,'sparse model'),materialId:id,material:mat,doubleSided:draw.doubleSided,
          blend:draw.blend,unsupportedPipeline:usesExtendedDirectMaterial(draw)};
      }):undefined;
      const mixedPlan=mixedDiagnostic&&sparseSource&&sparseDraws ? prepareWorldGiMixedDrawPlan(sparseSource.source,sparseDraws,
        sparseDraws.map(draw=>!draw.blend&&!draw.doubleSided&&!draw.unsupportedPipeline&&draw.primitive.normals instanceof Float32Array),
        {sceneGeneration:generation,maxBytes:mixedPlanBytes,isCurrent:current}) : undefined;
      if(mixedPlan&&!mixedPlan.receiverView)throw new TerraStaticGlbRendererError('No supported world GI receivers');
      const receiverSource=mixedPlan?.receiverView?.receiverSource??sparseSource?.source;
      const receiverDraws=mixedPlan?.receiverView?.receiverSource.instances.map(instance=>sparseDraws![instance.instanceId]!)??sparseDraws;
      let records: Float32Array;
      let sparseSelection:ReturnType<typeof prepareWorldGiReceiverSelection>|undefined;
      let texturedInput: { uv: Float32Array; geometry: Uint32Array; texture: { view: GPUTextureView; sampler: GPUSampler; colorSpace: 'srgb' }; materials?: readonly {id:number;material:GltfMaterialDescriptor;texture:{view:GPUTextureView;sampler:GPUSampler;colorSpace:'srgb'}}[] } | undefined;
      let multiTexturedInput: { uv: Float32Array; geometry: Uint32Array; indices: Uint32Array; materials: ReturnType<typeof prepareWorldGiMaterialBatches>; metallicApproximation?:true; colorEmission?:{colors:Float32Array} } | undefined;
      let pendingOriginal: {source:NonNullable<typeof worldGiMultiSource>; entries:{geometryId:number;primitive:StaticPrimitive}[];batches:ReturnType<typeof prepareWorldGiMaterialBatches>}|undefined;
      let worldRasterInput: PatchGiInputData | undefined;
      if (textured) {
        if (scene.source.kind !== 'gltf' || firstId === undefined) throw new TerraStaticGlbRendererError('World GI textured scene requires a glTF material');
        if (materialIds.some(id => id === undefined)) throw new TerraStaticGlbRendererError('World GI textured geometry requires explicit materials');
        const batches = prepareWorldGiMaterialBatches(materialIds as number[], scene.materialDescriptors.materials,
          scene.source.shadowDocument, scene.baseColorBindings,
          ...(worldGiOptions.sparseReceivers?.diagnosticMetallic ? [{diagnosticMetallic:true as const,allowDoubleSidedDonors:true as const,allowColorEmission:true as const,pbrTextureSets:scene.pbrTextureSets}] : []));
        let uv: Float32Array = new Float32Array(0), uvGeometry: Uint32Array = new Uint32Array(0);
        let originalIndices: Uint32Array | undefined;
        if (worldGiOptions.multiRange) {
          const source = worldGiMultiSource;
          if (!source || !multi || multi.plan.ranges.some(range => !source.geometries.includes(range.geometry)))
            throw new TerraStaticGlbRendererError('World GI multi-range source provenance unavailable');
          const primitives = [...new Set(scene.draws.filter(draw => !draw.blend).map(draw => draw.primitive))];
          const entries = source.geometries.map(g => ({ geometryId: g.geometryId, primitive: primitives[g.geometryId]! }));
          if(worldGiOptions.sparseReceivers){
            pendingOriginal={source,entries,batches};
          }else{
            const bytes = source.geometries.reduce((sum, g) => sum + g.positions.length / 3 * 8 + g.indices.length * 4 + 32, 0);
            const original = snapshotWorldGiOriginalUv0(source, entries, { sceneGeneration: generation, maxBytes: bytes, isCurrent: current });
            if (original.state !== 'ready' || original.sourceIdentity !== source || original.sceneGeneration !== generation)
              throw new TerraStaticGlbRendererError(original.state === 'unavailable' ? original.reason : 'World GI original UV provenance mismatch');
            uv = original.uv; uvGeometry = original.geometry; originalIndices = original.indices;
          }
        } else {
          const snapshot = worldGi?.currentUv;
          if (!snapshot || snapshot.state !== 'ready' || snapshot.sceneGeneration !== generation)
            throw new TerraStaticGlbRendererError(snapshot?.state === 'unavailable' ? snapshot.reason : 'World GI UV snapshot unavailable');
          uv = snapshot.uv; uvGeometry = snapshot.geometry;
        }
        const baseTexture = batches[0]!.texture;
        if(worldGiOptions.sparseReceivers&&receiverSource&&receiverDraws){
          const colors=new Map<number,readonly number[]>();
          for(const draw of receiverDraws){const base=draw.material.parameters.pbrMetallicRoughness.baseColorFactor;colors.set(draw.materialId,[base[0],base[1],base[2]]);}
          sparseSelection=prepareWorldGiReceiverSelection(receiverSource,{sceneGeneration:generation,maxSamples:worldGiOptions.sparseReceivers.maxSamples,
            maxBytes:worldGiOptions.sparseReceivers.maxBytes-sparseAuxBytes,maxWork:1_000_000,albedoByMaterial:colors,isCurrent:current});
          records=prepareWorldGiSparseTexturedRecords(receiverSource,receiverDraws,sparseSelection,{sceneGeneration:generation,
            maxBytes:worldGiOptions.sparseReceivers.maxBytes-sparseSelection.logicalBytes,isCurrent:current});
        }else{
          const meshes = new Set(scene.parsed.scene.meshInstances.map(instance => instance.meshIndex));
          const selected = { ...scene.parsed, primitives: scene.parsed.primitives.filter(primitive => meshes.has(primitive.meshIndex)) };
          const geometry = prepareViewerWorldGiTexturedGeometry(selected);
          const raster = prepareTerraWorldGiTexturedRasterScene(selected, geometry.patches.length);
          const samples = geometry.patches.map(patch => Object.freeze({
            position: Object.freeze([Math.fround(patch.center[0] + patch.normal[0] * .05),
              Math.fround(patch.center[1] + patch.normal[1] * .05),
              Math.fround(patch.center[2] + patch.normal[2] * .05)]) as readonly [number,number,number], normal: patch.normal,
          }));
          records = prepareWorldGiTexturedReceiverRecords(selected, raster, samples);
          worldRasterInput = { scene: selected, raster, surfaceSamples: samples, cpuBytesEstimate: raster.packedGpuBytes };
        }
        if (originalIndices) multiTexturedInput = { uv, geometry: uvGeometry, indices: originalIndices, materials: batches };
        else if(!pendingOriginal) {
          const strictBatches=batches.map(batch=>{if(!batch.texture)throw new TerraStaticGlbRendererError('World GI base texture unavailable');return {...batch,texture:batch.texture};});
          if(!baseTexture)throw new TerraStaticGlbRendererError('World GI base texture unavailable');
          texturedInput = { uv, geometry: uvGeometry, texture: baseTexture, ...(strictBatches.length > 1 ? { materials: strictBatches } : {}) };
        }
      } else {
        const base = material.parameters.pbrMetallicRoughness.baseColorFactor;
        if(worldGiOptions.sparseReceivers&&sparseSource&&firstId!==undefined){
          sparseSelection=prepareWorldGiReceiverSelection(sparseSource.source,{sceneGeneration:generation,maxSamples:worldGiOptions.sparseReceivers.maxSamples,
            maxBytes:worldGiOptions.sparseReceivers.maxBytes,maxWork:1_000_000,albedoByMaterial:new Map([[firstId,[base[0],base[1],base[2]]]]),isCurrent:current});
          records=sparseSelection.records;
        }else{
          if (materialIds.length !== 1 || Object.values(material.textures).some(Boolean) || !scene.patchGiInput || !scene.patchGiDraws)
            throw new TerraStaticGlbRendererError('World GI factor-only patch raster unavailable');
          records = prepareWorldGiBounceSamples(scene.patchGiInput.surfaceSamples, [base[0],base[1],base[2]]);
        }
      }
      worldGiBouncePreparing = true;worldGiBounceCleanupFailed=false;
      const controller=new AbortController();worldGiBounceAbort=controller;
      const racePreparation=<T>(promise:Promise<T>):Promise<T>=>raceAbortThenLoss(promise,controller.signal,raceDeviceLoss);
      const task = (async () => {
        const extra: GPUBuffer[] = [];
        let screenAttachments:ReturnType<typeof createScreenDiffuseAttachmentOwner>|undefined;
        let screenSource:Awaited<ReturnType<typeof createStaticScreenDiffuseSource>>|undefined;
        let screenVisibility:Awaited<ReturnType<typeof createStaticScreenDiffuseVisibility>>|undefined;
        let candidate:Awaited<ReturnType<typeof createStaticWorldGiGpu>>|Awaited<ReturnType<typeof createStaticWorldGiMultiGpu>>|undefined;
        let sparseCandidate:WorldGiPullingProductionCandidate|undefined;
        let originalUv:Awaited<ReturnType<typeof snapshotWorldGiOriginalUvAsync>>|undefined;
        let originalColor:Awaited<ReturnType<typeof snapshotWorldGiOriginalColors>>|undefined;
        try {
          if(pendingOriginal){
            originalUv=await snapshotWorldGiOriginalUvAsync(pendingOriginal.source,pendingOriginal.entries,{
              sceneGeneration:generation,maxBytes:worldGiOptions.maxBytes,
              maxBufferBytes:Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,128*1024*1024),sceneReservedBytes:0,
              isCurrent:current,signal:controller.signal,retainSource:()=>({release(){void scene;}}),reserve:()=>({release(){}})});
            if(!current()||originalUv.sourceIdentity!==pendingOriginal.source||originalUv.sceneGeneration!==generation)throw new TerraStaticGlbRendererError('World GI original UV provenance mismatch');
            if(worldGiOptions.sparseReceivers?.diagnosticMetallic){
              if(!receiverSource||!receiverDraws||!sparseSelection)throw new TerraStaticGlbRendererError('Sparse color receiver unavailable');
              originalColor=await snapshotWorldGiOriginalColors(pendingOriginal.source,pendingOriginal.entries,originalUv,{
                sceneGeneration:generation,maxBytes:worldGiOptions.maxBytes,sceneReservedBytes:0,maxWork:100_000_000,
                maxBufferBytes:Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,128*1024*1024),
                isCurrent:current,signal:controller.signal,retainSource:()=>({release(){void scene;}}),reserve:()=>({release(){}})});
              records=prepareWorldGiSparseColorRecords(pendingOriginal.source,receiverSource,receiverDraws,sparseSelection,records,originalUv,originalColor,
                {sceneGeneration:generation,maxBytes:worldGiOptions.sparseReceivers.maxBytes-sparseAuxBytes,isCurrent:current});
            }
            multiTexturedInput={uv:originalUv.uv,geometry:originalUv.geometry,indices:originalUv.indices,materials:pendingOriginal.batches,
              ...(originalColor?{metallicApproximation:true as const,colorEmission:{colors:originalColor.colors}}:{})};
          }
          const draws = worldRasterInput ? await createPatchGiDraws(device, scene, worldRasterInput, maxSceneGpuBytes, gpuLifetime,
            { buffers: extra, isCurrent: current, raceDeviceLoss }) : undefined;
          const common = { material, records, whiteView: layouts.fallbacks[0]!.createView(), whiteSampler: layouts.sampler,
            rasterLayout: patchGiLayouts.bindGroupLayout, directBytes: TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES,
            ...(worldGiOptions.temporal ? { temporal: worldGiOptions.temporal } : {}),
            isCurrent: current, waitForRetirement: waitForSafeGpuRetirement, raceDeviceLoss: worldGiOptions.sparseReceivers?racePreparation:raceDeviceLoss };
          if(worldGiOptions.screenFirst){
            const size=viewportSize();
            screenAttachments=createScreenDiffuseAttachmentOwner(device,{maxBytes:worldGiOptions.screenFirst.maxBytes-560});
            await screenAttachments.prepare(size.width,size.height,Object.freeze({}),current);
            if(!current())throw new TerraStaticGlbRendererError('World GI scene changed');
            screenSource=await createStaticScreenDiffuseSource(device,{materialLayout:layouts.material,modelLayout:layouts.model,isCurrent:current,raceDeviceLoss,waitForRetirement:waitForSafeGpuRetirement});
            if(!current())throw new TerraStaticGlbRendererError('World GI scene changed');
            screenVisibility=await createStaticScreenDiffuseVisibility(device,{bvh:bvh!,isCurrent:current,raceDeviceLoss,waitForRetirement:waitForSafeGpuRetirement});
            if(!current())throw new TerraStaticGlbRendererError('World GI scene changed');
          }
          candidate = worldGiOptions.multiRange
            ? await createStaticWorldGiMultiGpu(device, { ...common, snapshot: multi!, ...(multiTexturedInput ? { textured: multiTexturedInput } : {}), ...(worldGiOptions.sparseReceivers ? {scopedSetup:true as const, persistentRanges:true as const,...(worldGiOptions.sparseReceivers.reasonDiagnostics?{reasonDiagnostics:true as const}:{})} : {}) })
            : await createStaticWorldGiGpu(device, { ...common, bvh: bvh!, ...(texturedInput ? { textured: texturedInput } : {}), ...(worldGiOptions.screenFirst ? {screenFirst:true as const} : {}), ...(worldGiOptions.sparseReceivers ? {scopedSetup:true as const} : {}) });
          if (!current()) throw new TerraStaticGlbRendererError('World GI scene changed');
          if(worldGiOptions.sparseReceivers){
            if(!sparseSource||!sparseSelection||!sparseDraws||firstId===undefined||!sparseSourceCurrent())throw new TerraStaticGlbRendererError('Sparse source changed');
            const bounce=candidate;
            const validDraw=(item:WorldGiPullingProductionDraw)=>{
              const draw=scene.draws[item.instanceId];if(!current()||!draw||draw!==item.drawIdentity||draw.primitive!==item.primitive||draw.vertex!==item.vertex||draw.index!==item.index||draw.indexCount!==item.indexCount||draw.materialGroup===undefined)return false;
              const model=draw.instance.node.worldMatrix;
              return model.length===16&&Array.from({length:16},(_,i)=>Object.is(Math.fround(model[i]!),item.model[i])).every(Boolean);
            };
            const pullingLayout=await screenScopedSetup(device,()=>createWorldGiPullingLayout(device,true),racePreparation);
            const commonPipeline={sceneLayout:layouts.scene,materialLayout:layouts.material,modelLayout:layouts.model,pullingLayout,format:!hdrEnabled&&scene.hasBlend?(format+'-srgb') as GPUTextureFormat:sceneFormat,depthFormat:'depth24plus' as GPUTextureFormat,cullMode:'back' as GPUCullMode,
              shader:hdrEnabled||scene.hasBlend?createTerraPatchGiPbrMultiLightLinearShader():createTerraPatchGiPbrMultiLightSdrShader(),raceDeviceLoss:racePreparation};
            const normal=await racePreparation(createWorldGiPullingPipeline(device,{...commonPipeline,frontFace:'ccw'}));
            const mirrored=await racePreparation(createWorldGiPullingPipeline(device,{...commonPipeline,frontFace:'cw'}));
            if(!current()||!sparseSourceCurrent())throw new TerraStaticGlbRendererError('Sparse source changed');
            const pool=worldGiOptions.sparseReceivers.maxBytes,retainedScene=scene;
            if(!receiverSource||!receiverDraws)throw new TerraStaticGlbRendererError('Sparse receiver view unavailable');
            sparseCandidate=await prepareWorldGiPullingProductionCandidate(device,receiverSource,receiverDraws,{
              sceneGeneration:generation,poseRevision:scene.source.kind==='programmatic'?scene.source.poseRevision:0,staticScene:true,completeBvhCoverage:true,
              maxSamples:worldGiOptions.sparseReceivers.maxSamples,maxCpuBytes:pool,maxGpuBytes:pool,maxAggregateBytes:pool,sceneReservedBytes:sparseSelection.logicalBytes+sparseAuxBytes,
              ...(textured?{texturedBaseColor:true as const}:{}),
              ...(worldGiOptions.sparseReceivers.diagnosticMetallic?{geometricNormalMr:true as const,allowVertexColors:true as const,allowEmissive:true as const}:{}),
              ...(worldGiOptions.sparseReceivers.largeWork?{allowLargeWork:true as const}:{}),
              maxWork:worldGiOptions.sparseReceivers.largeWork?200_000_000:20_000_000,radiance:bounce.radianceBuffer,directLights:bounce.directLightBuffer,pullingLayout,isCurrent:current,validateDraw:validDraw,
              retainSource:()=>({release(){void retainedScene;}}),reserve:bytes=>{if(bytes>pool)throw new Error('Sparse reservation exceeds pool');return {release(){}};},
              signal:controller.signal,waitForRetirement:waitForSafeGpuRetirement,raceDeviceLoss:racePreparation,
            });
            const selected=sparseCandidate.owner.lookup.selection;
            if(!current()||!sparseSourceCurrent()||selected.records.length!==sparseSelection.records.length||selected.records.some((value,i)=>!Object.is(value,sparseSelection!.records[i]))||
               selected.receivers.length!==sparseSelection.receivers.length||selected.receivers.some((value,i)=>{
                 const expected=sparseSelection!.receivers[i]!;return value.sampleId!==expected.sampleId||value.instanceId!==expected.instanceId||value.geometryId!==expected.geometryId||
                   value.primitiveId!==expected.primitiveId||value.originalTriangleId!==expected.originalTriangleId||value.materialId!==expected.materialId;
               })) throw new TerraStaticGlbRendererError('Sparse receiver mapping changed');
            worldGiSparse={candidate:sparseCandidate,normal,mirrored,scene,generation,draws:sparseDraws,
              normalMappedMaterialsIgnored:pendingOriginal?.batches.filter(batch=>batch.normalMapIgnored).length??0,...(mixedPlan?{mixed:mixedPlan}:{})};
          }
          if(worldGiOptions.screenFirst){
            if(!screenAttachments||!screenSource||!screenVisibility)throw new TerraStaticGlbRendererError('Screen-first setup incomplete');
            worldGiScreen={attachments:screenAttachments,source:screenSource,visibility:screenVisibility,bounce:candidate as Awaited<ReturnType<typeof createStaticWorldGiGpu>>,bounds,scene,generation};
          }
          worldGiBounceDraws = draws; worldGiBounceExtraBuffers = extra;
          const uvRelease=originalUv?.release,colorRelease=originalColor?.release;
          worldGiBounceUvRelease = uvRelease||colorRelease ? ()=>{colorRelease?.();uvRelease?.();} : undefined; originalUv=undefined;originalColor=undefined;
          worldGiBounceGpu = candidate;
        } catch (error) {
          try{await sparseCandidate?.dispose();await candidate?.dispose();await screenSource?.dispose();await screenVisibility?.dispose();await screenAttachments?.dispose();}
          catch(cleanupError){worldGiBounceCleanupFailed=true;throw cleanupError;}
          originalColor?.release();originalUv?.release();
          for (const buffer of extra) try { buffer.destroy(); } catch { /* device lost */ }
          throw error;
        }
      })();
      worldGiBouncePreparation = task;
      try { await task; } finally {
        if (worldGiBouncePreparation === task) worldGiBouncePreparation = undefined;
        worldGiBouncePreparing = false;
        if(worldGiBounceAbort===controller)worldGiBounceAbort=undefined;
      }
    },
    async resetWorldGiBounceGpu() {
      assertReady();
      if(worldGiBouncePreparing)throw new TerraStaticGlbRendererError('World GI GPU preparation is busy');
      await retireWorldGiBounce();
    },
    renderWithScreenFirstWorldGiGpu(frame,light,trace) {
      assertReady();
      const screen=worldGiScreen,scene=sceneOwner.current;
      if(sceneOwner.pendingCount||!screen||!scene||screen.scene!==scene||screen.generation!==worldGiGeneration||worldGiBounceGpu!==screen.bounce)
        throw new TerraStaticGlbRendererError('Screen-first GPU owner unavailable');
      if(!light||!trace||!Array.isArray(light.directionToLight)||!Array.isArray(light.irradiance))throw new TerraStaticGlbRendererError('Screen-first directional light required');
      const camera=snapshotScreenDiffuseFrame(frame),size=viewportSize();
      if(camera.width!==size.width||camera.height!==size.height)throw new TerraStaticGlbRendererError('Screen-first viewport mismatch; reset and prepare again');
      const revision=Object.freeze({});
      const current=()=>status==='ready'&&!disposing&&sceneOwner.current===scene&&worldGiScreen===screen&&screen.generation===worldGiGeneration&&worldGiBounceGpu===screen.bounce;
      const attachments=screen.attachments.retag(revision,current);
      if(attachments.width!==size.width||attachments.height!==size.height)throw new TerraStaticGlbRendererError('Screen-first viewport changed; reset and prepare again');
      const direction=[...light.directionToLight] as [number,number,number],irradiance=[...light.irradiance] as [number,number,number];
      const packet=packTerraPatchGiPbrDirectLights([{kind:'directional',light:{directionToLight:direction,irradiance}}]);
      const draws=scene.draws.map(draw=>{
        const model=matrixF32(draw.instance.node.worldMatrix,'screen-first model');
        const packed=packModel(model);device.queue.writeBuffer(draw.modelBuffer,0,packed.buffer,packed.byteOffset,packed.byteLength);
        return {vertex:draw.vertex,index:draw.index,indexCount:draw.indexCount,material:draw.materialGroup,model:draw.modelGroup,mirrored:determinant3x3(model)<0};
      });
      const admission={width:size.width,height:size.height,sceneRevision:revision,sourceRevision:revision,bvhRevision:revision,completeOpaqueCoverage:true,
        sceneMin:screen.bounds.min,sceneMax:screen.bounds.max,epsilon:.001,maxDistance:10000};
      const rasterFrame={viewProjectionMatrix:camera.viewProjection,cameraPosition:[camera.inverseView[12]!,camera.inverseView[13]!,camera.inverseView[14]!] as [number,number,number]};
      submitStaticScreenFirstFrame(device,{attachments,revision,frame:camera,admission,direction,irradiance,draws,packet:packet.data,trace,
        source:screen.source,visibility:screen.visibility,bounce:screen.bounce},{attachmentOwner:screen.attachments,isCurrent:current,
        recordRaster:encoder=>renderFrameInternal(rasterFrame,{group:screen.bounce.rasterGroup},undefined,{encoder})});
      lastFrame=Object.freeze({frameId:++diagnosticsToken,mode:'patch-gi',colorDrawCalls:scene.draws.length,
        sourceTriangleInstances:scene.sourceTriangleInstances,submittedTriangleInstances:scene.sourceTriangleInstances});
    },
    renderWithWorldGiBounceGpu(frame, light) {
      assertReady();
      if(worldGiScreen)throw new TerraStaticGlbRendererError('Use renderWithScreenFirstWorldGiGpu for this owner');
      if (sceneOwner.pendingCount || !worldGiBounceGpu) throw new TerraStaticGlbRendererError('World GI GPU owner is not ready');
      if (!light || !Array.isArray(light.directionToLight) || !Array.isArray(light.irradiance)) throw new TerraStaticGlbRendererError('World GI directional light is required');
      const direction = [...light.directionToLight] as [number, number, number];
      const irradiance = [...light.irradiance] as [number, number, number];
      const packet = packTerraPatchGiPbrDirectLights([{ kind: 'directional', light: { directionToLight: direction, irradiance } }]);
      const snapshot = snapshotRendererFrame(frame);
      const encoder = device.createCommandEncoder({ label: 'Terra GPU-only world GI frame' });
      const transaction = worldGiBounceGpu.encode(encoder, direction, irradiance, packet.data);
      try {
        const sparse=worldGiSparse;
        if(sparse){
          if(sparse.scene!==sceneOwner.current||sparse.generation!==worldGiGeneration)throw new TerraStaticGlbRendererError('Sparse scene changed');
          sparse.candidate.assertCurrent();
          if(sparse.mixed&&!layouts.directLighting)throw new TerraStaticGlbRendererError('Mixed world GI requires bounded direct lighting');
          renderFrameInternal(snapshot,undefined,sparse.mixed?packet:undefined,{encoder,giRendering:true,recordDraws:(pass,viewProjection)=>{
            const pulled=sparse.candidate.owner.draws;
            const preparedById=new Map(pulled.map(item=>[item.instanceId,item]));
            if(preparedById.size!==pulled.length)throw new TerraStaticGlbRendererError('Sparse draw identity duplicated');
            if(sparse.mixed && (sparse.mixed.opaque.filter(item=>item.mode==='pulling').length!==pulled.length ||
              sparse.mixed.opaque.some(item=>(item.mode==='pulling')!==preparedById.has(item.instanceId))))
              throw new TerraStaticGlbRendererError('Sparse receiver partition changed');
            const drawIds=new Map(sparse.scene.draws.map((draw,index)=>[draw,index]));
            const order=sparse.mixed?orderedSceneDraws(sparse.scene,viewProjection):sparse.scene.draws;
            for(const draw of order){
              const id=drawIds.get(draw);if(id===undefined)throw new TerraStaticGlbRendererError('Sparse draw identity changed');
              const descriptor=sparse.draws[id],prepared=preparedById.get(id);
              if(!descriptor||descriptor.drawIdentity!==draw)throw new TerraStaticGlbRendererError('Sparse draw provenance changed');
              const model=matrixF32(draw.instance.node.worldMatrix,'sparse model');const packed=packModel(model),mirrored=determinant3x3(model)<0;
              device.queue.writeBuffer(draw.modelBuffer,0,packed.buffer,packed.byteOffset,packed.byteLength);
              if(prepared){
                const identity=prepared.rendererStreamIdentity as {vertex:GPUBuffer;index:GPUBuffer};
                if(prepared.indexCount!==draw.indexCount||identity.vertex!==draw.vertex||identity.index!==draw.index)throw new TerraStaticGlbRendererError('Sparse draw provenance changed');
                pass.setPipeline(mirrored?sparse.mirrored:sparse.normal);
                pass.setBindGroup(1,draw.materialGroup);pass.setBindGroup(2,draw.modelGroup);pass.setBindGroup(3,prepared.group);
                pass.draw(prepared.indexCount,1,0,0);
              }else{
                if(!sparse.mixed||!layouts.directLighting)throw new TerraStaticGlbRendererError('Sparse receiver missing');
                if(sparse.scene.hasBlend){
                  const set=scenePreparation.linearBlend?.bounded;if(!set)throw new TerraStaticGlbRendererError('Bounded BLEND pipeline unavailable');
                  pass.setPipeline((draw.blend?set.blend:set.opaque)[(draw.doubleSided?2:0)+(mirrored?1:0)]!);
                }else{
                  const set=layouts.directLighting;
                  pass.setPipeline(draw.doubleSided?(mirrored?set.doubleSidedMirroredPipeline:set.doubleSidedPipeline):(mirrored?set.mirroredPipeline:set.pipeline));
                }
                pass.setBindGroup(1,draw.materialGroup);pass.setBindGroup(2,draw.modelGroup);pass.setBindGroup(3,layouts.directLighting.group);
                pass.setVertexBuffer(0,draw.vertex);pass.setIndexBuffer(draw.index,'uint32');pass.drawIndexed(draw.indexCount,1,0,0,0);
              }
            }
          }});
          sparse.candidate.assertCurrent();
        }else renderFrameInternal(snapshot, { group: worldGiBounceGpu.rasterGroup, draws: worldGiBounceDraws }, undefined, { encoder });
        device.queue.submit([encoder.finish()]);
        sparse?.candidate.markSubmitted();
        transaction.submitted();
        const scene = sceneOwner.current!;
        lastFrame = Object.freeze({ frameId: ++diagnosticsToken, mode: 'patch-gi', colorDrawCalls: scene.draws.length,
          sourceTriangleInstances: scene.sourceTriangleInstances, submittedTriangleInstances: scene.sourceTriangleInstances });
      } catch (error) { transaction.cancel(); throw error; }
    },
    async renderWithWorldGiBounce(frame, light) {
      assertReady();
      if (!worldGi || !patchGiLayouts || !patchGiCoordinator) throw new TerraStaticGlbRendererError('World GI bounce requires worldGiBvh and patchGi');
      if (!light || !Array.isArray(light.directionToLight) || !Array.isArray(light.irradiance)) throw new TerraStaticGlbRendererError('World GI directional light is required');
      const direction = [...light.directionToLight] as [number, number, number];
      const irradiance = [...light.irradiance] as [number, number, number];
      const packet = packTerraPatchGiPbrDirectLights([{ kind: 'directional', light: { directionToLight: direction, irradiance } }]);
      const frameSnapshot = snapshotRendererFrame(frame);
      const viewport = hdrOwner ? viewportSize() : undefined;
      return sceneOwner.enqueue(async () => {
        assertReady();
        if (viewport) assertHdrViewport(viewport.width, viewport.height);
        const scene = sceneOwner.current, bvh = worldGi.current, generation = worldGiGeneration;
        if (!scene || !bvh || worldGi.status.state !== 'ready' || bvh.sceneGeneration !== generation ||
            !scene.patchGiInput || !scene.patchGiDraws || scene.morphSkin || scene.animations?.length || scene.worldOverrides.size)
          throw new TerraStaticGlbRendererError('World GI bounce requires a ready static BVH and compatible patch raster');
        const current = () => status === 'ready' && !disposing && sceneOwner.current === scene &&
          generation === worldGiGeneration && worldGi.current === bvh;
        const firstId = scene.draws[0]?.primitive.materialIndex;
        if (!scene.draws.length || scene.hasBlend || scene.draws.some(draw =>
          draw.primitive.materialIndex !== firstId || draw.doubleSided || draw.primitive.attributes.COLOR_0 !== undefined))
          throw new TerraStaticGlbRendererError('World GI bounce requires one single-sided material without vertex colors');
        const material = firstId === undefined ? scene.materialDescriptors.defaultMaterial : scene.materialDescriptors.materials[firstId];
        if (!material || Object.values(material.textures).some(Boolean) ||
            material.parameters.alphaMode !== 'OPAQUE' || material.parameters.pbrMetallicRoughness.metallicFactor !== 0 ||
            material.parameters.emissiveFactor.some(value => value !== 0) ||
            scene.draws.some(usesExtendedDirectMaterial))
          throw new TerraStaticGlbRendererError('World GI bounce supports only non-emissive factor-only diffuse OPAQUE material');
        const bounds = getTerraStaticRendererWorldBounds(scene);
        if (!bounds || Math.hypot(...bounds.max.map((value, i) => value - bounds.min[i]!)) >= 9999)
          throw new TerraStaticGlbRendererError('World GI bounce scene exceeds bounded ray distance');
        const base = material.parameters.pbrMetallicRoughness.baseColorFactor;
        const records = prepareWorldGiBounceSamples(scene.patchGiInput.surfaceSamples, [base[0], base[1], base[2]]);
        const bounce = await prepareStaticWorldGiBounce(device, {
          bvh, material, records, direction, irradiance, whiteView: layouts.fallbacks[0]!.createView(),
          whiteSampler: layouts.sampler, isCurrent: current, waitForRetirement: waitForSafeGpuRetirement, raceDeviceLoss,
        });
        let lightBuffer: GPUBuffer | undefined;
        try {
          if (!current()) throw new TerraStaticGlbRendererError('World GI scene changed');
          if (viewport) assertHdrViewport(viewport.width, viewport.height);
          const scopes: ErrorScopeStack = { count: 0 };
          let group: GPUBindGroup | undefined;
          let failure: unknown;
          try {
            device.pushErrorScope('validation'); scopes.count++;
            device.pushErrorScope('out-of-memory'); scopes.count++;
            lightBuffer = device.createBuffer({ label: 'Terra world GI direct lights', size: TERRA_PATCH_GI_PBR_BRIDGE_MAX_LIGHT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            const data = new Float32Array(packet.data.length); data.set(packet.data);
            device.queue.writeBuffer(lightBuffer, 0, data);
            group = device.createBindGroup({ layout: patchGiLayouts!.bindGroupLayout, entries: [
              { binding: 0, resource: { buffer: bounce.surfaceBuffer } }, { binding: 1, resource: { buffer: lightBuffer } },
            ] });
          } catch (error) { failure = error; }
          const errors = await raceDeviceLoss(popErrorScopes(device, scopes));
          failure ??= errors.find(error => error !== null);
          if (failure || !group) throw new TerraStaticGlbRendererError('World GI receiver binding failed', { cause: failure });
          if (!current()) throw new TerraStaticGlbRendererError('World GI scene changed');
          if (viewport) assertHdrViewport(viewport.width, viewport.height);
          renderFrameInternal(frameSnapshot, { group });
        } finally {
          await waitForSafeGpuRetirement();
          try { lightBuffer?.destroy(); } catch { /* device lost */ }
          await bounce.dispose();
        }
      });
    },
    async renderWithPatchGi(frame, frameOptions = {}) {
      assertReady();
      if (!patchGiLayouts || !patchGiCoordinator || patchGiUnavailableReason) {
        throw new TerraStaticGlbRendererError(patchGiUnavailableReason ?? 'Patch GI PBR raster is unavailable');
      }
      const giViewport = hdrOwner ? viewportSize() : undefined;
      if (giViewport) assertHdrViewport(giViewport.width, giViewport.height);
      const frameSnapshot = snapshotRendererFrame(frame);
      const explicitLights = frameOptions.directLights !== undefined || frameOptions.directLight !== undefined;
      const provided = snapshotTerraPatchGiPbrBridgeLightOptions(frameOptions);
      // Validate explicit values before queuing; imported lights belong to the scene active at execution.
      if (explicitLights) packTerraPatchGiPbrDirectLights(provided.directLights ??
        (provided.directLight === undefined ? [] : [provided.directLight]));
      return sceneOwner.enqueue(async () => {
        assertReady();
        if (giViewport) assertHdrViewport(giViewport.width, giViewport.height);
        const scene = sceneOwner.current;
        const assertGiFrameCurrent = () => {
          try {
            assertReady();
            if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('Selected scene changed before GI raster submission');
            if (giViewport) assertHdrViewport(giViewport.width, giViewport.height);
          } catch (error) {
            if (giViewport) patchGiCoordinator?.invalidate();
            throw error;
          }
        };
        const lightOptions = !explicitLights && scene?.gltfLights
          ? snapshotTerraPatchGiPbrBridgeLightOptions({ ...provided, directLights: scene.gltfLights.lights })
          : provided;
        const requestedLights = lightOptions.directLights ??
          (lightOptions.directLight === undefined ? [] : [lightOptions.directLight]);
        packTerraPatchGiPbrDirectLights(requestedLights);
        if (scene?.morphSkin) throw new TerraStaticGlbRendererError('Patch GI does not support morph+skin scenes');
        if (scene?.animations?.length) throw new TerraStaticGlbRendererError('Patch GI does not support animated scenes');
        if (scene?.worldOverrides.size) throw new TerraStaticGlbRendererError('Patch GI does not support instance world overrides');
        if (!scene?.patchGiInput || !scene.patchGiDraws) {
          throw new TerraStaticGlbRendererError(scene?.patchGiReason ?? 'Selected scene is outside the supported patch GI subset');
        }
        let giFrame: Awaited<ReturnType<TerraPatchGiGlbGpuFrameCoordinator['submitFrame']>>;
        try {
          giFrame = await patchGiCoordinator!.submitFrame(
            scene.patchGiInput.scene,
            scene.patchGiInput.surfaceSamples,
            lightOptions,
          );
        } catch (error) {
          const detail = error instanceof Error ? error.message : String(error);
          if (patchGiCoordinator!.deviceLost || patchGiCoordinator!.disposed || patchGiCoordinator!.faulted) {
            patchGiUnavailableReason = detail;
          }
          throw new TerraStaticGlbRendererError('Patch GI frame failed closed: ' + detail, { cause: error });
        }
        assertGiFrameCurrent();
        if (giFrame.patchCount !== scene.patchGiInput.raster.patchCount ||
            giFrame.surfaceSampleCount !== scene.patchGiInput.raster.patchCount) {
          patchGiCoordinator!.invalidate();
          throw new TerraStaticGlbRendererError('GI output count does not match the production triangle-to-sample map');
        }
        const bridgeFrame: TerraPatchGiPbrBridgeFrame = Object.freeze({
          rasterScene: scene.patchGiInput.raster,
          giFrame,
          directLights: packTerraPatchGiPbrDirectLights(giFrame.directLights),
        });
        try {
          if (!patchGiLightBinding) {
            patchGiLightBinding = await createTerraStaticRendererPatchGiLightsBinding(
              device,
              patchGiLayouts!.bindGroupLayout,
              bridgeFrame,
            );
          } else {
            patchGiLightBinding.update(bridgeFrame);
          }
        } catch (error) {
          const detail = error instanceof Error ? error.message : String(error);
          if (gpuLifetime.deviceLost || patchGiCoordinator!.deviceLost || patchGiCoordinator!.disposed ||
              patchGiCoordinator!.faulted || patchGiLightBinding?.deviceLost || patchGiLightBinding?.disposed) {
            patchGiUnavailableReason = detail;
          }
          if (giViewport) patchGiCoordinator?.invalidate();
          throw new TerraStaticGlbRendererError('GI PBR direct-light binding failed closed: ' + detail, { cause: error });
        }
        assertGiFrameCurrent();
        try { renderFrameInternal(frameSnapshot, { group: patchGiLightBinding.bindGroup }); }
        catch (error) { if (giViewport) patchGiCoordinator?.invalidate(); throw error; }
      });
    },
    dispose() {
      if (disposedPromise) return disposedPromise;
      disposing = true;
      clearWorldSurfaceGi();
      invalidateWorldGi();
      sceneOwner.cancelPicking();
      disposedPromise = sceneOwner.enqueueCleanup(async () => {
        await waitForSafeGpuRetirement();
        status = 'disposed';
        await worldSurfaceGiJob?.completion.catch(() => undefined);
        await worldSurfaceGiRetirement;
        if(sceneLedger&&worldGiLeaseRetirement)await worldGiLeaseRetirement;
        await sceneOwner.retireActive();
        await mixedScene?.dispose();
        worldCut = [];
        worldShadowCut = undefined;
        worldCutIds.clear();
        worldDrawCount = worldTriangleCount = 0;
        await sceneOwner.retireTiles();
        canvasDepth.dispose();
        colorFrame.disposeSprites();
        patchGiLightBinding?.dispose();
        patchGiLightBinding = undefined;
        await worldGi?.dispose();
        await worldGiMultiRetirement;
        await worldGiBouncePreparation?.catch(() => undefined);
        await worldGiBounceRetirement;
        try { directionalShadowResources?.destroy(); } catch { /* Device may already be lost. */ }
        directionalShadowResources = undefined;
        await mixedShadowResources?.dispose();
        mixedShadowResources = undefined;
        await disposeSetup();
        patchGiCoordinator = undefined;
        rendererLease?.release();
      }).finally(canvasLifetime.release);
      return disposedPromise;
    },
  };
  if (mixedScene && directionalShadowOptions) {
    try {
      directionalShadowResources = await measureStaticRendererSetup(cpuProfiler, 'directional-shadow-pipelines', () =>
        createTerraStaticDirectionalShadowResources(device, sceneFormat, directionalShadowOptions.mapSize ?? 1024, {
          sceneBuffer: layouts.sceneBuffer, sceneBytes: SCENE_BYTES, shBuffer: layouts.shBuffer, shBytes: DIFFUSE_SH_BYTES,
          materialLayout: layouts.material, modelLayout: layouts.model, normalOcclusionUv, uv1: normalOcclusionUv1,
          indexedCasters: true, mixedSceneCasters: true, compactModelLayout: mixedBatchPipelines?.standard.modelLayout,
          compactModelStride: mixedSceneModelStride(device), hdrLinear: hdrEnabled, directLightBuffer: layouts.directLighting?.buffer,
          skinnedMeshes: morphSkinCapability !== undefined,
          texturedSpecularLayout: texturedIorSpecular ? layouts.iorSpecular?.material : undefined,
          receiverPlanePcf: directionalShadowFilter === 'receiver-plane-pcf', comparisonFilter: directionalShadowOptions.comparisonFilter,
        }));
      assertReady();
    } catch (error) {
      await renderer.dispose();
      throw error;
    }
  }
  return renderer;
}

