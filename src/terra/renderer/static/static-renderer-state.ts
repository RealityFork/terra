import type { GltfAnimationClip, GltfAnimationMixer } from '../../gltf/animation/gltf-animation.ts';
import type { GltfMaterialDescriptors } from '../../gltf/materials/gltf-materials.ts';
import type { GltfPbrMaterialTextureSet } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import type { parseGltfPunctualLights } from '../../gltf/lighting/gltf-punctual-lights.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { TerraPatchGiSurfaceSample } from '../../gi/patch/patch-diffuse-gi-interpolation.ts';
import type { prepareTerraPatchGiPbrRasterScene, TerraPatchGiPbrRasterDraw } from '../../gi/patch/patch-gi-pbr-raster.ts';
import type { ProgrammaticInstanceSlots, TerraProgrammaticInstanceHandle } from '../../scene/programmatic-instances.ts';
import type { createStaticAlphaPickingOwner } from './static-renderer-alpha-picking.ts';
import type { createStaticRendererAnisotropyPipelines } from './static-renderer-anisotropy-pipeline.ts';
import type { StaticExtensionPipelineVariants, StaticMaterialPipelineSet } from './static-renderer-extension-pipelines.ts';
import type { prepareTerraStaticGltfLightsFromParsed } from './static-renderer-gltf-lights.ts';
import type { TerraStaticGpuLodReady } from './static-renderer-gpu-lod-scene.ts';
import type { createStaticRendererIridescencePipelines } from './static-renderer-iridescence-pipeline.ts';
import type { createStaticRendererLayeredPipelines } from './static-renderer-layered-pipeline.ts';
import type { TerraStaticLodGiResources, TerraStaticCompactLodGiResources } from './static-renderer-lod-gi-resources.ts';
import type { TerraStaticMaskShadowSceneResult } from './static-renderer-mask-shadow-scene.ts';
import type { prepareTerraStaticMorphSkinScene } from './static-renderer-morph-skin-scene.ts';
import type { TerraStaticRendererPatchGiLightsBinding } from './static-renderer-patch-gi-lights.ts';
import type { TerraProgrammaticUpdateState } from './static-renderer-programmatic-scene.ts';
import type { ProgrammaticGpuMaterial } from './static-renderer-programmatic-materials.ts';
import type { TerraStaticShadowCasterResult } from './static-renderer-shadow-casters.ts';
import type { createStaticRendererSheenPipelines } from './static-renderer-sheen-pipeline.ts';
import type { StaticRendererTransmissionMaterial } from './static-renderer-transmission.ts';
import type { createStaticShadowClusters } from './static-shadow-clusters.ts';
import type { TerraTexture } from '../../materials/texture.ts';
import type { ViewerHiZLodSceneDiagnostics } from '../../viewer/geometry/viewer-hiz-lod-scene-owner.ts';
import type { GltfTextureTransformDocument } from '../../gltf/materials/gltf-texture-transform.ts';
import type { TerraStaticGlbRendererWorldBounds } from './static-renderer-world-bounds.ts';
import type { reserveWorldGiLoaderConversion } from '../../gi/world/geometry/world-gi-loader-admission.ts';

import type { MixedLodGeometry } from './static-renderer-mixed-lod.ts';

export type MappedDirectMaterialKind = 'anisotropy' | 'iridescence';

type TerraStaticMorphSkinGpuScene = Awaited<ReturnType<ReturnType<typeof prepareTerraStaticMorphSkinScene>['createGpu']>>;

export interface DrawPrimitive {
  /** Immutable until the next published mixed-scene pose. */
  readonly preparedModelMirrored?: boolean;
  readonly mixedModelSlot?: number;
  readonly mixedUntexturedOpaque?: boolean;
  readonly mixedMask?: boolean;
  readonly mixedLod?: MixedLodGeometry;
  readonly programmaticHandle?: TerraProgrammaticInstanceHandle;
  readonly programmaticMaterialIndex?: number;
  readonly primitive: StaticPrimitive;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly doubleSided: boolean;
  readonly blend: boolean;
  readonly sortCenter: readonly [number, number, number];
  readonly vertex: GPUBuffer;
  readonly uv1Vertex?: GPUBuffer;
  readonly index: GPUBuffer;
  readonly indexCount: number;
  materialGroup: GPUBindGroup;
  readonly modelBuffer: GPUBuffer;
  readonly modelGroup: GPUBindGroup;
  readonly instance: StaticSceneGLB['scene']['meshInstances'][number];
  readonly usesIorClearcoatPipeline: boolean;
  readonly usesIorSpecularPipeline: boolean;
  readonly usesIorSpecularClearcoatPipeline: boolean;
  readonly usesSheenPipeline: boolean;
  readonly usesLayeredPipeline: boolean;
  readonly mappedMaterial?: MappedDirectMaterialKind;
  readonly transmission?: StaticRendererTransmissionMaterial;
}

export interface PatchGiInputData {
  /** Scene snapshot carrying GI-only triangle-averaged COLOR_0 material factors when present. */
  readonly scene: StaticSceneGLB;
  readonly raster: ReturnType<typeof prepareTerraPatchGiPbrRasterScene>;
  readonly surfaceSamples: readonly TerraPatchGiSurfaceSample[];
  /** Bounded raster + generated GI metadata CPU estimate reserved against scene/texture limits. */
  readonly cpuBytesEstimate: number;
}

export interface PatchGiDraw {
  readonly raster: TerraPatchGiPbrRasterDraw;
  readonly source: DrawPrimitive;
  readonly vertex: GPUBuffer;
  readonly patchIds: GPUBuffer;
  readonly index: GPUBuffer;
}

export interface StaticLodGiState {
  readonly resources: TerraStaticLodGiResources;
  readonly sourceDraws: ReadonlyMap<DrawPrimitive, PatchGiDraw>;
  readonly reducedDraws: ReadonlyMap<DrawPrimitive, TerraStaticLodGiResources['draws'][number]>;
  readonly surfaceSamples: PatchGiInputData['surfaceSamples'];
  readonly compact?: { readonly resources: TerraStaticCompactLodGiResources; readonly bindings: readonly GPUBindGroup[] };
  binding?: TerraStaticRendererPatchGiLightsBinding;
}

export interface ProgrammaticInstancePool {
  readonly entries: ProgrammaticInstanceSlots;
  readonly meshes: readonly ProgrammaticMeshGpu[];
  readonly groups: readonly GPUBindGroup[];
  readonly materials: Map<number, GPUBindGroup>;
  readonly buffer: GPUBuffer;
  readonly stride: number;
  readonly authoredDraws: readonly DrawPrimitive[];
  readonly authoredInstances: StaticSceneGLB['scene']['meshInstances'];
  readonly draws: Map<string, DrawPrimitive>;
  readonly dirtyModels: Map<number, Float32Array<ArrayBuffer>>;
  /** Effective geometry bounds for the indexed shadow path, invalidated at pose publication. */
  shadowBounds?: TerraStaticGlbRendererWorldBounds;
  readonly handles: Map<StaticSceneGLB['scene']['meshInstances'][number], TerraProgrammaticInstanceHandle>;
}

export interface ProgrammaticMeshGpu {
  readonly primitive: StaticPrimitive;
  readonly vertex: GPUBuffer;
  readonly index: GPUBuffer;
  readonly uv1Vertex?: GPUBuffer;
  readonly indexCount: number;
}

export interface ProgrammaticInstanceCatalog {
  readonly meshes: readonly StaticPrimitive[];
  readonly capacity: number;
  readonly stride: number;
}

export interface ActiveScene {
  releaseMixedGeometry?: () => void;
  readonly instancePool?: ProgrammaticInstancePool;
  shadowClusters?: Awaited<ReturnType<typeof createStaticShadowClusters<DrawPrimitive>>>;
  shadowClusterFailure?: string;
  bakedSurfaceGi?: ReadonlyMap<DrawPrimitive, GPUBuffer>;
  scene: StaticSceneGLB['scene'];
  parsed: StaticSceneGLB;
  materialDescriptors: GltfMaterialDescriptors;
  readonly source: { readonly kind: 'gltf'; readonly shadowDocument: GltfTextureTransformDocument } | {
    readonly kind: 'programmatic';
    generation: number;
    poseRevision: number;
    updateState: TerraProgrammaticUpdateState;
    cpuReservation: number;
    readonly gpuBaseBytes: number;
    textureBytes: number;
    readonly materialSlots: Map<number, ProgrammaticGpuMaterial>;
    readonly instanceCatalog?: ProgrammaticInstanceCatalog;
  };
  readonly baseColorBindings: ReadonlyMap<number, BaseColorTextureBinding>;
  readonly worldOverrides: Map<StaticSceneGLB['scene']['meshInstances'][number], Float32Array>;
  readonly hasBlend: boolean;
  readonly hasTransmission?: boolean;
  quantized?: boolean;
  alphaPicker?: ReturnType<typeof createStaticAlphaPickingOwner>;
  alphaPickingReason?: string;
  gltfLights?: ReturnType<typeof prepareTerraStaticGltfLightsFromParsed>;
  gltfLightSource?: ReturnType<typeof parseGltfPunctualLights>;
  morphSkin?: TerraStaticMorphSkinGpuScene;
  morphSkinElapsed?: number;
  morphSkinLoop?: boolean;
  morphSkinWorld?: Map<number, Float32Array>;
  morphSkinPoseRevision?: number;
  morphSkinCommittedRevision?: number;
  morphSkinCommittedFrameId?: number;
  morphSkinPickFrame?: { readonly viewProjection: Float32Array; readonly width: number; readonly height: number };
  animations?: readonly GltfAnimationClip[];
  animationBase?: readonly Float32Array[];
  animationMixer?: GltfAnimationMixer;
  animationClipIndex?: number;
  animationPlaying?: boolean;
  animationElapsed?: number;
  animationLoop?: boolean;
  sourceTriangleInstances: number;
  shadowCasters?: Extract<TerraStaticShadowCasterResult, { state: 'ready' }>;
  shadowMaskCasters?: Extract<TerraStaticMaskShadowSceneResult, { state: 'ready' }>;
  draws: readonly DrawPrimitive[];
  readonly buffers: GPUBuffer[];
  readonly textures: readonly TerraTexture[];
  readonly pbrTextureSets: readonly GltfPbrMaterialTextureSet[];
  gpuLod?: TerraStaticGpuLodReady;
  gpuLodGi?: StaticLodGiState;
  gpuLodViewport?: readonly [number, number];
  gpuLodFailure?: { readonly width: number; readonly height: number; readonly reason: string; readonly workBudgetSourceOnlyPrimitiveCount: number | null };
  gpuLodReadbackOwner?: TerraStaticGpuLodReady;
  gpuLodReadbackTask?: Promise<void>;
  gpuLodLastSample?: ViewerHiZLodSceneDiagnostics;
  gpuLodSampleEpoch?: number;
  patchGiInput?: PatchGiInputData;
  patchGiDraws?: readonly PatchGiDraw[];
  patchGiReason?: string;
  /** Conservative retained logical scene CPU estimate for bounded auxiliary owners. */
  cpuReservation?: number;
  giGpuEstimateBytes?: number;
  giAdmission?: ReturnType<ReturnType<typeof reserveWorldGiLoaderConversion>['finish']>;
  giAdmissionRetired?: boolean;
}

export type StaticDrawScene = Pick<ActiveScene, 'draws' | 'worldOverrides' | 'hasBlend' | 'instancePool'>;

export interface RendererLayouts {
  readonly scene: GPUBindGroupLayout;
  readonly material: GPUBindGroupLayout;
  readonly model: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly sceneBuffer: GPUBuffer;
  readonly shBuffer: GPUBuffer;
  readonly sceneGroup: GPUBindGroup;
  readonly shader: GPUShaderModule;
  readonly pipeline: GPURenderPipeline;
  readonly mirroredPipeline: GPURenderPipeline;
  readonly doubleSidedPipeline: GPURenderPipeline;
  readonly doubleSidedMirroredPipeline: GPURenderPipeline;
  readonly sampler: GPUSampler;
  readonly fallbacks: readonly GPUTexture[];
  readonly defaultMaterialGroup: GPUBindGroup;
  readonly defaultMaterialBuffer: GPUBuffer;
  readonly directLighting?: {
    readonly buffer: GPUBuffer;
    readonly group: GPUBindGroup;
    readonly lightLayout: GPUBindGroupLayout;
    readonly pipeline: GPURenderPipeline;
    readonly mirroredPipeline: GPURenderPipeline;
    readonly doubleSidedPipeline: GPURenderPipeline;
    readonly doubleSidedMirroredPipeline: GPURenderPipeline;
  };
  readonly boundedExtensions?: Partial<Record<'ior-clearcoat' | 'ior-specular' | 'ior-specular-clearcoat', StaticExtensionPipelineVariants>>;
  readonly iorClearcoat?: StaticMaterialPipelineSet;
  readonly iorSpecular?: StaticMaterialPipelineSet;
  readonly iorSpecularClearcoat?: StaticMaterialPipelineSet;
  readonly sheen?: Awaited<ReturnType<typeof createStaticRendererSheenPipelines>>;
  readonly layered?: Awaited<ReturnType<typeof createStaticRendererLayeredPipelines>>;
  readonly anisotropy?: Awaited<ReturnType<typeof createStaticRendererAnisotropyPipelines>>;
  readonly iridescence?: Awaited<ReturnType<typeof createStaticRendererIridescencePipelines>>;
  readonly transmission?: {
    readonly material: GPUBindGroupLayout;
    readonly background: GPUBindGroupLayout;
    readonly pipelines: readonly GPURenderPipeline[];
    readonly bounded?: { readonly background: GPUBindGroupLayout; readonly pipelines: readonly GPURenderPipeline[] };
  };
}

export interface BaseColorTextureBinding {
  readonly view: GPUTextureView;
  readonly sampler: GPUSampler;
}
