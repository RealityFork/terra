import type { StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import { refineGiReceivers } from '../../gi/refine-receivers.ts';
import { type StaticSurfaceGiOptions, bakeStaticSurfaceGi, surfaceGiDrawKey } from '../../gi/static-surface-bake.ts';
import { parseGLB } from '../../gltf/glb.ts';
import { type GltfMaterialImageResolution, type GltfMaterialTextureImageDescriptor, type GltfSamplerDescriptor, type GltfImageResolution, type GltfImageDocument, resolveGltfMaterialImages, resolveGltfTextureImages } from '../../gltf/gltf-images.ts';
import { type GltfMaterialDescriptor, resolveGltfMaterialDescriptors, projectGltfFactorOnlyTripleMaterials, type GltfMaterialDescriptors } from '../../gltf/materials/gltf-materials.ts';
import { type GltfPbrMaterialTextureSet, estimateGltfPbrMaterialTextureSetBytes, planGltfLinearTexture, createGltfPbrMaterialTextureSet, uploadGltfLinearTexture } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import { parseGltfPunctualLights } from '../../gltf/lighting/gltf-punctual-lights.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { type StaticSceneGLB, decodeAnimatedScene, decodeStaticScene, type AnimatedSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { GltfTextureTransformGpuInputs } from '../../gltf/materials/gltf-texture-transform.ts';
import { estimateKtx2TextureBytes, uploadKtx2BasisTexture, type BasisTextureTranscoder } from '../../materials/ktx2.ts';
import { inverseTranspose3x3 } from '../../geometry/normal-transform.ts';
import { packTerraPatchGiPbrDirectLights } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { prepareTerraPatchGiPbrRasterScene, TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES, TERRA_PATCH_GI_PBR_RASTER_MAX_GPU_BYTES } from '../../gi/patch/patch-gi-pbr-raster.ts';
import { ProgrammaticInstanceSlots } from '../../scene/programmatic-instances.ts';
import { createStaticAlphaPickingOwner } from './static-renderer-alpha-picking.ts';
import { estimateTerraTrsAnimationBytes } from './static-renderer-animation-budget.ts';
import { KHR_MATERIALS_ANISOTROPY, prepareStaticRendererAnisotropyMaterials } from './static-renderer-anisotropy-materials.ts';
import { TERRA_STATIC_ANISOTROPY_MATERIAL_BYTES, TERRA_STATIC_ANISOTROPY_BINDINGS } from './static-renderer-anisotropy-pipeline.ts';
import { createStaticBlendPipelines } from './static-renderer-blend-pipelines.ts';
import { measureStaticRendererSetup } from './static-renderer-cpu-timing.ts';
import { matrixF32, MODEL_BYTES } from './static-renderer-draw-model.ts';
import { inspectStaticScene, estimateInspectedSceneBytes } from './static-renderer-scene-budget.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { VERTEX_STRIDE, type ErrorScopeStack, popErrorScopes } from './static-renderer-extension-pipelines.ts';
import { prepareTerraStaticGltfLightsFromParsed } from './static-renderer-gltf-lights.ts';
import { KHR_MATERIALS_IRIDESCENCE, prepareStaticRendererIridescenceMaterials } from './static-renderer-iridescence-materials.ts';
import { TERRA_STATIC_IRIDESCENCE_MATERIAL_BYTES, TERRA_STATIC_IRIDESCENCE_BINDINGS } from './static-renderer-iridescence-pipeline.ts';
import { prepareStaticRendererLayeredMaterials } from './static-renderer-layered-materials.ts';
import { TERRA_STATIC_LAYERED_MATERIAL_BYTES, TERRA_STATIC_LAYERED_BINDINGS } from './static-renderer-layered-pipeline.ts';
import {
  MATERIAL_BYTES, packMaterial, prepareTerraStaticGlbRendererIorClearcoatMaterialRows,
  prepareTerraStaticGlbRendererIorSpecularMaterialRows, prepareTerraStaticGlbRendererIorSpecularClearcoatMaterialRows,
} from './static-renderer-material-rows.ts';
import { createTerraStaticMorphSkinPipeline } from './static-renderer-morph-skin-pipeline.ts';
import { prepareTerraStaticMorphSkinScene } from './static-renderer-morph-skin-scene.ts';
import { snapshotTerraProgrammaticScene } from './static-renderer-programmatic-scene.ts';
import { createProgrammaticMaterialGroup, disposeProgrammaticTextures, packProgrammaticMaterial, stageProgrammaticTextures,
  staticPbrMaterialBindings, type ProgrammaticGpuMaterial } from './static-renderer-programmatic-materials.ts';
import type { WorldTile } from './static-renderer-scene-owner.ts';
import type { MixedSourceGeometryPlan } from './static-renderer-mixed-lod-cache.ts';
import type { SceneAssetDestination, SceneAssetLimits } from './static-renderer-mixed-scene.ts';
import { selectStaticSceneResources, type StaticSelectedSceneView } from './static-renderer-selected-scene.ts';
import { type StaticRendererSheenMaterial, prepareStaticRendererSheenMaterials, estimateStaticRendererSheenRoughnessTextures, uploadStaticRendererSheenRoughnessTextures } from './static-renderer-sheen-materials.ts';
import { TERRA_STATIC_SHEEN_MATERIAL_BYTES, TERRA_STATIC_SHEEN_BINDINGS } from './static-renderer-sheen-pipeline.ts';
import type { MappedDirectMaterialKind, BaseColorTextureBinding, ActiveScene, PatchGiInputData, DrawPrimitive, ProgrammaticInstanceCatalog, PatchGiDraw, RendererLayouts, ProgrammaticMeshGpu, ProgrammaticInstancePool } from './static-renderer-state.ts';
import { type TexturedIorClearcoatMaterial, prepareTexturedIorClearcoatMaterials, estimateTexturedIorClearcoatTextures, uploadTexturedIorClearcoatTextures } from './static-renderer-textured-clearcoat.ts';
import { type TexturedIorSpecularMaterial, prepareTexturedIorSpecularMaterials, estimateTexturedIorSpecularStrengthTextures, uploadTexturedIorSpecularStrengthTextures } from './static-renderer-textured-specular.ts';
import { prepareStaticRendererTransmissionMaterials, estimateStaticRendererTransmissionTextures, uploadStaticRendererTransmissionTextures, type StaticRendererTransmissionMaterial } from './static-renderer-transmission.ts';
import { getTerraStaticRendererWorldBounds } from './static-renderer-world-bounds.ts';
import { type StaticShadowClusterOptions, createStaticShadowClusters } from './static-shadow-clusters.ts';
import { type TerraTexture, uploadImageBitmapWithMipmaps, createGltfSamplerDescriptor, uploadImageBitmap } from '../../materials/texture.ts';
import { prepareViewerBaseColorTextureTransforms } from '../../viewer/materials/viewer-base-color-texture-transform.ts';
import { createInterleavedGeometry } from '../../viewer/viewer-geometry.ts';
import { TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES, TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_BINDINGS } from '../../viewer/materials/viewer-ior-clearcoat-pbr.ts';
import { TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES, TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS } from '../../viewer/materials/viewer-ior-specular-pbr.ts';
import { packTerraViewerNormalOcclusionMaterialPayload } from '../../viewer/materials/viewer-material-uniform-owner.ts';
import { prepareViewerNormalOcclusionTextureUv, type ViewerNormalOcclusionUvMaterial, packViewerNormalOcclusionUvRows } from '../../viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { prepareViewerPatchGiColor0Bridge } from '../../viewer/viewer-patch-gi-color0-bridge.ts';
import { prepareViewerPatchGiScene } from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import { prepareViewerPbrTextureUvTransforms, type ViewerPbrTextureUvTransforms } from '../../viewer/materials/viewer-pbr-texture-uv.ts';
import { createViewerTexcoord1VertexStream } from '../../viewer/materials/viewer-texcoord1-geometry.ts';
import { TERRA_VIEWER_TRANSMISSION_UNIFORM_BYTES, TERRA_VIEWER_TRANSMISSION_BINDINGS as transmissionBindings } from '../../viewer/materials/viewer-transmission-shader.ts';
import type { TerraStaticGlbRenderer } from './static-glb-renderer.ts';
import type { createStaticRendererSceneOwner } from './static-renderer-scene-owner.ts';
import type { StaticRendererConfig } from './static-renderer-options.ts';
import { decodeTerraMeshoptGlb, type TerraMeshoptDecoderSource } from '../../gltf/gltf-meshopt.ts';
import { decodeTerraDracoGlb, type TerraDracoDecoderSource } from '../../gltf/gltf-draco.ts';
import type { StaticBlendPipelineSet } from './static-renderer-blend-pipelines.ts';
import { failStaticRenderer as fail } from './static-renderer-error.ts';

export interface SceneLoadRequest {
  readonly bytes: Uint8Array<ArrayBuffer>;
  readonly cpuEstimate: number;
  readonly sceneIndex?: number;
  readonly admission?: ActiveScene['giAdmission'];
  readonly bakedSurfaceGi?: StaticSurfaceGiOptions;
  readonly shadowClusters?: StaticShadowClusterOptions;
  readonly basisTranscoder?: BasisTextureTranscoder;
  readonly meshoptDecoder?: TerraMeshoptDecoderSource;
  readonly dracoDecoder?: TerraDracoDecoderSource;
  readonly destination?: SceneAssetDestination | {
    readonly id: string;
    readonly origin: WorldTile['origin'];
    readonly signal?: AbortSignal;
    readonly limits: SceneAssetLimits;
  };
}

interface ScenePreparationOptions {
  readonly config: StaticRendererConfig;
  readonly device: GPUDevice;
  readonly gpuLifetime: StaticRendererGpuLifetime;
  readonly context: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  readonly sceneFormat: GPUTextureFormat;
  readonly layouts: RendererLayouts;
  readonly sceneOwner: ReturnType<typeof createStaticRendererSceneOwner>;
  readonly accountedScene: boolean;
  readonly mutableInstancesRestricted: boolean;
  readonly patchGiAvailable: boolean;
  readonly patchGiUnavailableReason: string | null;
  assertReady(): void;
  isCurrent(): boolean;
  hasDiffuseEnvironment(): boolean;
  invalidateWorldGi(): void;
  publishActiveScene(scene: ActiveScene, admission?: ActiveScene['giAdmission']): ActiveScene | undefined;
  releasePatchGiLightBinding(): void;
}

export function createStaticRendererScenePreparation(options: ScenePreparationOptions) {
  const {
    config, device, gpuLifetime, context, format, sceneFormat, layouts, sceneOwner,
    accountedScene, mutableInstancesRestricted, patchGiAvailable, patchGiUnavailableReason,
    assertReady, isCurrent, hasDiffuseEnvironment, invalidateWorldGi, publishActiveScene, releasePatchGiLightBinding,
  } = options;
  const {
    limits: sceneLimits, cpuProfiler, gpuTimingOptions, worldStreaming, morphSkinCapability, animationCapability,
    gltfPunctualLights, alphaPickingEnabled, meshQuantization,
  } = config;
  const {
    textureTransformCapability, normalOcclusionUv, normalOcclusionUv1, sheenCapability, layeredCapability,
    anisotropyCapability, iridescenceCapability, texturedIorSpecular, texturedIorClearcoat,
    iorClearcoatHandling, iorSpecularHandling, iorClearcoatCapability, iorSpecularCapability, iorSpecularClearcoatCapability,
  } = config.materials;
  const { hdrEnabled, transmissionCapability } = config.output;
  const { directionalShadowOptions } = config.shadows;
  const { maxDrawCount, maxSceneCpuBytes, maxSceneGpuBytes, maxSceneImageBytes, maxPendingInputBytes } = sceneLimits;
  const textureOptions = {
    allowTextureTransform: !!textureTransformCapability,
    allowNormalOcclusionTransform: normalOcclusionUv,
    allowNormalOcclusionUv1: normalOcclusionUv1,
  };
  let linearBlend: { standard: StaticBlendPipelineSet; bounded?: StaticBlendPipelineSet } | undefined;
  let nextProgrammaticGeneration = 0;
  let morphSkinPipeline: GPURenderPipeline | undefined;
  let morphSkinBoundedPipeline: GPURenderPipeline | undefined;

  const loadSceneBytes = async (request: SceneLoadRequest): Promise<void> => {
    const {
      destination, sceneIndex, admission, bakedSurfaceGi, shadowClusters: shadowClusterOptions, basisTranscoder,
      meshoptDecoder, dracoDecoder,
    } = request;
    const limits = destination?.limits ?? sceneLimits;
    const decodeLimit = Math.min(sceneLimits.maxInputBytes, limits.maxSceneCpuBytes);
    const unpacked = meshoptDecoder ? await decodeTerraMeshoptGlb(request.bytes, meshoptDecoder, decodeLimit) : request.bytes;
    const bytes = dracoDecoder ? await decodeTerraDracoGlb(unpacked, dracoDecoder, decodeLimit) : unpacked;
    const tile = destination && 'origin' in destination ? destination : undefined;
    const asset = destination && 'publish' in destination ? destination : undefined;
    await sceneOwner.install(async ownCandidate => {
        const { maxSceneCpuBytes, maxSceneGpuBytes, maxSceneTextureBytes, maxDrawCount } = limits;
        let cpuEstimate = request.cpuEstimate;
        assertReady();
        destination?.signal?.throwIfAborted();
        const container = parseGLB(bytes);
        const requiredBasis = Array.isArray(container.json.extensionsRequired) && container.json.extensionsRequired.includes('KHR_texture_basisu');
        const usesBasis = requiredBasis || (Array.isArray(container.json.extensionsUsed) && container.json.extensionsUsed.includes('KHR_texture_basisu'));
        if (requiredBasis && !basisTranscoder) throw new TerraStaticGlbRendererError('KHR_texture_basisu requires a Basis transcoder');
        const hasAnimations = Array.isArray(container.json.animations) && container.json.animations.length > 0;
        const hasSkin = Array.isArray(container.json.skins) && container.json.skins.length > 0;
        if (destination && (hasAnimations || hasSkin) && !(asset && hasSkin && morphSkinCapability)) {
          throw new TerraStaticGlbRendererError(tile ? 'World tiles require static GLB assets' :
            'Mixed scene assets require static GLB assets or an enabled morph+skin PNT path for skinned GLBs');
        }
        if (usesBasis && (hasSkin || bakedSurfaceGi)) {
          throw new TerraStaticGlbRendererError('KHR_texture_basisu is supported for static and TRS scenes in the standard material path');
        }
        if (hdrEnabled && (hasAnimations || hasSkin) && !(hasSkin && morphSkinCapability) &&
            !(hasAnimations && !hasSkin && animationCapability === 'trs')) {
          throw new TerraStaticGlbRendererError('HDR animation requires the supported TRS or morph+skin PNT path');
        }
        const quantized = Array.isArray(container.json.extensionsRequired) && container.json.extensionsRequired.includes('KHR_mesh_quantization');
        if (normalOcclusionUv && (hasAnimations || hasSkin)) throw new TerraStaticGlbRendererError('normal/occlusion texture transforms require static geometry');
        if (quantized && (hasAnimations || hasSkin)) throw new TerraStaticGlbRendererError('mesh quantization supports static scenes without animation or skin');
        const lightSource = gltfPunctualLights === true ? parseGltfPunctualLights(container.json) : undefined;
        const hasGltfLights = lightSource?.status === 'parsed';
        if (hasGltfLights && hasSkin) throw new TerraStaticGlbRendererError('glTF punctual lights do not support skin or morph+skin scenes');
        const morphCandidate = hasSkin && morphSkinCapability
          ? prepareTerraStaticMorphSkinScene(bytes, { sceneIndex, maxCpuBytes: Math.max(1, maxSceneCpuBytes - cpuEstimate),
            maxDraws: morphSkinCapability === 'bounded-draws' ? 16 : 1 }) : undefined;
        if (morphCandidate) {
          cpuEstimate += morphCandidate.cpuBytes;
          if (!Number.isSafeInteger(cpuEstimate) || cpuEstimate > maxSceneCpuBytes) throw new TerraStaticGlbRendererError('Scene including morph+skin exceeds configured CPU estimate');
        }
        if (!morphCandidate && hasAnimations && animationCapability === 'trs') {
          cpuEstimate += estimateTerraTrsAnimationBytes(container.json as Record<string, unknown>);
          if (!Number.isSafeInteger(cpuEstimate) || cpuEstimate > maxSceneCpuBytes) throw new TerraStaticGlbRendererError('Scene including animation exceeds configured CPU estimate');
        }
        const basisTextureHandling = usesBasis ? 'external' as const : undefined;
        const sharedImportOptions = {
          punctualLightsHandling: gltfPunctualLights ? 'external' : 'reject',
          textureHandling: 'external',
          basisTextureHandling,
          textureTransformHandling: textureTransformCapability ? 'external' : 'reject',
          emissiveStrengthHandling: 'external',
        } as const;
        const importedScene = morphCandidate?.staticScene ?? (hasAnimations && animationCapability === 'trs'
          ? decodeAnimatedScene(container, sceneIndex, sharedImportOptions)
          : decodeStaticScene(container, sceneIndex, {
            ...sharedImportOptions,
            meshQuantizationHandling: meshQuantization === 'position-normal' ? 'decode' : 'reject',
            sheenHandling: sheenCapability || layeredCapability ? 'external' : undefined,
            layeredMaterialsHandling: layeredCapability ? 'external' : undefined,
            anisotropyHandling: anisotropyCapability ? 'external' : undefined,
            iridescenceHandling: iridescenceCapability ? 'external' : undefined,
            iorClearcoatHandling,
            iorSpecularHandling,
            iorSpecularClearcoatHandling: iorSpecularClearcoatCapability && !layeredCapability ? 'external' : 'reject',
            transmissionHandling: transmissionCapability ? 'external' : 'reject',
          }));
        const refinement = bakedSurfaceGi?.receiverRefinement;
        const parsed = refinement && !hasAnimations && !hasSkin && !quantized
          ? refineGiReceivers(importedScene, refinement.maxEdge, refinement.include) : importedScene;
        const usedMeshIndices = new Set(parsed.scene.meshInstances.map(instance => instance.meshIndex));
        const selectedUvValidation = !hasAnimations && !hasSkin ? usedMeshIndices : undefined;
        const inspection = inspectStaticScene(parsed, { ...textureOptions, selectedMeshIndices: selectedUvValidation });
        const importedLights = hasGltfLights ? prepareTerraStaticGltfLightsFromParsed(lightSource!, parsed.scene) : undefined;
        if (quantized && parsed.materials.some(material => material.alphaMode !== 'OPAQUE')) {
          throw new TerraStaticGlbRendererError('mesh quantization supports OPAQUE materials only');
        }
        const textureCount = Array.isArray(container.json.textures) ? container.json.textures.length : 0;
        const materialDocument = quantized ? { ...container.json,
          extensionsRequired: (container.json.extensionsRequired as unknown[]).filter(name => name !== 'KHR_mesh_quantization'),
          extensionsUsed: Array.isArray(container.json.extensionsUsed) ? container.json.extensionsUsed.filter(name => name !== 'KHR_mesh_quantization') : [],
        } : container.json;
        const resolvedMaterials = resolveGltfMaterialDescriptors(materialDocument, textureCount, {
          basisTextureHandling,
          punctualLightsHandling: gltfPunctualLights ? 'external' : 'reject',
          textureTransformHandling: textureTransformCapability ? 'external' : 'reject',
          textureCoordinateHandling: selectedUvValidation ? 'external' : 'strict',
          emissiveStrengthHandling: 'external',
          sheenHandling: sheenCapability || layeredCapability ? 'external' : undefined,
          layeredMaterialsHandling: layeredCapability ? 'external' : undefined,
          anisotropyHandling: anisotropyCapability ? 'external' : undefined,
          iridescenceHandling: iridescenceCapability ? 'external' : undefined,
          iorClearcoatHandling,
          iorSpecularHandling,
          iorSpecularClearcoatHandling: iorSpecularClearcoatCapability && !layeredCapability ? 'external' : 'reject',
          transmissionHandling: transmissionCapability ? 'external' : 'reject',
        });
        const materialDescriptors = resolvedMaterials.materials;
        let legacyMaterialDocument = materialDocument;
        if ((sheenCapability || anisotropyCapability || iridescenceCapability) && Array.isArray(materialDocument.extensionsRequired)) {
          const required = materialDocument.extensionsRequired.filter(name =>
            !(sheenCapability && name === 'KHR_materials_sheen') &&
            !(anisotropyCapability && name === KHR_MATERIALS_ANISOTROPY) &&
            !(iridescenceCapability && name === KHR_MATERIALS_IRIDESCENCE));
          if (required.length !== materialDocument.extensionsRequired.length) {
            legacyMaterialDocument = { ...materialDocument };
            if (required.length) legacyMaterialDocument.extensionsRequired = required;
            else delete legacyMaterialDocument.extensionsRequired;
          }
        }
        if (normalOcclusionUv) {
          cpuEstimate += parsed.materials.length * 224;
          if (normalOcclusionUv1) {
            for (const primitive of parsed.primitives) {
              // The packed stream and makeBuffer's upload copy coexist during candidate setup.
              cpuEstimate += (primitive.normals === null ? primitive.indices.length : primitive.positions.length / 3) * 16;
            }
          }
          if (!Number.isSafeInteger(cpuEstimate) || cpuEstimate > maxSceneCpuBytes) throw new TerraStaticGlbRendererError('Scene including pbr-uv0 material rows exceeds configured CPU estimate');
        }
        if (normalOcclusionUv && parsed.primitives.some(primitive => usedMeshIndices.has(primitive.meshIndex) &&
            primitive.materialIndex !== undefined && parsed.materials[primitive.materialIndex]?.alphaMode === 'BLEND')) {
          throw new TerraStaticGlbRendererError('BLEND scenes do not support normal/occlusion texture transforms');
        }
        let coreTextureDocument = legacyMaterialDocument;
        if ((layeredCapability || texturedIorSpecular) && Array.isArray(legacyMaterialDocument.extensionsRequired)) {
          const required = legacyMaterialDocument.extensionsRequired.filter(name => name === 'KHR_texture_transform');
          coreTextureDocument = { ...legacyMaterialDocument };
          if (required.length) coreTextureDocument.extensionsRequired = required;
          else delete coreTextureDocument.extensionsRequired;
        }
        const baseColorTransforms = prepareViewerBaseColorTextureTransforms(coreTextureDocument, parsed.primitives, {
          enabled: !!textureTransformCapability, usedMeshIndices, allowNormalOcclusionUv: normalOcclusionUv, allowBaseColorUv1: normalOcclusionUv1,
        });
        const pbrTransforms = prepareViewerPbrTextureUvTransforms(coreTextureDocument, parsed.primitives, {
          enabled: !!textureTransformCapability, usedMeshIndices, allowNormalOcclusionTransforms: normalOcclusionUv, allowNormalOcclusionUv1: normalOcclusionUv1, allowBaseColorUv1: normalOcclusionUv1,
        });
        const normalOcclusionTransforms = normalOcclusionUv ? prepareViewerNormalOcclusionTextureUv(coreTextureDocument, parsed.primitives, {
          enabled: true, isStatic: true, usedMeshIndices, allowTexCoord1: normalOcclusionUv1,
        }) : new Map<number, ViewerNormalOcclusionUvMaterial>();
        if (normalOcclusionUv1) {
          for (const primitive of parsed.primitives) {
            if (!usedMeshIndices.has(primitive.meshIndex) || primitive.materialIndex === undefined ||
                normalOcclusionTransforms.get(primitive.materialIndex)?.normal?.texCoord !== 1) continue;
            const tangent = primitive.attributes.TANGENT;
            const count = primitive.positions.length / 3;
            if (!primitive.normals || !tangent || tangent.componentsPerElement !== 4 || tangent.count !== count ||
                tangent.values.length !== count * 4 || tangent.componentType !== 5126 || tangent.normalized) {
              throw new TerraStaticGlbRendererError('normalTexture TEXCOORD_1 requires authored NORMAL and FLOAT VEC4 TANGENT');
            }
            for (let i = 0; i < tangent.values.length; i += 4) {
              if (![tangent.values[i], tangent.values[i + 1], tangent.values[i + 2], tangent.values[i + 3]].every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value!))) ||
                  Math.hypot(tangent.values[i]!, tangent.values[i + 1]!, tangent.values[i + 2]!) < 1e-8 ||
                  Math.abs(tangent.values[i + 3]!) !== 1) {
                throw new TerraStaticGlbRendererError('normalTexture TEXCOORD_1 requires finite nonzero TANGENT with handedness ±1');
              }
            }
          }
        }
        const transmissionMaterials = prepareStaticRendererTransmissionMaterials(parsed);
        if (transmissionMaterials.size) {
          if (hasAnimations || hasSkin || quantized) {
            throw new TerraStaticGlbRendererError('Transmission requires static, unquantized geometry');
          }
          const sourceMaterials = container.json.materials as Array<{ extensions?: Record<string, unknown> }>;
          for (const index of transmissionMaterials.keys()) {
            const extensions = sourceMaterials[index]?.extensions;
            if (extensions && (Object.hasOwn(extensions, 'KHR_materials_clearcoat') || Object.hasOwn(extensions, 'KHR_materials_specular'))) {
              throw new TerraStaticGlbRendererError('Transmission does not support additional clearcoat or specular material lobes');
            }
          }
        }
        const layeredMaterials = layeredCapability ? prepareStaticRendererLayeredMaterials(parsed, container.json) : undefined;
        const texturedClearcoatMaterials: ReadonlyMap<number, TexturedIorClearcoatMaterial> = layeredMaterials?.clearcoatMaterials ?? (texturedIorClearcoat
          ? prepareTexturedIorClearcoatMaterials(parsed, container.json, {
            preferIorSpecularForIorOnly: !!iorSpecularCapability,
            tripleHandled: iorSpecularClearcoatCapability === 'factor-only-direct',
          }) : new Map());
        const iorClearcoatMaterials = layeredMaterials || texturedIorClearcoat ? new Map<number, Float32Array>() : prepareTerraStaticGlbRendererIorClearcoatMaterialRows(
          parsed,
          legacyMaterialDocument,
          iorClearcoatCapability === 'factor-only-direct',
          !!iorSpecularCapability,
          iorSpecularClearcoatCapability === 'factor-only-direct',
        );
        const texturedSpecularMaterials: ReadonlyMap<number, TexturedIorSpecularMaterial> = layeredMaterials?.specularMaterials ?? (texturedIorSpecular
          ? prepareTexturedIorSpecularMaterials(parsed, container.json, {
            tripleHandled: iorSpecularClearcoatCapability === 'factor-only-direct',
          }) : new Map());
        const iorSpecularMaterials = layeredMaterials || texturedIorSpecular ? new Map<number, Float32Array>() : prepareTerraStaticGlbRendererIorSpecularMaterialRows(
          parsed,
          legacyMaterialDocument,
          iorSpecularCapability === 'factor-only-direct',
          !!iorClearcoatCapability && iorSpecularCapability !== 'factor-only-direct',
          iorSpecularClearcoatCapability === 'factor-only-direct',
        );
        const combinedMaterialDocument = !layeredMaterials && texturedIorSpecular && iorSpecularClearcoatCapability
          ? projectGltfFactorOnlyTripleMaterials(legacyMaterialDocument) : legacyMaterialDocument;
        const iorSpecularClearcoatMaterials = layeredMaterials ? new Map<number, Float32Array>() : prepareTerraStaticGlbRendererIorSpecularClearcoatMaterialRows(
          parsed,
          combinedMaterialDocument,
          iorSpecularClearcoatCapability === 'factor-only-direct',
        );
        const sheenMaterials: ReadonlyMap<number, StaticRendererSheenMaterial> = layeredMaterials?.sheenMaterials ?? (sheenCapability
          ? prepareStaticRendererSheenMaterials(parsed, container.json) : new Map());
        const layeredRows = layeredMaterials?.materials.size ?? 0;
        const mappedMaterials = new Map<number, MappedDirectMaterial>();
        if (anisotropyCapability) {
          for (const [materialIndex, material] of prepareStaticRendererAnisotropyMaterials(parsed, container.json)) {
            mappedMaterials.set(materialIndex, { kind: 'anisotropy', values: material.values, textureIndices: [material.textureIndex] });
          }
        }
        if (iridescenceCapability) {
          for (const [materialIndex, material] of prepareStaticRendererIridescenceMaterials(parsed, container.json)) {
            mappedMaterials.set(materialIndex, { kind: 'iridescence', values: material.values,
              textureIndices: [material.factorTextureIndex, material.thicknessTextureIndex] });
          }
        }
        const mappedTextureIndices = new Set<number>();
        let mappedUniformExtraBytes = 0;
        let maxMappedUniformBytes = 0;
        for (const material of mappedMaterials.values()) {
          const { bytes } = MAPPED_DIRECT_MATERIAL_ABIS[material.kind];
          mappedUniformExtraBytes += bytes - MATERIAL_BYTES;
          maxMappedUniformBytes = Math.max(maxMappedUniformBytes, bytes);
          for (const index of material.textureIndices) {
            if (index !== null) mappedTextureIndices.add(index);
          }
        }
        const extensionColorIndexes = new Set<number>();
        let hasSheenRoughness = false;
        for (const material of sheenMaterials.values()) {
          if (material.colorTextureIndex !== null) extensionColorIndexes.add(material.colorTextureIndex);
          if (material.roughnessTextureIndex !== null) hasSheenRoughness = true;
        }
        let hasSpecularStrength = false;
        for (const material of texturedSpecularMaterials.values()) {
          if (material.colorTextureIndex !== null) extensionColorIndexes.add(material.colorTextureIndex);
          if (material.strengthTextureIndex !== null) hasSpecularStrength = true;
        }
        const hasExtensionWithoutDiffuseSh = iorClearcoatMaterials.size > 0 || texturedClearcoatMaterials.size > 0 ||
          iorSpecularMaterials.size > 0 || texturedSpecularMaterials.size > 0 || iorSpecularClearcoatMaterials.size > 0 || sheenMaterials.size > 0 || layeredRows > 0;
        const hasExtensionMaterial = hasExtensionWithoutDiffuseSh || mappedMaterials.size > 0;
        if (hasDiffuseEnvironment() && hasExtensionWithoutDiffuseSh) {
          throw new TerraStaticGlbRendererError('Diffuse IBL does not support selected extension materials');
        }
        if (bakedSurfaceGi && mappedMaterials.size) {
          throw new TerraStaticGlbRendererError('Baked surface GI does not support anisotropy or iridescence direct materials');
        }
        const hasSelectedBlend = parsed.primitives.some(primitive => usedMeshIndices.has(primitive.meshIndex) &&
          primitive.materialIndex !== undefined && parsed.materials[primitive.materialIndex]?.alphaMode === 'BLEND');
        if (morphCandidate && parsed.primitives.some(primitive => usedMeshIndices.has(primitive.meshIndex) &&
          primitive.materialIndex !== undefined && parsed.materials[primitive.materialIndex]?.alphaMode !== 'OPAQUE')) {
          throw new TerraStaticGlbRendererError('Morph+skin supports OPAQUE materials only');
        }
        if (!morphCandidate && hasAnimations && animationCapability === 'trs' && hasSelectedBlend) throw new TerraStaticGlbRendererError('TRS animated scenes do not support BLEND materials');
        if (!morphCandidate && hasAnimations && animationCapability === 'trs' && hasExtensionMaterial) throw new TerraStaticGlbRendererError('TRS animated scenes do not support extension material pipelines');
        if (quantized && hasExtensionMaterial) throw new TerraStaticGlbRendererError('mesh quantization does not support extension material pipelines');
        if (hasSelectedBlend) {
          if (destination) throw new TerraStaticGlbRendererError(
            tile ? 'World tiles support OPAQUE and MASK materials' : 'Mixed scene assets support OPAQUE and MASK materials');
          if (hasExtensionMaterial) throw new TerraStaticGlbRendererError('BLEND scenes cannot contain selected extension material draws');
          if (!linearBlend) {
            const srgbFormat = (format + '-srgb') as GPUTextureFormat;
            const blendFormat = hdrEnabled ? sceneFormat : srgbFormat;
            const { standard, bounded } = await measureStaticRendererSetup(cpuProfiler, 'blend-pipelines', async () => {
              const standard = await createStaticBlendPipelines(device, blendFormat, [layouts.scene, layouts.material, layouts.model], false, hdrEnabled);
              const bounded = layouts.directLighting
                ? await createStaticBlendPipelines(device, blendFormat, [layouts.scene, layouts.material, layouts.model, layouts.directLighting.lightLayout], true, hdrEnabled)
                : undefined;
              return { standard, bounded };
            });
            assertReady();
            if (hdrEnabled) {
              linearBlend = { standard, bounded };
            } else {
              const scopes: ErrorScopeStack = { count: 0 };
              try {
                device.pushErrorScope('validation'); scopes.count += 1;
                context.configure({ device, format, colorSpace: 'srgb', alphaMode: 'opaque', viewFormats: [srgbFormat] });
                context.getCurrentTexture().createView({ format: srgbFormat });
                const errors = await popErrorScopes(device, scopes);
                const error = errors.find(item => item !== null);
                if (error) throw error;
                assertReady();
                linearBlend = { standard, bounded };
              } catch (error) {
                if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
                context.configure({ device, format, colorSpace: 'srgb', alphaMode: 'opaque' });
                throw new TerraStaticGlbRendererError('BLEND requires compatible sRGB canvas views', { cause: error });
              }
            }
          }
        }
        const estimate = estimateInspectedSceneBytes(inspection, {
          iorClearcoatMaterialCount: iorClearcoatMaterials.size,
          iorSpecularMaterialCount: iorSpecularMaterials.size,
          iorSpecularClearcoatMaterialCount: iorSpecularClearcoatMaterials.size,
        });
        cpuEstimate += layeredMaterials ? layeredRows * (TERRA_STATIC_LAYERED_MATERIAL_BYTES * 2 - MATERIAL_BYTES) :
          texturedClearcoatMaterials.size * (TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES * 2 - MATERIAL_BYTES) +
          sheenMaterials.size * (TERRA_STATIC_SHEEN_MATERIAL_BYTES * 2 - MATERIAL_BYTES) +
          texturedSpecularMaterials.size * (TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES * 2 - MATERIAL_BYTES);
        cpuEstimate += mappedMaterials.size * MATERIAL_BYTES + mappedUniformExtraBytes * 2;
        if (!Number.isSafeInteger(cpuEstimate) || cpuEstimate > maxSceneCpuBytes) {
          throw new TerraStaticGlbRendererError('Scene including extended material rows exceeds configured CPU estimate');
        }
        const maxMaterialBufferBytes = Math.max(
          maxMappedUniformBytes,
          layeredRows ? TERRA_STATIC_LAYERED_MATERIAL_BYTES : 0,
          texturedClearcoatMaterials.size ? TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES : 0,
          sheenMaterials.size ? TERRA_STATIC_SHEEN_MATERIAL_BYTES : 0,
          texturedSpecularMaterials.size ? TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES : 0,
        );
        if (estimate.drawCount > maxDrawCount || Math.max(estimate.maxBufferBytes, maxMaterialBufferBytes) > device.limits.maxBufferSize) {
          throw new TerraStaticGlbRendererError('Scene estimate exceeds configured GPU buffer or draw-count limit');
        }

        const selectedView = selectStaticSceneResources(parsed, {
          maxPrimitives: parsed.primitives.length, maxMaterials: parsed.materials.length,
          maxInstances: parsed.scene.meshInstances.length, maxDraws: maxDrawCount,
        });
        const selectedMaterialIndices = new Set(selectedView.materialIndices);

        let patchGiInput: PatchGiInputData | undefined;
        let patchGiReason: string | undefined = patchGiUnavailableReason ?? undefined;
        if (patchGiAvailable) {
          try {
            if (quantized) throw new TerraStaticGlbRendererError('Patch GI does not support quantized scenes');
            if (morphCandidate) throw new TerraStaticGlbRendererError('Patch GI does not support morph+skin scenes');
            if (hasAnimations && animationCapability === 'trs') throw new TerraStaticGlbRendererError('Patch GI does not support animated scenes');
            const selectedMeshes = new Set(parsed.scene.meshInstances.map(instance => instance.meshIndex));
            if (hasSelectedBlend) throw new TerraStaticGlbRendererError('Patch GI does not support selected BLEND materials');
            const hasSelectedMask = parsed.primitives.some(primitive => selectedMeshes.has(primitive.meshIndex) &&
              primitive.materialIndex !== undefined && parsed.materials[primitive.materialIndex]?.alphaMode === 'MASK');
            if (hasSelectedMask) throw new TerraStaticGlbRendererError('Patch GI does not support selected MASK materials');
            const hasSelectedDoubleSided = parsed.primitives.some(primitive => selectedMeshes.has(primitive.meshIndex) &&
              primitive.materialIndex !== undefined && parsed.materials[primitive.materialIndex]?.doubleSided);
            if (hasSelectedDoubleSided) throw new TerraStaticGlbRendererError('Patch GI does not support selected double-sided materials');
            const hasSelectedColor0 = parsed.primitives.some(primitive =>
              selectedMeshes.has(primitive.meshIndex) && Object.prototype.hasOwnProperty.call(primitive.attributes, 'COLOR_0'));
            let giInputScene = parsed;
            let giScene: ReturnType<typeof prepareViewerPatchGiScene>;
            let raster: ReturnType<typeof prepareTerraPatchGiPbrRasterScene>;
            let additionalCpuBytesEstimate = 0;
            if (hasSelectedColor0) {
              const bridge = prepareViewerPatchGiColor0Bridge(parsed);
              giInputScene = bridge.giScene;
              giScene = bridge.gi;
              raster = bridge.raster;
              additionalCpuBytesEstimate = bridge.additionalCpuBytesEstimate;
            } else {
              // The raster planner validates its entire input; exclude unrelated
              // meshes so GI capability depends on the selected scene only.
              giInputScene = {
                ...parsed,
                primitives: parsed.primitives.filter(primitive => selectedMeshes.has(primitive.meshIndex)),
              };
              giScene = prepareViewerPatchGiScene(giInputScene);
              raster = prepareTerraPatchGiPbrRasterScene(giInputScene, giScene.patches.length);
            }
            const giCpuBytesEstimate = raster.packedGpuBytes + additionalCpuBytesEstimate;
            if (!Number.isSafeInteger(giCpuBytesEstimate) ||
                cpuEstimate + giCpuBytesEstimate > maxSceneCpuBytes) {
              throw new TerraStaticGlbRendererError('PBR GI geometry and COLOR_0 metadata exceed configured maxSceneCpuBytes');
            }
            if (estimate.gpuBytes + raster.packedGpuBytes > maxSceneGpuBytes) {
              throw new TerraStaticGlbRendererError('PBR GI expanded geometry exceeds configured maxSceneGpuBytes');
            }
            const surfaceSamples = giScene.patches.map((patch) => Object.freeze({
              position: Object.freeze([
                Math.fround(patch.center[0] + patch.normal[0] * 0.05),
                Math.fround(patch.center[1] + patch.normal[1] * 0.05),
                Math.fround(patch.center[2] + patch.normal[2] * 0.05),
              ]) as readonly [number, number, number],
              normal: patch.normal,
            }));
            if (surfaceSamples.length !== raster.patchCount) {
              throw new TerraStaticGlbRendererError('PBR GI sample order does not match raster triangle IDs');
            }
            patchGiInput = Object.freeze({
              scene: giInputScene,
              raster,
              surfaceSamples: Object.freeze(surfaceSamples),
              cpuBytesEstimate: giCpuBytesEstimate,
            });
            patchGiReason = undefined;
          } catch (error) {
            patchGiReason = error instanceof Error ? error.message : String(error);
          }
        }
        if (morphCandidate && hasExtensionMaterial) throw new TerraStaticGlbRendererError('Morph+skin does not support extension material pipelines');
        if (morphCandidate && !morphSkinPipeline) {
          const direct = await createTerraStaticMorphSkinPipeline(device, sceneFormat, { scene: layouts.scene, material: layouts.material, model: layouts.model }, hdrEnabled);
          const bounded = layouts.directLighting ? await createTerraStaticMorphSkinPipeline(device, sceneFormat, { scene: layouts.scene, material: layouts.material, model: layouts.model, light: layouts.directLighting.lightLayout }, hdrEnabled) : undefined;
          assertReady(); morphSkinPipeline = direct; morphSkinBoundedPipeline = bounded;
        }
        let textureGpuBytes = 0;
        let resolution: GltfMaterialImageResolution | undefined;
        let bitmapResolution: GltfImageResolution | undefined;
        let prepared: PreparedBaseColorTextures = { bindings: new Map(), owned: [], byteSize: 0 };
        const pbrTextureSets = new Map<number, GltfPbrMaterialTextureSet>();
        let transmissionTextures: ReadonlyMap<number, TerraTexture> = new Map();
        let clearcoatTextures: ReadonlyMap<number, TerraTexture> = new Map();
        let sheenRoughnessTextures: ReadonlyMap<number, TerraTexture> = new Map();
        let specularStrengthTextures: ReadonlyMap<number, TerraTexture> = new Map();
        const mappedTextures = new Map<number, TerraTexture>();
        const extraUniformBytes = transmissionMaterials.size * TERRA_VIEWER_TRANSMISSION_UNIFORM_BYTES +
          mappedUniformExtraBytes + (layeredMaterials
          ? layeredRows * (TERRA_STATIC_LAYERED_MATERIAL_BYTES - MATERIAL_BYTES)
          : texturedClearcoatMaterials.size * (TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES - MATERIAL_BYTES) +
            sheenMaterials.size * (TERRA_STATIC_SHEEN_MATERIAL_BYTES - MATERIAL_BYTES) +
            texturedSpecularMaterials.size * (TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES - MATERIAL_BYTES));
        let candidate: ActiveScene | undefined;
        const allocatedBuffers: GPUBuffer[] = [];
        const scopes: ErrorScopeStack = { count: 0 };
        try {
          const hasTextureImages = mappedTextureIndices.size > 0 || extensionColorIndexes.size > 0 || hasSheenRoughness ||
            hasSpecularStrength || collectBaseColorTextureIndexes(parsed).size > 0 ||
            [...transmissionMaterials.values()].some(material => material.transmissionTextureIndex !== null || material.thicknessTextureIndex !== null) ||
            [...texturedClearcoatMaterials.values()].some(material => material.clearcoatTextureIndex !== null ||
              material.clearcoatRoughnessTextureIndex !== null || material.clearcoatNormalTextureIndex !== null) ||
            materialDescriptors.some((material, index) => sceneUsesMaterial(parsed, index) && materialHasLinearPbrTextures(material));
          if (hasTextureImages) {
            const reservedGiCpuBytes = patchGiInput?.cpuBytesEstimate ?? 0;
            const remainingCpuBytes = maxSceneCpuBytes - cpuEstimate - reservedGiCpuBytes;
            const maxDecodedPixels = Math.floor(Math.min(maxSceneTextureBytes, remainingCpuBytes) / 4);
            if (maxDecodedPixels < 1) throw new TerraStaticGlbRendererError('Configured CPU/texture budgets leave no space for decoded material images');
            const document = container.json as unknown as GltfImageDocument;
            const buffers = container.bin ? [container.bin] : [];
            const imageOptions = {
              maxDimension: Math.min(8192, device.limits.maxTextureDimension2D),
              maxImageBytes: maxSceneImageBytes,
              maxPixels: maxDecodedPixels,
              maxTotalPixels: maxDecodedPixels,
              ...(texturedSpecularMaterials.size || mappedTextureIndices.size ? {
                createImageBitmap: (blob: Blob) => globalThis.createImageBitmap(blob, {
                  premultiplyAlpha: 'none',
                  ...(mappedTextureIndices.size ? { colorSpaceConversion: 'none' as const } : {}),
                }),
              } : {}),
            };
            if (usesBasis) {
              resolution = await resolveGltfMaterialImages(document, buffers, { ...imageOptions, basisTranscoder });
            } else {
              bitmapResolution = await resolveGltfTextureImages(document, buffers, imageOptions);
              resolution = bitmapResolution;
            }
            assertReady();
            let decodedImageBytes = 0;
            for (const bitmap of new Set(resolution.images.values())) {
              decodedImageBytes += bitmap.width * bitmap.height * 4;
            }
            if (!Number.isSafeInteger(decodedImageBytes) ||
                cpuEstimate + reservedGiCpuBytes + decodedImageBytes > maxSceneCpuBytes) {
              throw new TerraStaticGlbRendererError('Decoded material images exceed configured maxSceneCpuBytes');
            }
            const baseEstimate = estimateBaseColorTextureBytes(parsed, resolution, maxSceneTextureBytes, device.features, extensionColorIndexes);
            let pbrTextureBytes = 0;
            for (let materialIndex = 0; materialIndex < materialDescriptors.length; materialIndex += 1) {
              const sourceDescriptor = materialDescriptors[materialIndex]!;
              if (!sceneUsesMaterial(parsed, materialIndex) || !materialHasLinearPbrTextures(sourceDescriptor)) continue;
              const descriptor = pbrUploadDescriptor(sourceDescriptor, normalOcclusionUv);
              const selectedPrimitives = selectedView.primitives.filter(item => item.primitive.materialIndex === materialIndex).map(item => item.primitive);
              const aoOnlyUv1 = normalOcclusionUv1 && selectedPrimitives.length > 0 && isOcclusionOnlyUv1Material(sourceDescriptor);
              const primitive = selectedPrimitives[0] ?? parsed.primitives.find(item => item.materialIndex === materialIndex);
              const options = { primitive, maxTextureBytes: maxSceneTextureBytes, textureFeatures: device.features,
                ...(selectedUvValidation && !selectedMaterialIndices.has(materialIndex) ? { estimateUnusedTexCoords: true as const } : {}),
                ...(aoOnlyUv1 ? { occlusionOnlyUsesUv1: true as const } : {}) };
              const materialBytes = estimateGltfPbrMaterialTextureSetBytes(descriptor, resolution, options);
              if (aoOnlyUv1) for (const selectedPrimitive of selectedPrimitives.slice(1)) {
                estimateGltfPbrMaterialTextureSetBytes(descriptor, resolution, { ...options, primitive: selectedPrimitive });
              }
              pbrTextureBytes += materialBytes;
              if (!Number.isSafeInteger(pbrTextureBytes)) {
                throw new TerraStaticGlbRendererError('PBR texture storage estimate exceeds safe integer range');
              }
            }
            const transmissionTextureBytes = estimateStaticRendererTransmissionTextures(transmissionMaterials, resolution, maxSceneTextureBytes, device.features);
            const clearcoatTextureBytes = estimateTexturedIorClearcoatTextures(texturedClearcoatMaterials, resolution, maxSceneTextureBytes, device.features);
            const sheenTextureBytes = estimateStaticRendererSheenRoughnessTextures(sheenMaterials, resolution, maxSceneTextureBytes, device.features);
            const sharedColorIndexes = collectBaseColorTextureIndexes(parsed, selectedMaterialIndices, extensionColorIndexes);
            const specularTextureBytes = estimateTexturedIorSpecularStrengthTextures(texturedSpecularMaterials, resolution,
              maxSceneTextureBytes, device.features, sharedColorIndexes);
            const imageResolution = resolution;
            const mappedTexturePlans = [...mappedTextureIndices].map(index =>
              planGltfLinearTexture(imageResolution, index, device.limits.maxTextureDimension2D, device.features));
            const mappedTextureBytes = mappedTexturePlans.reduce((sum, plan) => sum + plan.byteSize, 0);
            const totalTextureStorageBytes = baseEstimate.byteSize + pbrTextureBytes + transmissionTextureBytes +
              clearcoatTextureBytes + sheenTextureBytes + specularTextureBytes + mappedTextureBytes;
            if (!Number.isSafeInteger(totalTextureStorageBytes) || totalTextureStorageBytes > maxSceneTextureBytes) {
              throw new TerraStaticGlbRendererError('Scene material texture storage exceeds configured maxSceneTextureBytes');
            }
            textureGpuBytes = totalTextureStorageBytes;
            if (estimate.gpuBytes + extraUniformBytes + totalTextureStorageBytes + (morphCandidate?.gpuBytes ?? 0) > maxSceneGpuBytes) {
              throw new TerraStaticGlbRendererError('Scene GPU estimate including all material textures exceeds configured limit');
            }
            prepared = await uploadBaseColorTextures(device, gpuLifetime, parsed, resolution, maxSceneTextureBytes, assertReady, selectedMaterialIndices, extensionColorIndexes);
            for (let materialIndex = 0; materialIndex < materialDescriptors.length; materialIndex += 1) {
              const sourceDescriptor = materialDescriptors[materialIndex]!;
              if (!selectedMaterialIndices.has(materialIndex) || !materialHasLinearPbrTextures(sourceDescriptor)) continue;
              const descriptor = pbrUploadDescriptor(sourceDescriptor, normalOcclusionUv);
              const primitive = selectedView.primitives.find((item) => item.primitive.materialIndex === materialIndex)?.primitive;
              const textureSet = await createGltfPbrMaterialTextureSet(device, descriptor, resolution, {
                primitive,
                maxTextureBytes: maxSceneTextureBytes - baseEstimate.byteSize - pbrTextureSetsByteSize(pbrTextureSets),
                ...(normalOcclusionUv1 && isOcclusionOnlyUv1Material(sourceDescriptor) ? { occlusionOnlyUsesUv1: true as const } : {}),
              });
              pbrTextureSets.set(materialIndex, textureSet);
            }
            if (transmissionTextureBytes > 0) {
              transmissionTextures = await uploadStaticRendererTransmissionTextures(device, transmissionMaterials, resolution, transmissionTextureBytes, assertReady);
            }
            if (clearcoatTextureBytes > 0) {
              clearcoatTextures = await uploadTexturedIorClearcoatTextures(device, texturedClearcoatMaterials, resolution, clearcoatTextureBytes, assertReady);
            }
            if (sheenTextureBytes > 0) {
              sheenRoughnessTextures = await uploadStaticRendererSheenRoughnessTextures(device, sheenMaterials, resolution, sheenTextureBytes, assertReady);
            }
            if (specularTextureBytes > 0) {
              specularStrengthTextures = await uploadTexturedIorSpecularStrengthTextures(device, texturedSpecularMaterials, resolution,
                specularTextureBytes, assertReady, sharedColorIndexes);
            }
            for (const { index, source } of mappedTexturePlans) {
              assertReady();
              mappedTextures.set(index, await uploadGltfLinearTexture(device, source));
            }
          } else if (estimate.gpuBytes + extraUniformBytes + (morphCandidate?.gpuBytes ?? 0) > maxSceneGpuBytes) {
            throw new TerraStaticGlbRendererError('Scene GPU estimate exceeds configured limit');
          }

          assertReady();
          device.pushErrorScope('out-of-memory');
          scopes.count += 1;
          device.pushErrorScope('validation');
          scopes.count += 1;
          candidate = ownCandidate(buildSceneCandidate(device, layouts, allocatedBuffers, parsed, selectedView, resolvedMaterials, { kind: 'gltf', shadowDocument: container.json }, undefined, prepared.bindings, pbrTextureSets, prepared.owned, iorClearcoatMaterials, iorSpecularMaterials, iorSpecularClearcoatMaterials, baseColorTransforms, pbrTransforms, normalOcclusionUv, normalOcclusionTransforms, normalOcclusionUv1, transmissionMaterials, transmissionTextures, texturedClearcoatMaterials, clearcoatTextures,
            { materials: sheenMaterials, roughnessTextures: sheenRoughnessTextures },
            { materials: texturedSpecularMaterials, strengthTextures: specularStrengthTextures }, layeredMaterials?.materials,
            { materials: mappedMaterials, textures: mappedTextures }));
          const errors = await popErrorScopes(device, scopes);
          const deferred = errors.find((error) => error !== null);
          if (deferred) throw new TerraStaticGlbRendererError('GPU scene setup failed: ' + deferred.message);
          if (bakedSurfaceGi) {
            if (!directionalShadowOptions?.bakedSurfaceGi || normalOcclusionUv1 || candidate.hasBlend || hasAnimations || hasSkin || quantized) {
              throw new TerraStaticGlbRendererError('Baked surface GI requires static opaque or masked geometry and a compatible shadow pipeline');
            }
            const coefficients = await bakeStaticSurfaceGi(device, {...parsed, materialDescriptors: resolvedMaterials}, bitmapResolution, bakedSurfaceGi);
            assertReady();
            const giBuffers = new Map<DrawPrimitive, GPUBuffer>();
            let bytesLeft = maxSceneGpuBytes - estimate.gpuBytes - textureGpuBytes;
            device.pushErrorScope('out-of-memory'); scopes.count++;
            device.pushErrorScope('validation'); scopes.count++;
            for (const draw of candidate.draws) {
              const packed = coefficients.get(surfaceGiDrawKey(draw.instance.nodeIndex, draw.meshIndex, draw.primitiveIndex));
              if (!packed || packed.length !== draw.primitive.positions.length / 3 * 28) {
                throw new TerraStaticGlbRendererError('Baked GI vertex data does not match the draw');
              }
              if (packed.byteLength > bytesLeft) throw new TerraStaticGlbRendererError('Baked GI exceeds GPU scene budget');
              bytesLeft -= packed.byteLength;
              const buffer = device.createBuffer({label: 'Terra surface GI coefficients', size: packed.byteLength,
                usage: GPUBufferUsage.VERTEX, mappedAtCreation: true});
              candidate.buffers.push(buffer);
              new Uint16Array(buffer.getMappedRange()).set(packed);
              buffer.unmap();
              giBuffers.set(draw, buffer);
            }
            const error = (await popErrorScopes(device, scopes)).find(Boolean);
            if (error) throw new TerraStaticGlbRendererError('Baked GI upload failed: ' + error.message);
            candidate.bakedSurfaceGi = giBuffers;
          }
          if (shadowClusterOptions && directionalShadowOptions && !hasAnimations && !hasSkin && !quantized) {
            const retainedGiBytes = [...(candidate.bakedSurfaceGi?.values() ?? [])].reduce((sum, buffer) => sum + buffer.size, 0);
            try {
              candidate.shadowClusters = await createStaticShadowClusters(device, candidate.draws, {
                ...shadowClusterOptions,
                maxBytes: Math.min(shadowClusterOptions.maxBytes, maxSceneGpuBytes - estimate.gpuBytes - textureGpuBytes - retainedGiBytes),
              }, !!gpuTimingOptions);
            } catch (error) {
              candidate.shadowClusterFailure = error instanceof Error ? error.message : String(error);
            }
          }
          if (morphCandidate) {
            candidate.morphSkin = await morphCandidate.createGpu(device, {
              gpuLifetime,
              maxGpuBytes: maxSceneGpuBytes - estimate.gpuBytes - extraUniformBytes - textureGpuBytes,
              isCurrent,
            });
            assertReady();
          }
        } catch (error) {
          if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
          if (!candidate) await sceneOwner.discardUploads(allocatedBuffers, [
            ...prepared.owned, ...transmissionTextures.values(), ...clearcoatTextures.values(),
            ...sheenRoughnessTextures.values(), ...specularStrengthTextures.values(), ...mappedTextures.values(),
          ], [...pbrTextureSets.values()]);
          throw error;
        } finally {
          resolution?.dispose();
        }
        if (!candidate) throw new TerraStaticGlbRendererError('GPU scene setup produced no candidate');
        candidate.quantized = quantized;
        candidate.cpuReservation = cpuEstimate + (patchGiInput?.cpuBytesEstimate ?? 0);
        candidate.gltfLights = importedLights;
        candidate.gltfLightSource = hasGltfLights ? lightSource : undefined;
        const preparedAnimations = (parsed as Partial<AnimatedSceneGLB>).animations;
        if (preparedAnimations?.length) {
          candidate.animations = preparedAnimations;
          candidate.animationBase = parsed.scene.nodes.map(node => new Float32Array(node.localMatrix));
        }
        if (alphaPickingEnabled && !candidate.morphSkin && !candidate.animations?.length && !candidate.hasBlend) {
          try {
            candidate.alphaPicker = createStaticAlphaPickingOwner({ source: bytes, scene: candidate.scene,
              materials: candidate.materialDescriptors, draws: candidate.draws });
          } catch (error) {
            candidate.alphaPickingReason = error instanceof Error ? error.message : String(error);
          }
        }
        candidate.patchGiReason = patchGiReason;
        if (patchGiInput && patchGiAvailable) {
          try {
            candidate.patchGiDraws = await createPatchGiDraws(device, candidate, patchGiInput, maxSceneGpuBytes, gpuLifetime);
            candidate.patchGiInput = patchGiInput;
            candidate.patchGiReason = undefined;
          } catch (error) {
            candidate.patchGiReason = error instanceof Error ? error.message : String(error);
          }
        }
        candidate.giGpuEstimateBytes=estimate.gpuBytes+textureGpuBytes+(candidate.patchGiDraws?patchGiInput?.raster.packedGpuBytes??0:0);
        if (tile && !candidate.draws.length) throw new TerraStaticGlbRendererError('World tile has no renderable geometry');
        const worldTile: WorldTile | undefined = tile && {
          scene: candidate,
          origin: tile.origin,
          shadowBounds: directionalShadowOptions ? getTerraStaticRendererWorldBounds(candidate) ?? undefined : undefined,
          cpuBytes: cpuEstimate,
          gpuBytes: estimate.gpuBytes + extraUniformBytes + textureGpuBytes,
          textureBytes: textureGpuBytes,
        };
        const assetBytes = { cpu: cpuEstimate, gpu: estimate.gpuBytes + extraUniformBytes + textureGpuBytes + (candidate.morphSkin?.gpuBytes ?? 0), texture: textureGpuBytes };
        await asset?.prepare(candidate, assetBytes);
        return { candidate, worldTile, assetBytes };
    }, ({ candidate, worldTile, assetBytes }) => {
      assertReady();
      destination?.signal?.throwIfAborted();
      if (asset) {
        asset.publish(candidate, assetBytes);
        return;
      }
      if (tile && worldTile) {
        sceneOwner.publishTile(tile.id, worldTile);
        return;
      }
      return publishActiveScene(candidate, admission);
    }, admission);
    if (!destination) releasePatchGiLightBinding();
  };

  const prepareProgrammatic = async (input: Parameters<TerraStaticGlbRenderer['setProgrammaticScene']>[0],
    options: NonNullable<Parameters<TerraStaticGlbRenderer['setProgrammaticScene']>[1]>,
    asset?: () => SceneAssetDestination): Promise<void> => {
    assertReady();
    const capacity = options.instanceCapacity ?? 0;
    if (!Number.isSafeInteger(capacity) || capacity < 0 || capacity > Math.min(maxDrawCount, 4096)) {
      throw new TerraStaticGlbRendererError('Programmatic instance capacity exceeds the draw limit');
    }
    if (capacity && mutableInstancesRestricted) {
      throw new TerraStaticGlbRendererError('Mutable programmatic instances currently require the direct path without LOD or scene GI');
    }
    if (worldStreaming) throw new TerraStaticGlbRendererError('Use loadWorldTile for a world-streaming renderer');
    if (accountedScene)throw new TerraStaticGlbRendererError('Accounted scene mode requires local glTF input');
    if (asset && input?.lights?.length) throw new TerraStaticGlbRendererError('Mixed scene lights belong to the frame');
    if (!layouts.directLighting && input?.lights?.length) throw new TerraStaticGlbRendererError('Programmatic scene lights require directLighting: bounded');
    if (sceneOwner.pendingCount >= 16 || sceneOwner.pendingInputBytes >= maxPendingInputBytes) throw new TerraStaticGlbRendererError('Too many queued scene operations or retained snapshots');
    const snapshot = snapshotTerraProgrammaticScene(input, {
      maxDraws: Math.min(maxDrawCount - capacity, 4096),
      retainInstanceMeshes: capacity > 0,
      maxSnapshotBytes: Math.min(maxSceneCpuBytes, maxPendingInputBytes - sceneOwner.pendingInputBytes, 64 * 1024 * 1024),
      maxGpuBytes: Math.min(maxSceneGpuBytes, 256 * 1024 * 1024),
      maxTextureBytes: Math.min(sceneLimits.maxSceneTextureBytes, 256 * 1024 * 1024),
    });
    const estimated = estimateInspectedSceneBytes(inspectStaticScene(snapshot.parsed, textureOptions));
    let gpuBaseBytes = Math.max(snapshot.gpuBytes, estimated.gpuBytes);
    if (estimated.gpuBytes > maxSceneGpuBytes || estimated.maxBufferBytes > device.limits.maxBufferSize || estimated.drawCount > maxDrawCount) throw new TerraStaticGlbRendererError('Programmatic scene exceeds configured GPU or draw limits');
    let instanceCatalog: ProgrammaticInstanceCatalog | undefined;
    let instanceCpuBytes = 0;
    if (capacity) {
      const alignment = device.limits.minUniformBufferOffsetAlignment;
      const stride = Math.ceil(MODEL_BYTES / alignment) * alignment;
      const usedMeshes = new Set(snapshot.parsed.primitives.map(primitive => primitive.positions));
      const extraGeometryBytes = snapshot.instanceMeshes.reduce((sum, primitive) => usedMeshes.has(primitive.positions) ? sum :
        sum + primitive.positions.length / 3 * (VERTEX_STRIDE + (normalOcclusionUv1 ? 8 : 0)) + primitive.indices.byteLength, 0);
      const modelBytes = capacity * stride;
      gpuBaseBytes += modelBytes + extraGeometryBytes;
      instanceCpuBytes = capacity * 512;
      if (!Number.isSafeInteger(modelBytes) || modelBytes > device.limits.maxBufferSize) {
        throw new TerraStaticGlbRendererError('Mutable instance catalog exceeds renderer resource budgets');
      }
      instanceCatalog = { meshes: snapshot.instanceMeshes, capacity, stride };
    }
    const cpuReservation = snapshot.snapshotBytes - snapshot.textureBytes + gpuBaseBytes + instanceCpuBytes;
    const initialGpuBytes = gpuBaseBytes + snapshot.textureBytes;
    if (cpuReservation + snapshot.textureBytes > maxSceneCpuBytes || initialGpuBytes > maxSceneGpuBytes) {
      throw new TerraStaticGlbRendererError('Programmatic scene exceeds configured CPU or GPU budgets');
    }
    const lightPacket = layouts.directLighting ? { lights: snapshot.lights, packet: packTerraPatchGiPbrDirectLights(snapshot.lights) } : undefined;
    return sceneOwner.enqueue(async () => {
      assertReady();
      const destination = asset?.();
      destination?.signal?.throwIfAborted();
      const geometryPlan = destination?.planSourceGeometry(snapshot.parsed.primitives, normalOcclusionUv1);
      let assetGpuBytes = initialGpuBytes;
      if (destination && (cpuReservation + snapshot.textureBytes > destination.limits.maxSceneCpuBytes ||
          initialGpuBytes - (geometryPlan?.borrowedBytes ?? 0) > destination.limits.maxSceneGpuBytes || snapshot.textureBytes > destination.limits.maxSceneTextureBytes ||
          estimated.drawCount > destination.limits.maxDrawCount)) {
        throw new TerraStaticGlbRendererError('Scene asset exceeds the remaining resource budget');
      }
      await sceneOwner.install(async ownCandidate => {
        const parsed = snapshot.parsed;
        const selected = selectStaticSceneResources(parsed, { maxPrimitives: parsed.primitives.length, maxMaterials: parsed.materials.length, maxInstances: parsed.scene.meshInstances.length, maxDraws: maxDrawCount });
        const scopes: ErrorScopeStack = { count: 0 };
        const allocatedBuffers: GPUBuffer[] = [], allocatedTextures: GPUTexture[] = [];
        const materialSlots = new Map<number, ProgrammaticGpuMaterial>();
        let candidate: ActiveScene | undefined;
        try {
          device.pushErrorScope('out-of-memory'); scopes.count++;
          device.pushErrorScope('validation'); scopes.count++;
          for (const [index, material] of snapshot.materialInputs.entries()) {
            const { textures: inputTextures, ...factors } = material;
            const textures = stageProgrammaticTextures(device, {}, inputTextures, allocatedTextures);
            const data = packProgrammaticMaterial(factors, parsed.materials[index]!, normalOcclusionUv);
            const buffer = makeSceneBuffer(device, allocatedBuffers, data, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'Terra static material ' + index);
            const group = createProgrammaticMaterialGroup(device, layouts, buffer, data.byteLength, textures, index);
            materialSlots.set(index, { ...factors, textures, buffer, group });
          }
          const source: ActiveScene['source'] = {
            kind: 'programmatic', generation: 0, poseRevision: 0, updateState: snapshot.updateState,
            cpuReservation, gpuBaseBytes, textureBytes: snapshot.textureBytes, materialSlots, instanceCatalog,
          };
          candidate = ownCandidate(buildSceneCandidate(device, layouts, allocatedBuffers, parsed, selected, snapshot.materials,
            source, geometryPlan, new Map(), new Map(), [], new Map(), new Map(), new Map(), new Map(), new Map(), normalOcclusionUv,
            new Map(), normalOcclusionUv1));
          const errors = await popErrorScopes(device, scopes);
          const deferred = errors.find(error => error !== null);
          if (deferred) throw new TerraStaticGlbRendererError('GPU scene setup failed: ' + deferred.message);
          assertReady();
        } catch (error) {
          if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
          if (!candidate) {
            if (allocatedBuffers.length) await sceneOwner.discardUploads(allocatedBuffers, [], []);
            else if (allocatedTextures.length) await gpuLifetime.waitForSafeGpuRetirement();
            disposeProgrammaticTextures(allocatedTextures);
          }
          throw error;
        }
        if (destination) {
          assetGpuBytes -= geometryPlan!.attach(candidate);
          await destination.prepare(candidate, { cpu: cpuReservation, gpu: assetGpuBytes, texture: snapshot.textureBytes });
          return candidate;
        }
        if (nextProgrammaticGeneration >= Number.MAX_SAFE_INTEGER) throw new TerraStaticGlbRendererError('Programmatic scene generation exhausted');
        if (candidate.source.kind !== 'programmatic') throw new TerraStaticGlbRendererError('Programmatic scene source changed');
        candidate.source.generation = ++nextProgrammaticGeneration;
        candidate.gltfLights = lightPacket;
        candidate.patchGiReason = patchGiUnavailableReason ?? 'Patch GI is opt-in; set options.patchGi to enable it';
        if (patchGiAvailable) {
          try {
            const giInput = prepareCanonicalProgrammaticPatchGi(candidate, cpuReservation + snapshot.textureBytes, initialGpuBytes, maxSceneCpuBytes, maxSceneGpuBytes);
            const draws = await createPatchGiDraws(device, candidate, giInput, maxSceneGpuBytes, gpuLifetime);
            assertReady();
            candidate.patchGiInput = giInput;
            candidate.patchGiDraws = draws;
            if (candidate.source.kind !== 'programmatic') throw new TerraStaticGlbRendererError('Programmatic scene source changed');
            candidate.source.cpuReservation += giInput.cpuBytesEstimate;
            candidate.patchGiReason = undefined;
          } catch (error) {
            assertReady();
            candidate.patchGiReason = error instanceof Error ? error.message : String(error);
          }
        }
        candidate.alphaPickingReason = 'Alpha picking is unavailable for programmatic scenes';
        return candidate;
      }, candidate => {
        assertReady();
        destination?.signal?.throwIfAborted();
        if (destination) {
          destination.publish(candidate, { cpu: cpuReservation, gpu: assetGpuBytes, texture: snapshot.textureBytes });
          return;
        }
        invalidateWorldGi();
        return publishActiveScene(candidate);
      });
      if (!destination) releasePatchGiLightBinding();
    }, snapshot.snapshotBytes);
  };

  return {
    loadSceneBytes, prepareProgrammatic,
    get linearBlend() { return linearBlend; },
    get morphSkinPipeline() { return morphSkinPipeline; },
    get morphSkinBoundedPipeline() { return morphSkinBoundedPipeline; },
  };
}

const MAPPED_DIRECT_MATERIAL_ABIS = {
  anisotropy: {
    bytes: TERRA_STATIC_ANISOTROPY_MATERIAL_BYTES,
    textureSlots: [TERRA_STATIC_ANISOTROPY_BINDINGS],
  },
  iridescence: {
    bytes: TERRA_STATIC_IRIDESCENCE_MATERIAL_BYTES,
    textureSlots: [TERRA_STATIC_IRIDESCENCE_BINDINGS.factor, TERRA_STATIC_IRIDESCENCE_BINDINGS.thickness],
  },
} as const satisfies Record<MappedDirectMaterialKind, {
  readonly bytes: number;
  readonly textureSlots: readonly { readonly texture: number; readonly sampler: number }[];
}>;

interface MappedDirectMaterial {
  readonly kind: MappedDirectMaterialKind;
  readonly values: Float32Array;
  readonly textureIndices: readonly (number | null)[];
}

interface PreparedBaseColorTextures {
  readonly bindings: ReadonlyMap<number, BaseColorTextureBinding>;
  readonly owned: readonly TerraTexture[];
  readonly byteSize: number;
}

function collectBaseColorTextureIndexes(scene: StaticSceneGLB, selectedMaterials?: ReadonlySet<number>, extra?: ReadonlySet<number>): Set<number> {
  const indexes = new Set(extra);
  for (let materialIndex = 0; materialIndex < scene.materials.length; materialIndex += 1) {
    if (selectedMaterials ? !selectedMaterials.has(materialIndex) : !scene.primitives.some((primitive) => primitive.materialIndex === materialIndex)) continue;
    const infos = scene.materials[materialIndex]!.textureInfos;
    for (const info of [infos?.baseColor, infos?.emissive]) {
      if (info !== null && info !== undefined) indexes.add(info.index as number);
    }
  }
  return indexes;
}

function sceneUsesMaterial(scene: StaticSceneGLB, materialIndex: number): boolean {
  return scene.primitives.some((primitive) => primitive.materialIndex === materialIndex);
}

function materialHasLinearPbrTextures(material: GltfMaterialDescriptor): boolean {
  return material.textures.metallicRoughness !== null ||
    material.textures.normal !== null ||
    material.textures.occlusion !== null;
}

function isOcclusionOnlyUv1Material(material: GltfMaterialDescriptor): boolean {
  const textures = material.textures;
  return textures.baseColor === null && textures.metallicRoughness === null && textures.normal === null &&
    textures.emissive === null && textures.occlusion?.texCoord === 1;
}

/**
 * Texture upload owns storage/sampler only. The supported UV transforms are
 * validated and uploaded in the material rows; remove their metadata only from
 * the upload adapter view, which otherwise rejects transforms it cannot bind.
 */
function pbrUploadDescriptor(material: GltfMaterialDescriptor, normalOcclusion = false): GltfMaterialDescriptor {
  const strip = <T extends { readonly textureTransform?: unknown } | null>(info: T): T => {
    if (!info?.textureTransform) return info;
    const { textureTransform: _transform, ...rest } = info;
    return rest as T;
  };
  const normalOcclusionUpload = <T extends { readonly texCoord: number; readonly textureTransform?: unknown } | null>(info: T): T => {
    if (!info) return info;
    return { ...strip(info), texCoord: 0 } as T;
  };
  return { ...material, textures: { ...material.textures,
    metallicRoughness: strip(material.textures.metallicRoughness),
    normal: normalOcclusion ? normalOcclusionUpload(material.textures.normal) : material.textures.normal,
    occlusion: normalOcclusion ? normalOcclusionUpload(material.textures.occlusion) : material.textures.occlusion,
  } };
}

function pbrTextureSetsByteSize(sets: ReadonlyMap<number, GltfPbrMaterialTextureSet>): number {
  let total = 0;
  for (const set of sets.values()) total += set.byteSize;
  return total;
}

function mipChainByteSize(width: number, height: number): number {
  let total = 0;
  for (;;) {
    total += width * height * 4;
    if (width === 1 && height === 1) break;
    width = Math.max(1, Math.floor(width / 2));
    height = Math.max(1, Math.floor(height / 2));
  }
  return total;
}

function estimateBaseColorTextureBytes(
  scene: StaticSceneGLB,
  resolution: GltfMaterialImageResolution,
  maxBytes: number,
  features: Pick<GPUSupportedFeatures, 'has'>,
  extraColorIndexes?: ReadonlySet<number>,
) {
  const storageByImage = new Map<number, { source: GltfMaterialTextureImageDescriptor; usesMipmaps: boolean }>();
  for (const textureIndex of collectBaseColorTextureIndexes(scene, undefined, extraColorIndexes)) {
    const source = resolution.textures[textureIndex];
    if (!source) fail('Color material references missing resolved texture ' + textureIndex);
    const minFilter = source.sampler.source.minFilter;
    const usesMipmaps = minFilter !== undefined && minFilter >= 9984;
    const previous = storageByImage.get(source.imageIndex);
    if (!previous || (!previous.usesMipmaps && usesMipmaps)) {
      storageByImage.set(source.imageIndex, { source, usesMipmaps });
    }
  }
  let byteSize = 0;
  for (const { source, usesMipmaps } of storageByImage.values()) {
    if (source.basis !== undefined) {
      byteSize += estimateKtx2TextureBytes(source.basis, features, source.sampler.source, 'srgb');
    } else {
      const { width, height } = source.image;
      byteSize += usesMipmaps ? mipChainByteSize(width, height) : width * height * 4;
    }
    if (!Number.isSafeInteger(byteSize) || byteSize > maxBytes) {
      fail('Color texture storage estimate exceeds configured maxSceneTextureBytes ' + maxBytes);
    }
  }
  return { byteSize, storageByImage };
}

async function uploadBaseColorTextures(
  device: GPUDevice,
  gpuLifetime: StaticRendererGpuLifetime,
  scene: StaticSceneGLB,
  resolution: GltfMaterialImageResolution,
  maxBytes: number,
  assertReady: () => void,
  selectedMaterials?: ReadonlySet<number>,
  extraColorIndexes?: ReadonlySet<number>,
): Promise<PreparedBaseColorTextures> {
  const usedIndexes = collectBaseColorTextureIndexes(scene, selectedMaterials, extraColorIndexes);
  if (usedIndexes.size === 0) return { bindings: new Map(), owned: [], byteSize: 0 };
  const estimate = estimateBaseColorTextureBytes(scene, resolution, maxBytes, device.features, extraColorIndexes);
  const uploadedByImage = new Map<number, TerraTexture>();
  const bindings = new Map<number, BaseColorTextureBinding>();
  const owned: TerraTexture[] = [];
  try {
    for (const textureIndex of usedIndexes) {
      assertReady();
      const descriptor = resolution.textures[textureIndex]!;
      let uploaded = uploadedByImage.get(descriptor.imageIndex);
      if (!uploaded) {
        const { source, usesMipmaps } = estimate.storageByImage.get(descriptor.imageIndex)!;
        if (source.basis !== undefined) {
          uploaded = await uploadKtx2BasisTexture(device, source.basis, {
            colorSpace: 'srgb', sampler: source.sampler.source, transcoder: source.transcoder,
          });
        } else {
          uploaded = usesMipmaps
            ? await uploadImageBitmapWithMipmaps(device, source.image, { colorSpace: 'srgb', sampler: source.sampler.source })
            : await uploadImageBitmapScoped(device, gpuLifetime, source.image, source.sampler);
        }
        owned.push(uploaded);
        uploadedByImage.set(descriptor.imageIndex, uploaded);
      }
      const minFilter = descriptor.sampler.source.minFilter;
      const usesMipmaps = minFilter !== undefined && minFilter >= 9984;
      const binding = await createBaseColorTextureBindingScoped(
        device,
        uploaded.texture,
        { baseMipLevel: 0, mipLevelCount: usesMipmaps ? uploaded.mipLevelCount : 1 },
        createGltfSamplerDescriptor(descriptor.sampler.source, usesMipmaps),
      );
      assertReady();
      bindings.set(textureIndex, binding);
    }
    if (await gpuLifetime.waitForQueue() === 'lost') throw new TerraStaticGlbRendererError('WebGPU device lost');
    assertReady();
    return { bindings, owned, byteSize: estimate.byteSize };
  } catch (error) {
    await gpuLifetime.waitForSafeGpuRetirement();
    for (const texture of owned) { try { texture.destroy(); } catch { /* Device may be lost. */ } }
    throw new TerraStaticGlbRendererError('Base-color texture upload failed', { cause: error });
  }
}

async function createBaseColorTextureBindingScoped(
  device: GPUDevice,
  texture: GPUTexture,
  viewDescriptor: GPUTextureViewDescriptor,
  samplerDescriptor: GPUSamplerDescriptor,
): Promise<BaseColorTextureBinding> {
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory');
    scopes.count += 1;
    device.pushErrorScope('validation');
    scopes.count += 1;

    const view = texture.createView(viewDescriptor);
    const sampler = device.createSampler(samplerDescriptor);
    const errors = await popErrorScopes(device, scopes);
    const error = errors.find((item) => item !== null);
    if (error) {
      throw new TerraStaticGlbRendererError('Base-color texture binding GPU error: ' + error.message, { cause: error });
    }
    return { view, sampler };
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    throw new TerraStaticGlbRendererError('Base-color texture binding setup failed', { cause: error });
  }
}

async function uploadImageBitmapScoped(
  device: GPUDevice,
  gpuLifetime: StaticRendererGpuLifetime,
  image: ImageBitmap,
  sampler: GltfSamplerDescriptor,
): Promise<TerraTexture> {
  const scopes: ErrorScopeStack = { count: 0 };
  let texture: TerraTexture | undefined;
  try {
    device.pushErrorScope('out-of-memory');
    scopes.count += 1;
    device.pushErrorScope('validation');
    scopes.count += 1;
    texture = uploadImageBitmap(device, image, { colorSpace: 'srgb', sampler: sampler.source });
    const errors = await popErrorScopes(device, scopes);
    const error = errors.find((item) => item !== null);
    if (error) throw new TerraStaticGlbRendererError('Base-color upload GPU error: ' + error.message);
    if (await gpuLifetime.waitForQueue() === 'lost') throw new TerraStaticGlbRendererError('WebGPU device lost');
    return texture;
  } catch (error) {
    if (scopes.count > 0) await popErrorScopes(device, scopes).catch(() => []);
    await gpuLifetime.waitForSafeGpuRetirement();
    texture?.destroy();
    throw error;
  }
}

function primitiveSortCenter(primitive: StaticPrimitive): readonly [number, number, number] {
  const p = primitive.positions;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < p.length; i += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      min[axis] = Math.min(min[axis]!, p[i + axis]!);
      max[axis] = Math.max(max[axis]!, p[i + axis]!);
    }
  }
  return [(min[0]! + max[0]!) / 2, (min[1]! + max[1]!) / 2, (min[2]! + max[2]!) / 2];
}

function makeSceneBuffer(
  device: GPUDevice, buffers: GPUBuffer[], data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags, label: string,
): GPUBuffer {
  const owned = data instanceof Uint32Array ? new Uint32Array(data) : new Float32Array(data);
  const size = Math.max(4, Math.ceil(owned.byteLength / 4) * 4);
  const buffer = device.createBuffer({ label, size, usage });
  buffers.push(buffer);
  device.queue.writeBuffer(buffer, 0, owned.buffer, owned.byteOffset, owned.byteLength);
  return buffer;
}

export function prepareCanonicalProgrammaticPatchGi(
  scene: ActiveScene, cpuBytes: number, gpuBytes: number, maxCpuBytes: number, maxGpuBytes: number,
  parsed: StaticSceneGLB = scene.parsed,
): PatchGiInputData {
  if (scene.source.kind !== 'programmatic') throw new TerraStaticGlbRendererError('Programmatic GI requires a programmatic scene');
  const instanceIndices = new Map(scene.parsed.scene.meshInstances.map((instance, index) => [instance, index]));
  for (const draw of scene.draws) {
    if (draw.doubleSided) throw new TerraStaticGlbRendererError('Patch GI does not support double-sided materials');
    const instanceIndex = instanceIndices.get(draw.instance);
    const stagedInstance = instanceIndex === undefined ? undefined : parsed.scene.meshInstances[instanceIndex];
    if (!stagedInstance || stagedInstance.meshIndex !== draw.meshIndex || stagedInstance.nodeIndex !== draw.instance.nodeIndex) {
      throw new TerraStaticGlbRendererError('Programmatic GI instance mapping changed');
    }
    const model = matrixF32(stagedInstance.node.worldMatrix, 'programmatic GI world matrix');
    try { inverseTranspose3x3(model); } catch (error) {
      throw new TerraStaticGlbRendererError('Programmatic GI world matrix must have an invertible normal transform', { cause: error });
    }
  }
  const triangleCount = scene.sourceTriangleInstances;
  const preflightGiBytes = triangleCount * 3 * (64 + 4 + 4);
  if (!Number.isSafeInteger(triangleCount) || triangleCount < 1 || triangleCount > TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES ||
      !Number.isSafeInteger(preflightGiBytes) || preflightGiBytes > TERRA_PATCH_GI_PBR_RASTER_MAX_GPU_BYTES ||
      cpuBytes + preflightGiBytes > maxCpuBytes || gpuBytes + preflightGiBytes > maxGpuBytes) {
    throw new TerraStaticGlbRendererError('Programmatic patch GI geometry exceeds configured patch or scene budget');
  }
  const giScene = prepareViewerPatchGiScene(parsed);
  const raster = prepareTerraPatchGiPbrRasterScene(parsed, giScene.patches.length);
  const giBytes = raster.packedGpuBytes;
  if (!Number.isSafeInteger(giBytes) || cpuBytes + giBytes > maxCpuBytes || gpuBytes + giBytes > maxGpuBytes) {
    throw new TerraStaticGlbRendererError('Programmatic patch GI geometry exceeds configured scene budget');
  }
  const surfaceSamples = giScene.patches.map(patch => Object.freeze({
    position: Object.freeze([Math.fround(patch.center[0] + patch.normal[0] * .05),
      Math.fround(patch.center[1] + patch.normal[1] * .05),
      Math.fround(patch.center[2] + patch.normal[2] * .05)]) as readonly [number,number,number],
    normal: patch.normal,
  }));
  if (surfaceSamples.length !== raster.patchCount) throw new TerraStaticGlbRendererError('Programmatic GI sample order does not match triangle IDs');
  return Object.freeze({ scene: parsed, raster, surfaceSamples: Object.freeze(surfaceSamples), cpuBytesEstimate: giBytes });
}

/** Reuse GI buffers only when every local stream and draw-to-patch mapping is identical. */
export function rebindProgrammaticGiCandidate(
  scene: ActiveScene, candidate: PatchGiInputData, materialScene?: StaticSceneGLB,
): { readonly input: PatchGiInputData; readonly draws: readonly PatchGiDraw[] } {
  const prior = scene.patchGiInput, draws = scene.patchGiDraws;
  if (!prior || !draws || prior.raster.patchCount !== candidate.raster.patchCount ||
      prior.raster.draws.length !== candidate.raster.draws.length || draws.length !== candidate.raster.draws.length) {
    throw new TerraStaticGlbRendererError('Programmatic GI patch mapping changed');
  }
  const equalBytes = (left: ArrayBufferView, right: ArrayBufferView): boolean => {
    if (left.byteLength !== right.byteLength) return false;
    const a = new Uint8Array(left.buffer, left.byteOffset, left.byteLength);
    const b = new Uint8Array(right.buffer, right.byteOffset, right.byteLength);
    return a.every((value, index) => value === b[index]);
  };
  const rebound = candidate.raster.draws.map((raster, index) => {
    const old = prior.raster.draws[index]!, draw = draws[index]!;
    const source = scene.parsed.scene.meshInstances[raster.meshInstanceIndex];
    if (draw.raster !== old || !source || draw.source.instance !== source ||
        draw.source.meshIndex !== raster.meshIndex || draw.source.primitiveIndex !== raster.primitiveIndex ||
        old.meshInstanceIndex !== raster.meshInstanceIndex || old.meshIndex !== raster.meshIndex ||
        old.primitiveIndex !== raster.primitiveIndex || (!materialScene && old.material !== raster.material) ||
        old.firstPatchIndex !== raster.firstPatchIndex || old.patchCount !== raster.patchCount ||
        !equalBytes(old.vertices, raster.vertices) || !equalBytes(old.patchIndices, raster.patchIndices) ||
        !equalBytes(old.indices, raster.indices)) {
      throw new TerraStaticGlbRendererError('Programmatic GI local geometry or patch identity changed');
    }
    return Object.freeze({ ...draw, raster });
  });
  return { input: Object.freeze({ ...candidate, scene: materialScene ?? scene.parsed }), draws: Object.freeze(rebound) };
}

export async function createPatchGiDraws(
  device: GPUDevice,
  scene: ActiveScene,
  input: PatchGiInputData,
  maxSceneGpuBytes: number,
  gpuLifetime: StaticRendererGpuLifetime,
  external?: { readonly buffers: GPUBuffer[]; readonly isCurrent: () => boolean; readonly raceDeviceLoss: <T>(operation: Promise<T>) => Promise<T> },
): Promise<readonly PatchGiDraw[]> {
  if (input.raster.packedGpuBytes > TERRA_PATCH_GI_PBR_RASTER_MAX_GPU_BYTES ||
      input.raster.packedGpuBytes + estimateInspectedSceneBytes(
        inspectStaticScene(scene.parsed, { allowTextureTransform: true }),
      ).gpuBytes > maxSceneGpuBytes) {
    throw new TerraStaticGlbRendererError('Patch GI geometry exceeds the renderer GPU resource budget');
  }
  const instanceIndices = new Map<StaticSceneGLB['scene']['meshInstances'][number], number>();
  for (let index = 0; index < scene.parsed.scene.meshInstances.length; index += 1) {
    instanceIndices.set(scene.parsed.scene.meshInstances[index]!, index);
  }
  const sourceByKey = new Map<string, DrawPrimitive>();
  for (const draw of scene.draws) {
    const instanceIndex = instanceIndices.get(draw.instance);
    if (instanceIndex === undefined) throw new TerraStaticGlbRendererError('PBR GI draw could not identify its source instance');
    sourceByKey.set(instanceIndex + ':' + draw.meshIndex + ':' + draw.primitiveIndex, draw);
  }
  const allocated: GPUBuffer[] = [];
  const scopes: ErrorScopeStack = { count: 0 };
  try {
    device.pushErrorScope('out-of-memory');
    scopes.count += 1;
    device.pushErrorScope('validation');
    scopes.count += 1;
    const draws: PatchGiDraw[] = [];
    for (const raster of input.raster.draws) {
      const source = sourceByKey.get(raster.meshInstanceIndex + ':' + raster.meshIndex + ':' + raster.primitiveIndex);
      if (!source) throw new TerraStaticGlbRendererError('PBR GI raster draw has no matching static renderer material/model draw');
      const makeOwnedBuffer = (
        label: string,
        data: Float32Array | Uint32Array,
        usage: GPUBufferUsageFlags,
      ): GPUBuffer => {
        if (data.byteLength <= 0 || data.byteLength > device.limits.maxBufferSize) {
          throw new TerraStaticGlbRendererError(label + ' exceeds device.limits.maxBufferSize');
        }
        const buffer = device.createBuffer({ label, size: data.byteLength, usage, ...(external ? { mappedAtCreation: true } : {}) });
        allocated.push(buffer);
        if (external) {
          new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
          buffer.unmap();
        } else device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
        return buffer;
      };
      const vertex = makeOwnedBuffer('Terra static patch GI expanded PBR vertices', raster.vertices, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
      const patchIds = makeOwnedBuffer('Terra static patch GI triangle IDs', raster.patchIndices, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
      const index = makeOwnedBuffer('Terra static patch GI triangle indices', raster.indices, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
      draws.push(Object.freeze({ raster, source, vertex, patchIds, index }));
    }
    const errors = external ? await external.raceDeviceLoss(popErrorScopes(device, scopes)) : await popErrorScopes(device, scopes);
    const gpuError = errors.find((error) => error !== null);
    if (gpuError) throw new TerraStaticGlbRendererError('Patch GI geometry GPU error: ' + gpuError.message, { cause: gpuError });
    if (external && !external.isCurrent()) throw new TerraStaticGlbRendererError('World GI scene changed');
    (external?.buffers ?? scene.buffers).push(...allocated);
    return Object.freeze(draws);
  } catch (error) {
    if (scopes.count > 0) {
      const pop = popErrorScopes(device, scopes);
      if (external) await external.raceDeviceLoss(pop).catch(() => undefined); else await pop.catch(() => undefined);
    }
    if (!external) await gpuLifetime.waitForSafeGpuRetirement();
    for (const buffer of allocated) { try { buffer.destroy(); } catch { /* Device may be lost. */ } }
    throw error instanceof TerraStaticGlbRendererError
      ? error
      : new TerraStaticGlbRendererError('Patch GI geometry setup failed', { cause: error });
  }
}

function buildSceneCandidate(
  device: GPUDevice,
  layouts: RendererLayouts,
  buffers: GPUBuffer[],
  parsed: StaticSceneGLB,
  selectedView: StaticSelectedSceneView,
  materialDescriptors: GltfMaterialDescriptors,
  source: ActiveScene['source'],
  geometryPlan: MixedSourceGeometryPlan | undefined,
  baseColorBindings: ReadonlyMap<number, BaseColorTextureBinding>,
  pbrTextureSets: ReadonlyMap<number, GltfPbrMaterialTextureSet>,
  ownedTextures: readonly TerraTexture[],
  iorClearcoatMaterials: ReadonlyMap<number, Float32Array>,
  iorSpecularMaterials: ReadonlyMap<number, Float32Array>,
  iorSpecularClearcoatMaterials: ReadonlyMap<number, Float32Array>,
  baseColorTransforms: ReadonlyMap<number, GltfTextureTransformGpuInputs>,
  pbrTransforms: ReadonlyMap<number, ViewerPbrTextureUvTransforms>,
  normalOcclusion: boolean,
  normalOcclusionTransforms: ReadonlyMap<number, ViewerNormalOcclusionUvMaterial>,
  uv1: boolean,
  transmissionMaterials?: ReadonlyMap<number, StaticRendererTransmissionMaterial>,
  transmissionTextures?: ReadonlyMap<number, TerraTexture>,
  texturedClearcoatMaterials?: ReadonlyMap<number, TexturedIorClearcoatMaterial>,
  clearcoatTextures?: ReadonlyMap<number, TerraTexture>,
  sheen?: {
    readonly materials: ReadonlyMap<number, StaticRendererSheenMaterial>;
    readonly roughnessTextures: ReadonlyMap<number, TerraTexture>;
  },
  texturedSpecular?: {
    readonly materials: ReadonlyMap<number, TexturedIorSpecularMaterial>;
    readonly strengthTextures: ReadonlyMap<number, TerraTexture>;
  },
  layeredUniformTails?: ReadonlyMap<number, Float32Array>,
  mappedMaterialInputs?: {
    readonly materials: ReadonlyMap<number, MappedDirectMaterial>;
    readonly textures: ReadonlyMap<number, TerraTexture>;
  },
): ActiveScene {
  const usage = GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST;
  const indexUsage = GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST;
  const textures = [...ownedTextures, ...(transmissionTextures?.values() ?? []),
    ...(clearcoatTextures?.values() ?? []), ...(sheen?.roughnessTextures.values() ?? []),
    ...(texturedSpecular?.strengthTextures.values() ?? []), ...(mappedMaterialInputs?.textures.values() ?? [])];
  const perMaterialGroups = new Map<number, GPUBindGroup>();
  try {
    const materials = parsed.materials;
    const catalog = source.kind === 'programmatic' ? source.instanceCatalog : undefined;
    if (source.kind === 'programmatic') {
      for (const [index, slot] of source.materialSlots) perMaterialGroups.set(index, slot.group);
    }
    for (const i of source.kind === 'programmatic' ? [] : selectedView.materialIndices) {
      const pbrTextures = pbrTextureSets.get(i);
      const layeredMaterial = layeredUniformTails?.get(i);
      const mappedMaterial = mappedMaterialInputs?.materials.get(i);
      const mappedAbi = mappedMaterial && MAPPED_DIRECT_MATERIAL_ABIS[mappedMaterial.kind];
      const mappedMaterialLayout = mappedMaterial && layouts[mappedMaterial.kind]?.material;
      const texturedClearcoat = texturedClearcoatMaterials?.get(i);
      let iorClearcoatUniform = iorClearcoatMaterials.get(i);
      if (texturedClearcoat && !layeredMaterial) {
        iorClearcoatUniform = new Float32Array(TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES / 4);
        iorClearcoatUniform.set(packMaterial(materials[i]!, pbrTextures, baseColorTransforms.get(i), pbrTransforms.get(i)));
        iorClearcoatUniform.set(texturedClearcoat.values, MATERIAL_BYTES / 4);
      }
      const texturedSpecularMaterial = texturedSpecular?.materials.get(i);
      let iorSpecularUniform = iorSpecularMaterials.get(i);
      if (texturedSpecularMaterial && !layeredMaterial) {
        iorSpecularUniform = new Float32Array(TERRA_VIEWER_TEXTURED_IOR_SPECULAR_ABI_BYTES / 4);
        iorSpecularUniform.set(packMaterial(materials[i]!, pbrTextures, baseColorTransforms.get(i), pbrTransforms.get(i)));
        iorSpecularUniform.set(texturedSpecularMaterial.values, MATERIAL_BYTES / 4);
      }
      const iorSpecularClearcoatUniform = iorSpecularClearcoatMaterials.get(i);
      const sheenMaterial = sheen?.materials.get(i);
      const extensionRows = Number(iorClearcoatUniform !== undefined) + Number(iorSpecularUniform !== undefined) +
        Number(iorSpecularClearcoatUniform !== undefined) + Number(layeredMaterial !== undefined || sheenMaterial !== undefined) +
        Number(mappedMaterial !== undefined);
      if (extensionRows > 1) throw new TerraStaticGlbRendererError('one material cannot use multiple direct material layouts');
      if (iorClearcoatUniform && !layouts.iorClearcoat) throw new TerraStaticGlbRendererError('IOR+clearcoat material layout is unavailable');
      if (iorSpecularUniform && !layouts.iorSpecular) throw new TerraStaticGlbRendererError('IOR+specular material layout is unavailable');
      if (iorSpecularClearcoatUniform && !layouts.iorSpecularClearcoat) throw new TerraStaticGlbRendererError('IOR+specular+clearcoat material layout is unavailable');
      const extensionUniform = iorSpecularClearcoatUniform ?? iorClearcoatUniform ?? iorSpecularUniform;
      let baseUniform = extensionUniform ?? packMaterial(materials[i]!, pbrTextures, baseColorTransforms.get(i), pbrTransforms.get(i), uv1);
      if (layeredMaterial || sheenMaterial || mappedMaterial) {
        const materialBytes = layeredMaterial ? TERRA_STATIC_LAYERED_MATERIAL_BYTES : mappedAbi?.bytes ?? TERRA_STATIC_SHEEN_MATERIAL_BYTES;
        const packed = new Float32Array(materialBytes / 4);
        packed.set(baseUniform);
        packed.set(layeredMaterial ?? mappedMaterial?.values ?? sheenMaterial!.values, MATERIAL_BYTES / 4);
        baseUniform = packed;
      }
      const uniformData = normalOcclusion ? packTerraViewerNormalOcclusionMaterialPayload(baseUniform, packViewerNormalOcclusionUvRows(normalOcclusionTransforms.get(i) ?? {})) : baseUniform;
      const uniform = makeSceneBuffer(device, buffers, uniformData, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'Terra static material ' + i);
      const baseColorTextureIndex = materials[i]!.textureInfos?.baseColor?.index;
      const baseColorBinding = baseColorTextureIndex === undefined ? undefined : baseColorBindings.get(baseColorTextureIndex as number);
      if (baseColorTextureIndex !== undefined && !baseColorBinding) {
        throw new TerraStaticGlbRendererError('Missing prepared baseColorTexture ' + baseColorTextureIndex);
      }
      const emissiveTextureIndex = materials[i]!.textureInfos?.emissive?.index;
      const emissiveBinding = emissiveTextureIndex === undefined ? undefined : baseColorBindings.get(emissiveTextureIndex as number);
      if (emissiveTextureIndex !== undefined && !emissiveBinding) {
        throw new TerraStaticGlbRendererError('Missing prepared emissiveTexture ' + emissiveTextureIndex);
      }
      const glass = transmissionMaterials?.get(i);
      const transmissionEntries: GPUBindGroupEntry[] = [];
      if (glass) {
        if (layeredMaterial) throw new TerraStaticGlbRendererError('Glass and layered direct shading require separate materials');
        const glassUniform = makeSceneBuffer(device, buffers, glass.values, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'Terra static transmission material ' + i);
        const transmission = glass.transmissionTextureIndex === null ? undefined : transmissionTextures?.get(glass.transmissionTextureIndex);
        const thickness = glass.thicknessTextureIndex === null ? undefined : transmissionTextures?.get(glass.thicknessTextureIndex);
        if ((glass.transmissionTextureIndex !== null && !transmission) || (glass.thicknessTextureIndex !== null && !thickness)) {
          throw new TerraStaticGlbRendererError('Missing prepared transmission or thickness texture');
        }
        transmissionEntries.push(
          { binding: transmissionBindings.uniform, resource: { buffer: glassUniform } },
          { binding: transmissionBindings.transmissionTexture, resource: transmission?.view ?? layouts.fallbacks[0]!.createView() },
          { binding: transmissionBindings.transmissionSampler, resource: transmission?.sampler ?? layouts.sampler },
          { binding: transmissionBindings.thicknessTexture, resource: thickness?.view ?? layouts.fallbacks[0]!.createView() },
          { binding: transmissionBindings.thicknessSampler, resource: thickness?.sampler ?? layouts.sampler },
        );
      }
      const clearcoatEntries: GPUBindGroupEntry[] = [];
      if (texturedClearcoat || layeredMaterial) {
        const bindings = layeredMaterial ? {
          clearcoat: TERRA_STATIC_LAYERED_BINDINGS.clearcoatStrength,
          roughness: TERRA_STATIC_LAYERED_BINDINGS.clearcoatRoughness,
          normal: TERRA_STATIC_LAYERED_BINDINGS.clearcoatNormal,
        } : TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_BINDINGS;
        for (const [index, slot, fallback] of [
          [texturedClearcoat?.clearcoatTextureIndex ?? null, bindings.clearcoat, 0],
          [texturedClearcoat?.clearcoatRoughnessTextureIndex ?? null, bindings.roughness, 0],
          [texturedClearcoat?.clearcoatNormalTextureIndex ?? null, bindings.normal, 3],
        ] as const) {
          const texture = index === null ? undefined : clearcoatTextures?.get(index);
          if (index !== null && !texture) throw new TerraStaticGlbRendererError('Missing prepared clearcoat texture ' + index);
          clearcoatEntries.push(
            { binding: slot.texture, resource: texture?.view ?? layouts.fallbacks[fallback]!.createView() },
            { binding: slot.sampler, resource: texture?.sampler ?? layouts.sampler },
          );
        }
      }
      const sheenEntries: GPUBindGroupEntry[] = [];
      if (sheenMaterial || layeredMaterial) {
        const pipeline = layeredMaterial ? layouts.layered : layouts.sheen;
        if (!pipeline) throw new TerraStaticGlbRendererError('Sheen material layout is unavailable');
        const bindings = layeredMaterial ? {
          color: TERRA_STATIC_LAYERED_BINDINGS.sheenColor, roughness: TERRA_STATIC_LAYERED_BINDINGS.sheenRoughness,
        } : TERRA_STATIC_SHEEN_BINDINGS;
        const colorIndex = sheenMaterial?.colorTextureIndex ?? null;
        const color = colorIndex === null ? undefined : baseColorBindings.get(colorIndex);
        const roughnessIndex = sheenMaterial?.roughnessTextureIndex ?? null;
        const roughness = roughnessIndex === null ? undefined :
          (sheen?.roughnessTextures.get(roughnessIndex) ?? baseColorBindings.get(roughnessIndex));
        if ((colorIndex !== null && !color) || (roughnessIndex !== null && !roughness)) {
          throw new TerraStaticGlbRendererError('Missing prepared sheen color or roughness texture');
        }
        sheenEntries.push(
          { binding: bindings.color.texture, resource: color?.view ?? layouts.fallbacks[0]!.createView() },
          { binding: bindings.color.sampler, resource: color?.sampler ?? layouts.sampler },
          { binding: bindings.roughness.texture, resource: roughness?.view ?? layouts.fallbacks[0]!.createView() },
          { binding: bindings.roughness.sampler, resource: roughness?.sampler ?? layouts.sampler },
          ...pipeline.lutEntries,
        );
      }
      const specularEntries: GPUBindGroupEntry[] = [];
      if (texturedSpecularMaterial || layeredMaterial) {
        const bindings = layeredMaterial ? {
          color: TERRA_STATIC_LAYERED_BINDINGS.specularColor, strength: TERRA_STATIC_LAYERED_BINDINGS.specularStrength,
        } : TERRA_VIEWER_TEXTURED_IOR_SPECULAR_BINDINGS;
        const colorTextureIndex = texturedSpecularMaterial?.colorTextureIndex ?? null;
        const strengthTextureIndex = texturedSpecularMaterial?.strengthTextureIndex ?? null;
        const color = colorTextureIndex === null ? undefined : baseColorBindings.get(colorTextureIndex);
        const strength = strengthTextureIndex === null ? undefined :
          (texturedSpecular?.strengthTextures.get(strengthTextureIndex) ?? baseColorBindings.get(strengthTextureIndex));
        if ((colorTextureIndex !== null && !color) || (strengthTextureIndex !== null && !strength)) {
          throw new TerraStaticGlbRendererError('Missing prepared specular color or strength texture');
        }
        specularEntries.push(
          { binding: bindings.color.texture, resource: color?.view ?? layouts.fallbacks[0]!.createView() },
          { binding: bindings.color.sampler, resource: color?.sampler ?? layouts.sampler },
          { binding: bindings.strength.texture, resource: strength?.view ?? layouts.fallbacks[0]!.createView() },
          { binding: bindings.strength.sampler, resource: strength?.sampler ?? layouts.sampler },
        );
      }
      const mappedTextureEntries: GPUBindGroupEntry[] = [];
      if (mappedMaterial && mappedAbi) {
        if (!mappedMaterialLayout || glass) throw new TerraStaticGlbRendererError('Mapped direct material layout is unavailable');
        for (const [slot, bindings] of mappedAbi.textureSlots.entries()) {
          const textureIndex = mappedMaterial.textureIndices[slot] ?? null;
          const texture = textureIndex === null ? undefined : mappedMaterialInputs?.textures.get(textureIndex);
          if (textureIndex !== null && !texture) {
            throw new TerraStaticGlbRendererError('Missing prepared ' + mappedMaterial.kind + ' texture ' + textureIndex);
          }
          mappedTextureEntries.push(
            { binding: bindings.texture, resource: texture?.view ?? layouts.fallbacks[0]!.createView() },
            { binding: bindings.sampler, resource: texture?.sampler ?? layouts.sampler },
          );
        }
      }
      const group = device.createBindGroup({
        label: 'Terra static material bind group ' + i,
        layout: glass ? layouts.transmission!.material : mappedMaterialLayout ?? (layeredMaterial ? layouts.layered!.material :
          sheenMaterial ? layouts.sheen!.material : iorSpecularClearcoatUniform
          ? layouts.iorSpecularClearcoat!.material
          : iorClearcoatUniform
            ? layouts.iorClearcoat!.material
            : iorSpecularUniform
              ? layouts.iorSpecular!.material
              : layouts.material),
        entries: [
          ...staticPbrMaterialBindings(layouts, uniform, uniformData.byteLength, {
            baseColor: baseColorBinding, metallicRoughness: pbrTextures?.metallicRoughness?.binding.texture,
            emissive: emissiveBinding, normal: pbrTextures?.normal?.binding.texture,
            occlusion: pbrTextures?.occlusion?.binding.texture,
          }),
          ...transmissionEntries,
          ...clearcoatEntries,
          ...sheenEntries,
          ...specularEntries,
          ...mappedTextureEntries,
        ],
      });
      perMaterialGroups.set(i, group);
    }
    const primitiveByMesh = new Map<number, DrawPrimitive[]>();
    // Programmatic snapshots own one position array per input mesh; all
    // material variants of that mesh share the same validated geometry inputs.
    const programmaticGeometry = new Map<Float32Array, ProgrammaticMeshGpu>();
    function prepareGeometry(primitive: StaticPrimitive): ProgrammaticMeshGpu {
      let packed = source.kind === 'programmatic' ? programmaticGeometry.get(primitive.positions) : undefined;
      if (packed && (packed.primitive.normals !== primitive.normals || packed.primitive.indices !== primitive.indices ||
          packed.primitive.attributes !== primitive.attributes)) {
        throw new TerraStaticGlbRendererError('Programmatic mesh geometry identity changed');
      }
      const resident = !packed && geometryPlan?.get(primitive);
      if (resident) {
        packed = { ...resident, primitive };
        programmaticGeometry.set(primitive.positions, packed);
      }
      if (!packed) {
        const geometry = createInterleavedGeometry(primitive);
        const vertex = makeSceneBuffer(device, buffers, geometry.vertices, usage, 'Terra static mesh vertices');
        const index = makeSceneBuffer(device, buffers, geometry.indices, indexUsage, 'Terra static mesh indices');
        const uv1Data = uv1 ? (primitive.attributes?.TEXCOORD_1
          ? createViewerTexcoord1VertexStream(primitive).texcoord1
          : new Float32Array((geometry.vertices.length / (VERTEX_STRIDE / 4)) * 2)) : undefined;
        const uv1Vertex = uv1Data ? makeSceneBuffer(device, buffers, uv1Data, usage, 'Terra static mesh TEXCOORD_1') : undefined;
        packed = { primitive, vertex, index, uv1Vertex, indexCount: geometry.indices.length };
        geometryPlan?.staged(primitive, packed);
        if (source.kind === 'programmatic') programmaticGeometry.set(primitive.positions, packed);
      }
      return packed;
    }
    for (const { primitive } of selectedView.primitives) {
      const { vertex, index, uv1Vertex, indexCount } = prepareGeometry(primitive);
      const materialGroup = primitive.materialIndex === undefined
        ? layouts.defaultMaterialGroup
        : perMaterialGroups.get(primitive.materialIndex);
      if (!materialGroup) throw new TerraStaticGlbRendererError('Selected primitive material bind group is missing');
      const list = primitiveByMesh.get(primitive.meshIndex) ?? [];
      const transmission = primitive.materialIndex === undefined ? undefined : transmissionMaterials?.get(primitive.materialIndex);
      const usesLayeredPipeline = primitive.materialIndex !== undefined && layeredUniformTails?.has(primitive.materialIndex) === true;
      list.push({
        primitive,
        transmission,
        meshIndex: primitive.meshIndex,
        primitiveIndex: primitive.primitiveIndex,
        doubleSided: primitive.materialIndex !== undefined && materials[primitive.materialIndex]!.doubleSided && !transmission?.volume,
        blend: primitive.materialIndex !== undefined && materials[primitive.materialIndex]!.alphaMode === 'BLEND',
        sortCenter: primitiveSortCenter(primitive),
        vertex,
        uv1Vertex,
        index,
        indexCount,
        materialGroup,
        usesLayeredPipeline,
        mappedMaterial: primitive.materialIndex === undefined ? undefined : mappedMaterialInputs?.materials.get(primitive.materialIndex)?.kind,
        usesIorClearcoatPipeline: !usesLayeredPipeline && primitive.materialIndex !== undefined &&
          (iorClearcoatMaterials.has(primitive.materialIndex) || texturedClearcoatMaterials?.has(primitive.materialIndex) === true),
        usesIorSpecularPipeline: !usesLayeredPipeline && primitive.materialIndex !== undefined &&
          (iorSpecularMaterials.has(primitive.materialIndex) || texturedSpecular?.materials.has(primitive.materialIndex) === true),
        usesIorSpecularClearcoatPipeline: primitive.materialIndex !== undefined && iorSpecularClearcoatMaterials.has(primitive.materialIndex),
        usesSheenPipeline: !usesLayeredPipeline && primitive.materialIndex !== undefined && sheen?.materials.has(primitive.materialIndex) === true,
        modelBuffer: undefined as unknown as GPUBuffer,
        modelGroup: undefined as unknown as GPUBindGroup,
        instance: undefined as unknown as StaticSceneGLB['scene']['meshInstances'][number],
      });
      primitiveByMesh.set(primitive.meshIndex, list);
    }
    const draws: DrawPrimitive[] = [];
    for (const instance of parsed.scene.meshInstances) {
      const geometry = primitiveByMesh.get(instance.meshIndex) ?? [];
      for (const primitiveDraw of geometry) {
        const modelBuffer = device.createBuffer({ label: 'Terra static instance model uniform', size: MODEL_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        buffers.push(modelBuffer);
        const modelGroup = device.createBindGroup({
          label: 'Terra static instance model bind group',
          layout: layouts.model,
          entries: [{ binding: 0, resource: { buffer: modelBuffer, offset: 0, size: MODEL_BYTES } }],
        });
        draws.push({ ...primitiveDraw, modelBuffer, modelGroup, instance });
      }
    }
    if (draws.length !== selectedView.drawCount) throw new TerraStaticGlbRendererError('Selected scene draw mapping changed');
    let instancePool: ProgrammaticInstancePool | undefined;
    if (catalog) {
      const meshes = catalog.meshes.map(prepareGeometry);
      const buffer = device.createBuffer({ label: 'Terra mutable instance model pool',
        size: catalog.capacity * catalog.stride, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      buffers.push(buffer);
      const groups = Array.from({ length: catalog.capacity }, (_, slot) => device.createBindGroup({
        label: 'Terra mutable instance model slot ' + slot,
        layout: layouts.model,
        entries: [{ binding: 0, resource: { buffer, offset: slot * catalog.stride, size: MODEL_BYTES } }],
      }));
      instancePool = {
        entries: new ProgrammaticInstanceSlots(catalog.capacity, meshes.length, materials.length),
        meshes, groups, buffer, stride: catalog.stride, materials: perMaterialGroups,
        authoredDraws: draws, authoredInstances: parsed.scene.meshInstances,
        draws: new Map(), handles: new Map(), dirtyModels: new Map(),
      };
    }
    return { scene: parsed.scene, parsed, materialDescriptors, source, baseColorBindings, worldOverrides: new Map(), hasBlend: draws.some(draw => draw.blend), hasTransmission: draws.some(draw => draw.transmission), sourceTriangleInstances: draws.reduce((sum, draw) => sum + draw.indexCount / 3, 0), draws, buffers, textures, instancePool, pbrTextureSets: [...pbrTextureSets.values()] };
  } catch (error) {
    // The installer retires these partial allocations after the upload fence.
    throw new TerraStaticGlbRendererError('GPU scene allocation failed', { cause: error });
  }
}
