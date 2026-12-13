import { createViewerSceneGpuStage } from './viewer-scene-gpu-stage.ts';
import { createViewerSceneTextureStage, type ViewerSceneTextureStageOptions } from './materials/viewer-scene-texture-stage.ts';
import { createViewerSceneMaterialStage } from './materials/viewer-scene-material-stage.ts';
import { createViewerSceneDrawStage, type ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import { createViewerClusterStage } from './geometry/viewer-cluster-stage.ts';
import type { importViewerGlb } from './viewer-glb-import.ts';
import type { prepareViewerSceneLoad } from './viewer-scene-load-preparation.ts';
import { prepareViewerSceneDeformation } from './viewer-scene-deformation-preparation.ts';
import { prepareViewerNormalMappedTangents } from './materials/viewer-normal-mapped-tangent-preparation.ts';
import type { ViewerSceneRequestResult } from './viewer-scene-request.ts';
import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { FrustumPlane } from '../geometry/cluster-cull-gpu.ts';
import type { TerraTexture } from '../materials/texture.ts';
import type { ViewerSceneInstanceResource } from './viewer-scene-gpu-stage.ts';
import { prepareViewerSceneMorphAutoFit } from './viewer-scene-runtime-preparation.ts';
import { releaseViewerClusterState, releaseViewerWorkgroupCompactState } from './geometry/viewer-cluster-stage.ts';
import type { createViewerDrawSceneOwner } from './viewer-draw-scene-owner.ts';
import type { createViewerDeformationSceneOwner } from './animation/viewer-deformation-scene-owner.ts';
import type { createViewerClusterSceneOwner } from './geometry/viewer-cluster-scene-owner.ts';
import type { createViewerActiveSceneOwner } from './viewer-scene-activation.ts';

export interface ViewerSceneBuildTransactionOptions {
  readonly device: GPUDevice;
  readonly modelLayout: GPUBindGroupLayout;
  readonly materialLayout: GPUBindGroupLayout;
  readonly normalOcclusionMaterialLayout?: GPUBindGroupLayout;
  readonly fileBytes: ArrayBuffer;
  readonly imported: Awaited<ReturnType<typeof importViewerGlb>>;
  readonly sceneLoad: ReturnType<typeof prepareViewerSceneLoad>;
  readonly deformation: ReturnType<typeof prepareViewerSceneDeformation>;
  readonly generatedTangentsByPrimitive: ReadonlyMap<StaticPrimitive, Float32Array>;
  readonly getResolvedTextures: ViewerSceneTextureStageOptions['getResolvedTextures'];
  readonly getFrustumPlanes: () => readonly FrustumPlane[];
  readonly isCurrentRequest: () => boolean;
  readonly acquireDeviceBuildQueue: (device: GPUDevice) => Promise<() => void>;
  /** Caller may lazily initialize shared unlit pipelines; those remain caller-owned. */
  readonly ensureUnlitPipelines: () => Promise<void>;
}
export interface ViewerSceneBuildTransactionFactories {
  readonly createGpu: typeof createViewerSceneGpuStage;
  readonly createTextures: typeof createViewerSceneTextureStage;
  readonly createMaterials: typeof createViewerSceneMaterialStage;
  readonly createDraws: typeof createViewerSceneDrawStage;
  readonly createClusters: typeof createViewerClusterStage<ViewerPreparedDrawItem>;
}

export interface ViewerPreparedSceneBuildOptions {
  readonly request: Extract<ViewerSceneRequestResult, { state: 'ready' }>;
  readonly pntPipelinesReady: boolean;
  readonly allowGeneratedTangents: boolean;
  readonly normalOcclusionMaterialLayout?: GPUBindGroupLayout;
  readonly getFrustumPlanes: ViewerSceneBuildTransactionOptions['getFrustumPlanes'];
  readonly isCurrentRequest: () => boolean;
  readonly acquireDeviceBuildQueue: ViewerSceneBuildTransactionOptions['acquireDeviceBuildQueue'];
  readonly ensureUnlitPipelines: ViewerSceneBuildTransactionOptions['ensureUnlitPipelines'];
  /** Runs synchronously before asynchronous allocations, matching existing plan publication. */
  readonly onDeformation: (plan: ReturnType<typeof prepareViewerSceneDeformation>) => void;
}

/** Owns decoded image and staged build cleanup until the ready transaction is returned. */
export async function prepareViewerSceneBuild(
  options: ViewerPreparedSceneBuildOptions,
  factories: {
    deformation: typeof prepareViewerSceneDeformation;
    tangents: typeof prepareViewerNormalMappedTangents;
    transaction: typeof createViewerSceneBuildTransaction;
  } = { deformation: prepareViewerSceneDeformation, tangents: prepareViewerNormalMappedTangents, transaction: createViewerSceneBuildTransaction },
) {
  const { request } = options;
  const { fileBytes, imported, sceneLoad, gpu } = request;
  let transaction: ReturnType<typeof createViewerSceneBuildTransaction> | undefined;
  let transferred = false;
  try {
    const deformation = factories.deformation({ fileBytes, imported, sceneLoad, pntPipelinesReady: options.pntPipelinesReady });
    options.onDeformation(deformation);
    const tangents = factories.tangents({
      primitives: sceneLoad.usedPrimitives, hasTextureScene: imported.textureScene !== undefined,
      allowGeneratedTangents: options.allowGeneratedTangents,
      usesNormalTexture: primitive => primitive.materialIndex !== undefined && Boolean(imported.textureDescriptors[primitive.materialIndex]?.textures.normal),
    });
    transaction = factories.transaction({
      device: gpu.device, modelLayout: gpu.modelLayout, materialLayout: gpu.materialLayout,
      normalOcclusionMaterialLayout: options.normalOcclusionMaterialLayout,
      fileBytes, imported, sceneLoad, deformation, generatedTangentsByPrimitive: tangents.tangents,
      getResolvedTextures: () => imported.textureScene?.textureImages.textures ?? imported.skinnedTextureImages?.textures,
      getFrustumPlanes: options.getFrustumPlanes, isCurrentRequest: options.isCurrentRequest,
      acquireDeviceBuildQueue: options.acquireDeviceBuildQueue, ensureUnlitPipelines: options.ensureUnlitPipelines,
    });
    await transaction.prepare();
    if (!options.isCurrentRequest()) return { state: 'stale' as const };
    transferred = true;
    return { state: 'ready' as const, transaction, deformation, generatedTangentPrimitiveCount: tangents.generatedCount };
  } catch (error) {
    if (!options.isCurrentRequest()) return { state: 'stale' as const };
    throw error;
  } finally {
    if (!transferred) { try { transaction?.rollback(); } catch { /* Continue independent cleanup. */ } }
    try { imported.textureScene?.dispose(); } catch { /* Continue independent cleanup. */ }
    try { imported.skinnedTextureImages?.dispose(); } catch { /* Continue independent cleanup. */ }
  }
}

export interface ViewerSceneBuildCommitOptions {
  readonly transaction: ReturnType<typeof createViewerSceneBuildTransaction>;
  readonly request: Extract<ViewerSceneRequestResult, { state: 'ready' }>;
  readonly deformation: ReturnType<typeof prepareViewerSceneDeformation>;
  readonly drawOwner: ReturnType<typeof createViewerDrawSceneOwner>;
  readonly deformationOwner: ReturnType<typeof createViewerDeformationSceneOwner>;
  readonly sceneOwner: ReturnType<typeof createViewerActiveSceneOwner>;
  readonly clusterOwner: ReturnType<typeof createViewerClusterSceneOwner>;
  readonly isCurrent: () => boolean;
  /** Only release the published scene if it is still the specified draw snapshot. */
  readonly discardPublishedDraw: (drawItems: ViewerPreparedDrawItem[]) => void;
  readonly applyFeaturesAndPicker: (warning: string | undefined, drawItems: ViewerPreparedDrawItem[]) => void;
  readonly afterClusterActivation: (activation: ReturnType<ReturnType<typeof createViewerClusterSceneOwner>['install']>) => void;
}

/** Commit staged resources in draw/feature/cluster order; no asynchronous work occurs here. */
export function commitViewerSceneBuild(options: ViewerSceneBuildCommitOptions) {
  const { transaction, request, deformation, drawOwner, deformationOwner, sceneOwner, clusterOwner } = options;
  const { imported, sceneLoad, fileBytes } = request;
  let publishedDraws: ViewerPreparedDrawItem[] | undefined;
  if (!options.isCurrent()) { transaction.rollback(); return { state: 'stale' as const }; }
  try {
    const drawItems = [...transaction.drawItems];
    const instances = [...transaction.instances];
    const textures = [...transaction.textures];
    const morph = prepareViewerSceneMorphAutoFit({
      drawItems, morphPlanEntries: deformation.morphPlanEntries, bounds: sceneLoad.bounds,
      sceneHasMorphTargets: imported.sceneHasMorphTargets, sceneHasSkins: imported.sceneHasSkins,
    });
    const resources = transaction.transferDrawOwnership();
    drawOwner.install(drawItems, textures, instances);
    publishedDraws = drawItems;
    deformationOwner.installTransferred({
      resources, fileBytes, drawItems, skinBudget: deformation.skinBudget,
      morphAutoFit: morph.adapter, morphDuration: deformation.morphAnimationDuration,
    });
    sceneOwner.activateFeatures({
      materials: imported.lodDescriptors, hasAnimation: imported.parsed.animations.length > 0 || deformationOwner.state.activeMorphHasAnimation,
      hasSkin: imported.sceneHasSkins, hasMorphTargets: imported.sceneHasMorphTargets,
      hasUnlitMaterials: [...sceneLoad.usedPrimitives].some(primitive => primitive.materialIndex !== undefined &&
        imported.unlitDescriptors?.materials[primitive.materialIndex] !== null && imported.unlitDescriptors?.materials[primitive.materialIndex] !== undefined),
      hasPbrUv1: sceneLoad.sceneHasPbrUv1, hasNormalOcclusionUv: sceneLoad.sceneHasNormalOcclusionUv,
    });
    options.applyFeaturesAndPicker(morph.warning, drawItems);
    if (!options.isCurrent()) {
      transaction.rollback();
      options.discardPublishedDraw(drawItems);
      return { state: 'stale' as const };
    }
    const clusters = transaction.transferClusterOwnership();
    let activation: ReturnType<ReturnType<typeof createViewerClusterSceneOwner>['install']>;
    try {
      activation = clusterOwner.install({ cluster: clusters.cluster, compact: clusters.compact,
        clusterFailureReason: transaction.clusterFailureReason, compactFailureReason: transaction.compactFailureReason });
    } catch (error) {
      try { releaseViewerClusterState(clusters.cluster); } catch { /* Continue independent cleanup. */ }
      try { releaseViewerWorkgroupCompactState(clusters.compact); } catch { /* Preserve activation error. */ }
      throw error;
    }
    options.afterClusterActivation(activation);
    if (!options.isCurrent()) {
      options.discardPublishedDraw(drawItems);
      return { state: 'stale' as const };
    }
    return { state: 'ready' as const, morphAutoFitWarning: morph.warning };
  } catch (error) {
    transaction.rollback();
    if (!options.isCurrent() && publishedDraws) options.discardPublishedDraw(publishedDraws);
    throw error;
  }
}

export function createViewerSceneBuildTransaction(
  options: ViewerSceneBuildTransactionOptions,
  factories: ViewerSceneBuildTransactionFactories = {
    createGpu: createViewerSceneGpuStage, createTextures: createViewerSceneTextureStage,
    createMaterials: createViewerSceneMaterialStage, createDraws: createViewerSceneDrawStage,
    createClusters: createViewerClusterStage<ViewerPreparedDrawItem>,
  },
) {
  let state: 'new' | 'preparing' | 'ready' | 'draw-transferred' | 'transferred' | 'rolled-back' = 'new';
  let pending: Promise<void> | undefined;
  let gpu: ReturnType<typeof createViewerSceneGpuStage> | undefined;
  let textures: ReturnType<typeof createViewerSceneTextureStage> | undefined;
  let materials: ReturnType<typeof createViewerSceneMaterialStage> | undefined;
  let draws: ReturnType<typeof createViewerSceneDrawStage> | undefined;
  let clusters: ReturnType<typeof createViewerClusterStage<ViewerPreparedDrawItem>> | undefined;
  let whiteFallback: TerraTexture | undefined;
  const drawItems: ViewerPreparedDrawItem[] = [];
  const instances: ViewerSceneInstanceResource[] = [];
  const isCurrent = () => state === 'preparing' && options.isCurrentRequest();
  const assertCurrent = () => { if (!isCurrent()) throw new Error('Viewer scene build was cancelled or closed.'); };
  const rollback = () => {
    if (state === 'transferred' || state === 'rolled-back') return;
    const drawTransferred = state === 'draw-transferred';
    state = 'rolled-back';
    try { clusters?.rollback(); } catch { /* Continue independent cleanup. */ }
    if (!drawTransferred) {
      try { draws?.rollback(); } catch { /* Continue independent cleanup. */ }
      try { materials?.rollback(); } catch { /* Continue independent cleanup. */ }
      try { gpu?.rollback(); } catch { /* Continue independent cleanup. */ }
      for (const texture of textures?.textures ?? []) {
        try { texture.destroy(); } catch { /* Continue independent cleanup. */ }
      }
    }
  };
  const prepare = (): Promise<void> => {
    if (pending || state !== 'new') throw new Error('Viewer scene build has already started.');
    state = 'preparing';
    pending = (async () => {
      const { device, imported, sceneLoad, deformation } = options;
      let unlock: (() => void) | undefined;
      let validationScopeOpen = false, outOfMemoryScopeOpen = false;
      try {
        unlock = await options.acquireDeviceBuildQueue(device);
        assertCurrent();
        gpu = factories.createGpu({ device, modelLayout: options.modelLayout, isCurrentRequest: isCurrent });
        textures = factories.createTextures({ device, getResolvedTextures: options.getResolvedTextures, isCurrentRequest: isCurrent });
        await options.ensureUnlitPipelines();
        assertCurrent();
        device.pushErrorScope('out-of-memory'); outOfMemoryScopeOpen = true;
        device.pushErrorScope('validation'); validationScopeOpen = true;
        const fallbackTextures = textures.initializeFallbacks();
        whiteFallback = fallbackTextures.white;
        materials = factories.createMaterials({
          device, materials: imported.parsed.materials, textureDescriptors: imported.textureDescriptors,
          getTexture: textures.getTexture, fallbackTexture: fallbackTextures.white,
          fallbackNormalTexture: fallbackTextures.normal,
          baseColorUvTransforms: sceneLoad.baseColorUvTransforms, pbrTextureUvTransforms: sceneLoad.pbrTextureUvTransforms,
          pbrUv1Materials: sceneLoad.pbrTextureUv1Preparation?.materials,
          normalOcclusionMaterials: sceneLoad.normalOcclusionUvPreparation,
          defaultEmissiveStrength: imported.emissiveStrengthDescriptors.defaultMaterial.emissiveStrength,
          emissiveStrengthF32: imported.emissiveStrengthF32, unlitDescriptors: imported.unlitDescriptors,
          materialLayout: options.materialLayout, normalOcclusionMaterialLayout: options.normalOcclusionMaterialLayout,
          trackBuffer: gpu.trackBuffer, isCurrentRequest: isCurrent,
        });
        const geometries = gpu.prepareGeometry(sceneLoad.usedPrimitives, options.generatedTangentsByPrimitive,
          sceneLoad.pbrTextureUv1Preparation?.streams, sceneLoad.normalOcclusionUv1Preparation?.streams);
        draws = factories.createDraws({ device, fileBytes: options.fileBytes, morphSkinPlanEntry: deformation.morphSkinPlanEntry,
          morphPlanEntries: deformation.morphPlanEntries, morphWeightChannels: deformation.morphWeightChannels,
          isCurrentRequest: isCurrent });
        const skinnedByNode = new Map(imported.skinnedScene?.meshInstances.map(instance => [instance.nodeIndex, instance] as const) ?? []);
        for (const transform of sceneLoad.prepared.transforms) {
          assertCurrent();
          const skinnedInstance = skinnedByNode.get(transform.nodeIndex);
          const instance = gpu.prepareInstance(transform, skinnedInstance);
          instances.push(instance);
          for (const primitive of sceneLoad.primitivesByMesh.get(transform.meshIndex) ?? []) {
            const material = await materials.getMaterial(primitive);
            assertCurrent();
            const geometry = geometries.get(primitive);
            if (!geometry) throw new Error('Viewer scene geometry is missing for a selected primitive.');
            drawItems.push(await draws.prepareDraw({ transform, instance, primitive, material, geometry,
              skinnedInstance, skinnedSource: imported.skinnedPrimitiveByStatic.get(primitive),
              pntPrepared: imported.skinnedPntPreparedByStatic.get(primitive) }));
          }
        }
        clusters = factories.createClusters({
          device, parsed: imported.parsed, usedPrimitives: sceneLoad.usedPrimitives, drawItems,
          instanceCount: instances.length, hasSkin: imported.skinnedScene !== undefined,
          sceneHasMorphTargets: imported.sceneHasMorphTargets, sceneHasPbrUv1: sceneLoad.sceneHasPbrUv1,
          sceneHasNormalOcclusionUv: sceneLoad.sceneHasNormalOcclusionUv,
          getFrustumPlanes: options.getFrustumPlanes, isCurrentRequest: isCurrent,
        });
        await clusters.prepare();
        assertCurrent();
        validationScopeOpen = false;
        const validationError = await device.popErrorScope();
        outOfMemoryScopeOpen = false;
        const outOfMemoryError = await device.popErrorScope();
        if (outOfMemoryError) throw new Error(`WebGPU ran out of memory while building GLB resources: ${outOfMemoryError.message}`);
        if (validationError) throw new Error(`WebGPU rejected GLB resources: ${validationError.message}`);
        assertCurrent();
        state = 'ready';
      } catch (error) {
        if (validationScopeOpen) { validationScopeOpen = false; try { await device.popErrorScope(); } catch { /* Preserve failure. */ } }
        if (outOfMemoryScopeOpen) { outOfMemoryScopeOpen = false; try { await device.popErrorScope(); } catch { /* Preserve failure. */ } }
        rollback();
        throw error;
      } finally { unlock?.(); }
    })();
    return pending;
  };
  return {
    prepare,
    rollback,
    get state() { return state; },
    get drawItems() { return drawItems as readonly ViewerPreparedDrawItem[]; },
    get instances() { return instances as readonly ViewerSceneInstanceResource[]; },
    get textures() { return textures?.textures ?? new Set<TerraTexture>(); },
    get maskTextureBindings() { return textures?.maskTextures ?? new Map<number, TerraTexture>(); },
    get whiteFallback() { return whiteFallback; },
    get clusterFailureReason() { return clusters?.clusterFailureReason ?? ''; },
    get compactFailureReason() { return clusters?.compactFailureReason ?? ''; },
    /** Transfers scene draws, textures and deformation; caller owns them immediately. */
    transferDrawOwnership() {
      if (state !== 'ready' || !options.isCurrentRequest() || !gpu || !materials || !draws) {
        rollback();
        throw new Error('Viewer scene build is no longer current or ready.');
      }
      gpu.transferOwnership();
      materials.transferOwnership();
      const deformationResources = draws.transferOwnership();
      state = 'draw-transferred';
      return deformationResources;
    },
    /** Transfers cluster/compact resources after caller has installed the scene draws. */
    transferClusterOwnership() {
      if (state !== 'draw-transferred' || !options.isCurrentRequest() || !clusters) {
        rollback();
        throw new Error('Viewer scene cluster build is no longer current or ready.');
      }
      const clusterResources = clusters.transferOwnership();
      state = 'transferred';
      return clusterResources;
    },
  };
}
