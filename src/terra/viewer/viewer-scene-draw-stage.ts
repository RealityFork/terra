import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { GltfSkinnedMeshInstance, GltfSkinnedPrimitive } from '../gltf/animation/gltf-skinned-scene.ts';
import type { InstanceTransform } from './viewer-scene-geometry.ts';
import type { ViewerSceneGeometryResource, ViewerSceneInstanceResource } from './viewer-scene-gpu-stage.ts';
import type { ViewerSceneMaterialResource } from './materials/viewer-scene-material-stage.ts';
import type { ViewerSkinnedPntNormalMapPreparedPrimitive } from './animation/viewer-skinning-pnt-normal-map-adapter.ts';
import type { PreparedGltfGpuMorphPrimitive } from '../gltf/animation/gltf-morph-gltf-adapter.ts';
import type { PreparedGltfMorphWeightsChannel } from '../gltf/animation/gltf-morph-weights-animation.ts';
import { createGltfIndirectSkinningDeformer, type GltfIndirectSkinningDeformer } from '../gltf/animation/gltf-skinning-indirect.ts';
import { createGltfGpuSkinningPntInstance, type GltfGpuSkinningPntInstance } from '../gltf/animation/gltf-skinning-pnt.ts';
import { createGltfGpuMorphFailClosedInstance, type GltfGpuMorphFailClosedInstance } from '../gltf/animation/gltf-morph-fail-closed.ts';
import { createGltfGpuMorphSkinPntInstance, type GltfGpuMorphSkinPntInstance } from '../gltf/animation/gltf-morph-skin-pnt.ts';
import { createGltfMorphSkinPntSceneController, type GltfMorphSkinPntSceneController } from '../gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { createGltfMorphSkinPntCrossfadeController, type GltfMorphSkinPntCrossfadeController } from '../gltf/animation/gltf-morph-skin-pnt-crossfade.ts';
import type { GltfMorphSkinPntViewerPlanEntry } from '../gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';

export interface ViewerPreparedDrawItem {
  geometry: ViewerSceneGeometryResource;
  material: ViewerSceneMaterialResource;
  instance: ViewerSceneInstanceResource;
  primitive: StaticPrimitive;
  localCenter: readonly [number, number, number];
  skinningDeformer?: GltfIndirectSkinningDeformer;
  skinningPntDeformer?: GltfGpuSkinningPntInstance;
  morphSkinPntInstance?: GltfGpuMorphSkinPntInstance;
  morphSkinPntController?: GltfMorphSkinPntSceneController;
  morphSkinPntCrossfadeController?: GltfMorphSkinPntCrossfadeController;
  morphSkinPntPlan?: GltfMorphSkinPntViewerPlanEntry;
  morphDeformer?: GltfGpuMorphFailClosedInstance;
  morphInitialWeights?: Float32Array;
  morphWeightChannel?: PreparedGltfMorphWeightsChannel;
}
export interface ViewerSceneDrawStageOptions {
  readonly device: GPUDevice;
  readonly fileBytes: ArrayBuffer;
  readonly morphSkinPlanEntry?: GltfMorphSkinPntViewerPlanEntry;
  readonly morphPlanEntries: ReadonlyMap<string, PreparedGltfGpuMorphPrimitive>;
  readonly morphWeightChannels: ReadonlyMap<number, PreparedGltfMorphWeightsChannel>;
  readonly isCurrentRequest: () => boolean;
}
export interface ViewerSceneDrawStageInput {
  readonly transform: InstanceTransform;
  readonly instance: ViewerSceneInstanceResource;
  readonly primitive: StaticPrimitive;
  readonly geometry: ViewerSceneGeometryResource;
  readonly material: ViewerSceneMaterialResource;
  readonly skinnedInstance?: GltfSkinnedMeshInstance;
  readonly skinnedSource?: GltfSkinnedPrimitive;
  readonly pntPrepared?: ViewerSkinnedPntNormalMapPreparedPrimitive;
}
export interface ViewerSceneDrawStageFactories {
  readonly createSkin: typeof createGltfIndirectSkinningDeformer;
  readonly createSkinPnt: typeof createGltfGpuSkinningPntInstance;
  readonly createMorph: typeof createGltfGpuMorphFailClosedInstance;
  readonly createMorphSkin: typeof createGltfGpuMorphSkinPntInstance;
  readonly createController: typeof createGltfMorphSkinPntSceneController;
  readonly createCrossfade: typeof createGltfMorphSkinPntCrossfadeController;
}

function primitiveLocalCenter(primitive: StaticPrimitive): readonly [number, number, number] {
  const positions = primitive.positions;
  if (positions.length < 3 || positions.length % 3 !== 0) {
    throw new Error('Cannot sort transparent primitive without complete POSITION triples.');
  }
  const minimum = [Infinity, Infinity, Infinity], maximum = [-Infinity, -Infinity, -Infinity];
  for (let index = 0; index < positions.length; index += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = positions[index + axis]!;
      if (!Number.isFinite(value)) throw new Error('Cannot sort transparent primitive with non-finite POSITION values.');
      minimum[axis] = Math.min(minimum[axis]!, value);
      maximum[axis] = Math.max(maximum[axis]!, value);
    }
  }
  return [(minimum[0]! + maximum[0]!) * 0.5, (minimum[1]! + maximum[1]!) * 0.5,
    (minimum[2]! + maximum[2]!) * 0.5];
}

/** Owns deformers/controllers until transfer; geometry, materials and poses are borrowed. */
export function createViewerSceneDrawStage(
  options: ViewerSceneDrawStageOptions,
  factories: ViewerSceneDrawStageFactories = {
    createSkin: createGltfIndirectSkinningDeformer,
    createSkinPnt: createGltfGpuSkinningPntInstance,
    createMorph: createGltfGpuMorphFailClosedInstance,
    createMorphSkin: createGltfGpuMorphSkinPntInstance,
    createController: createGltfMorphSkinPntSceneController,
    createCrossfade: createGltfMorphSkinPntCrossfadeController,
  },
) {
  let state: 'staging' | 'transferred' | 'rolled-back' = 'staging';
  const resources = {
    skinningDeformers: [] as GltfIndirectSkinningDeformer[],
    skinningPntDeformers: [] as GltfGpuSkinningPntInstance[],
    morphSkinPntInstances: [] as GltfGpuMorphSkinPntInstance[],
    morphSkinPntControllers: [] as GltfMorphSkinPntSceneController[],
    morphSkinPntCrossfadeControllers: [] as GltfMorphSkinPntCrossfadeController[],
    morphDeformers: [] as GltfGpuMorphFailClosedInstance[],
  };
  const assertCurrent = (): void => {
    if (state !== 'staging' || !options.isCurrentRequest()) throw new Error('Viewer draw stage was cancelled or closed.');
  };
  const own = <T extends { dispose(): void }>(list: T[], resource: T): T => {
    if (state !== 'staging' || !options.isCurrentRequest()) {
      resource.dispose();
      throw new Error('Viewer draw stage was cancelled or closed.');
    }
    list.push(resource);
    return resource;
  };

  async function prepareDraw(input: ViewerSceneDrawStageInput): Promise<ViewerPreparedDrawItem> {
    assertCurrent();
    const { transform, instance, primitive, geometry, material, skinnedSource, skinnedInstance, pntPrepared } = input;
    const { device, morphSkinPlanEntry, fileBytes } = options;
    const skinPose = instance.skinPose;
    let skinningDeformer: GltfIndirectSkinningDeformer | undefined;
    let skinningPntDeformer: GltfGpuSkinningPntInstance | undefined;
    let morphSkinPntInstance: GltfGpuMorphSkinPntInstance | undefined;
    let morphSkinPntController: GltfMorphSkinPntSceneController | undefined;
    let morphSkinPntCrossfadeController: GltfMorphSkinPntCrossfadeController | undefined;
    if (skinnedSource && skinnedInstance && skinPose) {
      const combinedKeyMatches = morphSkinPlanEntry !== undefined &&
        morphSkinPlanEntry.key.meshIndex === primitive.meshIndex &&
        morphSkinPlanEntry.key.primitiveIndex === primitive.primitiveIndex &&
        morphSkinPlanEntry.key.nodeIndex === transform.nodeIndex;
      if (combinedKeyMatches) {
        morphSkinPntController = own(resources.morphSkinPntControllers, factories.createController(fileBytes, morphSkinPlanEntry!.prepared, {
          maxAnimationDecodedBytes: 16 * 1024 * 1024,
        }));
        morphSkinPntController.selectClip(0);
        morphSkinPntCrossfadeController = own(resources.morphSkinPntCrossfadeControllers,
          factories.createCrossfade(new Uint8Array(fileBytes), morphSkinPlanEntry!.prepared, {
            scene: { maxAnimationDecodedBytes: 16 * 1024 * 1024 },
          }));
        morphSkinPntCrossfadeController.selectClip(0, 0);
        morphSkinPntInstance = own(resources.morphSkinPntInstances,
          await factories.createMorphSkin(device, morphSkinPlanEntry!.prepared, { maxInstanceGpuBytes: 64 * 1024 * 1024 }));
      }
    }
    if (skinnedSource && skinnedInstance && skinPose && !morphSkinPntInstance) {
      const maxJointBytes = skinnedInstance.skin.joints.length * 64;
      if (maxJointBytes > device.limits.maxStorageBufferBindingSize) {
        throw new Error(`Skin palette for node ${transform.nodeIndex} exceeds maxStorageBufferBindingSize.`);
      }
      if (pntPrepared) {
        skinningPntDeformer = own(resources.skinningPntDeformers,
          await factories.createSkinPnt(device, { ...pntPrepared.pntSource, jointCount: skinnedInstance.skin.joints.length }, {
            drawArgs: { indexCount: geometry.indexCount },
            maxGpuBufferBytes: 64 * 1024 * 1024,
            maxCpuSnapshotBytes: 16 * 1024 * 1024,
          }));
      } else {
        skinningDeformer = own(resources.skinningDeformers,
          await factories.createSkin(device, {
            positions: skinnedSource.positions, normals: skinnedSource.normals,
            jointIndices0: skinnedSource.jointIndices0, weights0: skinnedSource.weights0,
            indices: skinnedSource.indices, jointCount: skinnedInstance.skin.joints.length,
          }, { maxCpuSnapshotBytes: 16 * 1024 * 1024 }));
        skinningDeformer.updatePose(skinPose.matrices);
      }
    }
    const morphKey = `${primitive.meshIndex}/${primitive.primitiveIndex}/${transform.nodeIndex}`;
    const preparedMorph = options.morphPlanEntries.get(morphKey);
    let morphDeformer: GltfGpuMorphFailClosedInstance | undefined;
    if (preparedMorph) {
      morphDeformer = own(resources.morphDeformers,
        await factories.createMorph(device, preparedMorph.source, {
          drawArgs: { indexCount: geometry.indexCount, firstIndex: 0, baseVertex: 0, firstInstance: 0 },
          maxGpuBufferBytes: 64 * 1024 * 1024,
        }));
    }
    assertCurrent();
    return {
      geometry, material, instance, primitive, localCenter: primitiveLocalCenter(primitive),
      ...(skinningDeformer ? { skinningDeformer } : {}),
      ...(skinningPntDeformer ? { skinningPntDeformer } : {}),
      ...(morphSkinPntInstance && morphSkinPntController && morphSkinPntCrossfadeController && morphSkinPlanEntry ? {
        morphSkinPntInstance, morphSkinPntController, morphSkinPntCrossfadeController, morphSkinPntPlan: morphSkinPlanEntry,
      } : {}),
      ...(morphDeformer ? {
        morphDeformer, morphInitialWeights: preparedMorph!.initialWeights,
        ...(options.morphWeightChannels.get(transform.nodeIndex)
          ? { morphWeightChannel: options.morphWeightChannels.get(transform.nodeIndex)! } : {}),
      } : {}),
    };
  }
  return {
    prepareDraw,
    get state() { return state; },
    transferOwnership() {
      if (state !== 'staging') throw new Error('Viewer draw stage is no longer active.');
      state = 'transferred';
      return resources;
    },
    rollback(): void {
      if (state !== 'staging') return;
      state = 'rolled-back';
      for (const list of Object.values(resources)) {
        for (const resource of list) {
          try { resource.dispose(); } catch { /* Continue releasing other staged deformers. */ }
        }
        list.length = 0;
      }
    },
  };
}
