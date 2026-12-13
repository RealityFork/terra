import type { GltfGpuMorphFailClosedInstance } from '../../gltf/animation/gltf-morph-fail-closed.ts';
import type { createViewerMorphAutoFitSceneAdapter } from './viewer-deformation-auto-fit-adapter.ts';
import type { GltfIndirectSkinningDeformer } from '../../gltf/animation/gltf-skinning-indirect.ts';
import type { GltfGpuSkinningPntInstance } from '../../gltf/animation/gltf-skinning-pnt.ts';
import type { GltfGpuMorphSkinPntInstance } from '../../gltf/animation/gltf-morph-skin-pnt.ts';
import type { GltfMorphSkinPntSceneController } from '../../gltf/animation/gltf-morph-skin-pnt-animation.ts';
import type { GltfMorphSkinPntCrossfadeController } from '../../gltf/animation/gltf-morph-skin-pnt-crossfade.ts';
import type { GltfMorphSkinPntViewerScenePlan } from '../../gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import type { GltfMorphSkinDirectionalShadowPlan } from '../../gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import type { GltfMaterialCsmPlan } from '../../gltf/lighting/gltf-material-csm-plan.ts';
import type { estimateViewerSkinningSceneBudget } from './viewer-skinning-budget.ts';
import type { ViewerSceneInstanceResource } from '../viewer-scene-gpu-stage.ts';
import type { ViewerPreparedDrawItem, createViewerSceneDrawStage } from '../viewer-scene-draw-stage.ts';
import { prepareViewerSceneMorphCrossfade } from '../viewer-scene-runtime-preparation.ts';

export interface ViewerDeformationSceneState {
  activeSkinningDeformers: GltfIndirectSkinningDeformer[];
  activeSkinningPntDeformers: GltfGpuSkinningPntInstance[];
  activeMorphSkinPntInstances: GltfGpuMorphSkinPntInstance[];
  activeMorphSkinPntControllers: GltfMorphSkinPntSceneController[];
  activeMorphSkinPntCrossfadeControllers: GltfMorphSkinPntCrossfadeController[];
  activeMorphSkinPntCsmScenePlan: GltfMorphSkinPntViewerScenePlan | undefined;
  activeMorphSkinPntCsmDirectionalPlan: GltfMorphSkinDirectionalShadowPlan | undefined;
  activeMorphSkinPntCsmMaterialPlan: GltfMaterialCsmPlan | undefined;
  activeMorphSkinCrossfadeClipIndices: readonly number[];
  morphSkinCrossfadeEnabled: boolean;
  morphSkinCrossfadeTargetIndex: number;
  activeSkinningBudget: ReturnType<typeof estimateViewerSkinningSceneBudget> | undefined;
  activeMorphDeformers: GltfGpuMorphFailClosedInstance[];
  activeMorphAutoFit: ReturnType<typeof createViewerMorphAutoFitSceneAdapter> | undefined;
  activeMorphAnimationDuration: number | undefined;
  activeMorphHasAnimation: boolean;
}

export interface ViewerDeformationSceneOwnerContext {
  getInstances(): readonly ViewerSceneInstanceResource[];
  crossfadeToggle: HTMLInputElement | null;
  crossfadeClip: HTMLSelectElement | null;
  crossfadeStatus: HTMLElement | null;
}

/** Owns active per-scene deformation resources and their cleanup state. */
export function createViewerDeformationSceneOwner(context: ViewerDeformationSceneOwnerContext) {
  const state: ViewerDeformationSceneState = {
    activeSkinningDeformers: [], activeSkinningPntDeformers: [], activeMorphSkinPntInstances: [],
    activeMorphSkinPntControllers: [], activeMorphSkinPntCrossfadeControllers: [],
    activeMorphSkinPntCsmScenePlan: undefined, activeMorphSkinPntCsmDirectionalPlan: undefined,
    activeMorphSkinPntCsmMaterialPlan: undefined, activeMorphSkinCrossfadeClipIndices: [],
    morphSkinCrossfadeEnabled: false, morphSkinCrossfadeTargetIndex: 0, activeSkinningBudget: undefined,
    activeMorphDeformers: [], activeMorphAutoFit: undefined, activeMorphAnimationDuration: undefined,
    activeMorphHasAnimation: false,
  };
  /** Adopt all transferred resources before any fallible crossfade UI work. */
  function installTransferred(input: {
    resources: ReturnType<ReturnType<typeof createViewerSceneDrawStage>['transferOwnership']>;
    fileBytes: ArrayBuffer;
    drawItems: readonly ViewerPreparedDrawItem[];
    skinBudget: ViewerDeformationSceneState['activeSkinningBudget'];
    morphAutoFit: ViewerDeformationSceneState['activeMorphAutoFit'];
    morphDuration: number | undefined;
  }): void {
    const r = input.resources;
    state.activeSkinningDeformers = r.skinningDeformers;
    state.activeSkinningPntDeformers = r.skinningPntDeformers;
    state.activeMorphSkinPntInstances = r.morphSkinPntInstances;
    state.activeMorphSkinPntControllers = r.morphSkinPntControllers;
    state.activeMorphSkinPntCrossfadeControllers = r.morphSkinPntCrossfadeControllers;
    state.activeMorphDeformers = r.morphDeformers;
    state.activeMorphSkinCrossfadeClipIndices = [];
    state.morphSkinCrossfadeEnabled = false;
    state.morphSkinCrossfadeTargetIndex = 0;
    state.activeSkinningBudget = input.skinBudget;
    state.activeMorphAutoFit = input.morphAutoFit;
    state.activeMorphAnimationDuration = input.morphDuration;
    state.activeMorphHasAnimation = input.morphDuration !== undefined;
    const { crossfadeToggle, crossfadeClip, crossfadeStatus } = context;
    if (r.morphSkinPntCrossfadeControllers.length && crossfadeToggle && crossfadeClip && crossfadeStatus) {
      const crossfade = prepareViewerSceneMorphCrossfade({
        fileBytes: input.fileBytes, drawItems: input.drawItems, controllers: r.morphSkinPntCrossfadeControllers,
      });
      state.activeMorphSkinCrossfadeClipIndices = crossfade.clipIndices;
      crossfadeToggle.disabled = crossfade.disabled;
      crossfadeToggle.checked = false;
      crossfadeClip.disabled = true;
      crossfadeClip.replaceChildren();
      for (const index of crossfade.clipIndices) {
        const option = crossfadeClip.ownerDocument.createElement('option');
        option.value = String(index);
        option.textContent = `Clip ${index + 1}`;
        crossfadeClip.append(option);
      }
      crossfadeStatus.textContent = crossfade.status;
    }
  }
  function releaseSkinning(): void {
    const deformers = state.activeSkinningDeformers;
    const pntDeformers = state.activeSkinningPntDeformers;
    const instances = state.activeMorphSkinPntInstances;
    const controllers = state.activeMorphSkinPntControllers;
    const crossfadeControllers = state.activeMorphSkinPntCrossfadeControllers;
    state.activeSkinningDeformers = [];
    state.activeSkinningPntDeformers = [];
    state.activeMorphSkinPntInstances = [];
    state.activeMorphSkinPntControllers = [];
    state.activeMorphSkinPntCrossfadeControllers = [];
    state.activeMorphSkinPntCsmScenePlan = undefined;
    state.activeMorphSkinPntCsmDirectionalPlan = undefined;
    state.activeMorphSkinPntCsmMaterialPlan = undefined;
    state.activeMorphSkinCrossfadeClipIndices = [];
    state.morphSkinCrossfadeEnabled = false;
    state.morphSkinCrossfadeTargetIndex = 0;
    if (context.crossfadeToggle) { context.crossfadeToggle.checked = false; context.crossfadeToggle.disabled = true; }
    if (context.crossfadeClip) {
      try { context.crossfadeClip.replaceChildren(); } catch { /* Continue releasing transferred GPU resources. */ }
      context.crossfadeClip.disabled = true;
    }
    if (context.crossfadeStatus) context.crossfadeStatus.textContent = 'Unavailable · load a compatible combined morph+skin scene with multiple clips.';
    state.activeSkinningBudget = undefined;
    for (const item of deformers) item.dispose();
    for (const item of pntDeformers) item.dispose();
    for (const item of instances) item.dispose();
    for (const item of controllers) item.dispose();
    for (const item of crossfadeControllers) item.dispose();
    for (const instance of context.getInstances()) instance.skinPose = undefined;
  }
  function releaseMorphing(): void {
    const deformers = state.activeMorphDeformers;
    state.activeMorphDeformers = [];
    state.activeMorphAutoFit = undefined;
    for (const deformer of deformers) deformer.dispose();
    state.activeMorphAnimationDuration = undefined;
    state.activeMorphHasAnimation = false;
  }
  return { state, installTransferred, releaseSkinning, releaseMorphing };
}
