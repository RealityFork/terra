import type { ImportedGltfScene } from '../../gltf/gltf-scene.ts';
import type { TerraPunctualLightViewerIntegration, TerraPunctualViewerFrame } from '../../gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import type { TerraPunctualShadowSceneAdapter, TerraPunctualShadowSceneFrame } from '../../gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';
import type { TerraPunctualShadowViewerPlan } from '../../gltf/lighting/gltf-punctual-shadow-viewer-planner.ts';
import type { TerraPunctualShadowViewerPipelines, TerraPunctualShadowViewerPipeline } from '../../gltf/lighting/gltf-punctual-shadow-viewer-renderer.ts';

export interface ViewerPunctualSceneState {
  activePunctualLightIntegration: TerraPunctualLightViewerIntegration | undefined;
  activePunctualViewerScene: ImportedGltfScene | undefined;
  activePunctualNodeCount: number;
  activePunctualRendererMirrored: boolean;
  activePunctualFrame: TerraPunctualViewerFrame | undefined;
  activePunctualShadowAdapter: TerraPunctualShadowSceneAdapter | undefined;
  activePunctualShadowPipelines: TerraPunctualShadowViewerPipelines | undefined;
  activePunctualShadowFrame: TerraPunctualShadowSceneFrame | undefined;
  activePunctualShadowPlan: TerraPunctualShadowViewerPlan | undefined;
  activePunctualShadowPipeline: TerraPunctualShadowViewerPipeline | undefined;
  activePunctualShadowSceneGroup: GPUBindGroup | undefined;
  activePunctualShadowReceiverGroup: GPUBindGroup | undefined;
  punctualShadowSceneGeneration: number;
  punctualShadowRetirement: Promise<unknown>;
}

export interface ViewerPunctualSceneOwnerContext {
  invalidateShadow(): void;
  resetShadow(): Promise<unknown>;
  lightToggle: HTMLInputElement;
  lightStatus: HTMLElement;
  shadowToggle: HTMLInputElement;
  shadowSource: HTMLSelectElement;
  shadowStatus: HTMLElement;
}

/** Owns scene-bound punctual resources; callbacks may refer to a later-created controller. */
export function createViewerPunctualSceneOwner(context: ViewerPunctualSceneOwnerContext) {
  const state: ViewerPunctualSceneState = {
    activePunctualLightIntegration: undefined, activePunctualViewerScene: undefined,
    activePunctualNodeCount: 0, activePunctualRendererMirrored: false, activePunctualFrame: undefined,
    activePunctualShadowAdapter: undefined, activePunctualShadowPipelines: undefined,
    activePunctualShadowFrame: undefined, activePunctualShadowPlan: undefined,
    activePunctualShadowPipeline: undefined, activePunctualShadowSceneGroup: undefined,
    activePunctualShadowReceiverGroup: undefined, punctualShadowSceneGeneration: 0,
    punctualShadowRetirement: Promise.resolve(),
  };
  function install(input: {
    integration: TerraPunctualLightViewerIntegration; scene: ImportedGltfScene; nodeCount: number; mirrored: boolean;
    shadowAdapter?: TerraPunctualShadowSceneAdapter; shadowPipelines?: TerraPunctualShadowViewerPipelines;
  }): void {
    state.activePunctualLightIntegration = input.integration;
    state.activePunctualViewerScene = input.scene;
    state.activePunctualNodeCount = input.nodeCount;
    state.activePunctualRendererMirrored = input.mirrored;
    state.punctualShadowSceneGeneration = state.punctualShadowSceneGeneration === 0xffff_ffff ? 1 : state.punctualShadowSceneGeneration + 1;
    state.activePunctualShadowAdapter = input.shadowAdapter;
    state.activePunctualShadowPipelines = input.shadowPipelines;
  }
  function releaseShadow(status = 'Unavailable · load a supported OPAQUE punctual-light scene.'): void {
    context.invalidateShadow();
    const adapter = state.activePunctualShadowAdapter;
    const pipelines = state.activePunctualShadowPipelines;
    state.activePunctualShadowAdapter = undefined;
    state.activePunctualShadowPipelines = undefined;
    const retirement = context.resetShadow();
    state.punctualShadowRetirement = Promise.allSettled([state.punctualShadowRetirement, retirement]).then(async () => {
      try { pipelines?.dispose(); } catch { /* Continue adapter cleanup. */ }
      try { await adapter?.dispose(); } catch { /* Best effort on device loss. */ }
    });
    context.shadowToggle.checked = false;
    context.shadowToggle.disabled = true;
    context.shadowSource.disabled = true;
    const option = context.shadowSource.ownerDocument.createElement('option');
    option.textContent = 'No point or spot source';
    option.value = '';
    context.shadowSource.replaceChildren(option);
    context.shadowStatus.textContent = status;
  }
  function release(status = 'Disabled · load a GLB containing KHR_lights_punctual.'): void {
    releaseShadow();
    const previous = state.activePunctualLightIntegration;
    state.activePunctualLightIntegration = undefined;
    state.activePunctualViewerScene = undefined;
    state.activePunctualNodeCount = 0;
    state.activePunctualFrame = undefined;
    state.activePunctualRendererMirrored = false;
    if (previous) void previous.dispose().catch(() => {});
    context.lightToggle.checked = false;
    context.lightToggle.disabled = true;
    context.lightStatus.textContent = status;
  }
  return { state, install, releaseShadow, release };
}
