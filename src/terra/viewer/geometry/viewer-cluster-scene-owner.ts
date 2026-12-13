import {
  releaseViewerClusterState, releaseViewerWorkgroupCompactState,
  type ViewerClusterRenderState, type ViewerWorkgroupCompactRenderState,
} from './viewer-cluster-stage.ts';
import type { ViewerPreparedDrawItem } from '../viewer-scene-draw-stage.ts';
import type { ViewerHiZGltfClusterAdapter } from './viewer-hiz-gltf-cluster-adapter.ts';
import { prepareViewerSceneClusterActivation } from '../viewer-scene-activation.ts';

type Cluster = ViewerClusterRenderState<ViewerPreparedDrawItem>;
type Compact = ViewerWorkgroupCompactRenderState<ViewerPreparedDrawItem>;
export interface ViewerClusterSceneState {
  activeClusterState: Cluster | undefined;
  activeWorkgroupCompactState: Compact | undefined;
  activeHiZClusterAdapter: ViewerHiZGltfClusterAdapter | undefined;
  activeHiZPackedIndexBuffers: ReadonlyMap<number, GPUBuffer> | undefined;
  activeHiZSceneIdentity: object | undefined;
  clusterUnavailableReason: string;
  workgroupCompactUnavailableReason: string;
  clusterModeEnabled: boolean;
  workgroupCompactModeEnabled: boolean;
}

export interface ViewerDrawModeControls {
  readonly controls: HTMLElement;
  readonly toggle: HTMLButtonElement;
  readonly status: HTMLElement;
  readonly details: HTMLElement;
  read(): { readonly drawCount: number; readonly csmActive: boolean; readonly sceneHasPbrUv1: boolean; readonly sceneHasNormalOcclusionUv: boolean };
  setStatus(message: string, state: 'ready' | 'error'): void;
}

/** Cluster/compact ownership is separate from the Hi-Z controller and its retirement fence. */
export function createViewerClusterSceneOwner() {
  const state: ViewerClusterSceneState = {
    activeClusterState: undefined, activeWorkgroupCompactState: undefined,
    activeHiZClusterAdapter: undefined, activeHiZPackedIndexBuffers: undefined, activeHiZSceneIdentity: undefined,
    clusterUnavailableReason: 'Cluster culling has not been prepared for a scene yet.',
    workgroupCompactUnavailableReason: 'Workgroup compaction is not prepared for a scene yet.',
    clusterModeEnabled: false, workgroupCompactModeEnabled: false,
  };
  function clearHiZ(): void {
    state.activeHiZClusterAdapter = undefined;
    state.activeHiZPackedIndexBuffers = undefined;
    state.activeHiZSceneIdentity = undefined;
  }
  function capture(cluster: Cluster | undefined, compact: Compact | undefined) {
    let released = false;
    return () => {
      if (released) return;
      released = true;
      try { releaseViewerClusterState(cluster); } catch { /* Continue independent cleanup. */ }
      try { releaseViewerWorkgroupCompactState(compact); } catch { /* Continue independent cleanup. */ }
    };
  }
  function afterFence(release: () => void, fence?: Promise<unknown>): Promise<void> {
    if (!fence) { release(); return Promise.resolve(); }
    return fence.then(release, release);
  }
  function detach() {
    const release = capture(state.activeClusterState, state.activeWorkgroupCompactState);
    state.activeClusterState = undefined;
    state.activeWorkgroupCompactState = undefined;
    clearHiZ();
    return release;
  }
  function releaseCluster(fence?: Promise<unknown>): Promise<void> {
    const release = capture(state.activeClusterState, undefined);
    state.activeClusterState = undefined;
    clearHiZ();
    return afterFence(release, fence);
  }
  function releaseCompact(fence?: Promise<unknown>): Promise<void> {
    const release = capture(undefined, state.activeWorkgroupCompactState);
    state.activeWorkgroupCompactState = undefined;
    return afterFence(release, fence);
  }
  function install(input: {
    cluster?: Cluster; compact?: Compact; clusterFailureReason: string; compactFailureReason: string;
  }) {
    const activation = prepareViewerSceneClusterActivation(input);
    state.activeClusterState = input.cluster;
    state.activeWorkgroupCompactState = input.compact;
    state.activeHiZClusterAdapter = activation.adapter;
    state.activeHiZPackedIndexBuffers = activation.indexBuffers;
    state.activeHiZSceneIdentity = activation.sceneIdentity;
    state.clusterUnavailableReason = activation.clusterUnavailableReason;
    state.workgroupCompactUnavailableReason = activation.compactUnavailableReason;
    return activation;
  }
  function resetModes(): void { state.clusterModeEnabled = false; state.workgroupCompactModeEnabled = false; }
  function label(): string {
    return state.workgroupCompactModeEnabled ? 'Workgroup compact' : state.clusterModeEnabled ? 'Cluster culling' : 'Direct';
  }
  function updateControls(ui: ViewerDrawModeControls): void {
    const input = ui.read();
    const accelerated = state.activeClusterState !== undefined || state.activeWorkgroupCompactState !== undefined;
    ui.controls.hidden = input.drawCount === 0 && !accelerated;
    ui.toggle.disabled = !accelerated || input.csmActive || input.sceneHasPbrUv1 || input.sceneHasNormalOcclusionUv;
    ui.toggle.textContent = 'Draw mode: ' + label();
    const clusterMessage = state.activeClusterState
      ? 'Cluster mode culls spheres on the GPU; the CPU submits one drawIndexedIndirect per cluster.'
      : state.clusterUnavailableReason;
    const compactMessage = state.activeWorkgroupCompactState
      ? `Workgroup compact is ready: two GPU compute passes and one CPU-submitted drawIndexedIndirect; additional GPU buffers ${state.activeWorkgroupCompactState.additionalBufferBytes} B.`
      : state.workgroupCompactUnavailableReason;
    ui.status.textContent = `${clusterMessage}\n${compactMessage}`;
    if (ui.details.textContent) {
      const lines = ui.details.textContent.split('\n');
      const index = lines.findIndex(line => line.startsWith('Draw mode:'));
      if (index >= 0) { lines[index] = 'Draw mode: ' + label(); ui.details.textContent = lines.join('\n'); }
    }
  }
  function cycle(ui: ViewerDrawModeControls): void {
    if (!state.activeClusterState && !state.activeWorkgroupCompactState) return;
    if (state.activeClusterState && state.activeWorkgroupCompactState) {
      if (!state.clusterModeEnabled && !state.workgroupCompactModeEnabled) state.clusterModeEnabled = true;
      else if (state.clusterModeEnabled) { state.clusterModeEnabled = false; state.workgroupCompactModeEnabled = true; }
      else resetModes();
    } else if (state.activeWorkgroupCompactState) {
      state.workgroupCompactModeEnabled = !state.workgroupCompactModeEnabled; state.clusterModeEnabled = false;
    } else {
      state.clusterModeEnabled = !state.clusterModeEnabled; state.workgroupCompactModeEnabled = false;
    }
    updateControls(ui);
    ui.setStatus(state.workgroupCompactModeEnabled
      ? 'Workgroup compact enabled. The GPU runs cull/copy and finalize passes; the CPU submits one drawIndexedIndirect call.'
      : state.clusterModeEnabled
        ? 'Cluster culling enabled. The CPU submits one drawIndexedIndirect call per cluster.'
        : 'Direct drawing enabled.', 'ready');
  }
  function bindControls(ui: ViewerDrawModeControls): () => void {
    const handler = () => cycle(ui);
    ui.toggle.addEventListener('click', handler);
    return () => ui.toggle.removeEventListener('click', handler);
  }
  function failCluster(error: unknown, fence: Promise<unknown>): string {
    void releaseCluster(fence);
    state.clusterModeEnabled = false;
    return state.clusterUnavailableReason = 'Cluster culling failed; switched to direct rendering: ' + (error instanceof Error ? error.message : String(error));
  }
  function failCompact(error: unknown, fence: Promise<unknown>): string {
    void releaseCompact(fence);
    state.workgroupCompactModeEnabled = false;
    return state.workgroupCompactUnavailableReason = 'Workgroup compaction failed; direct rendering selected: ' + (error instanceof Error ? error.message : String(error));
  }
  return {
    state, install, clearHiZ, detach, releaseCluster, releaseCompact, resetModes, label, updateControls, cycle, bindControls, failCluster, failCompact,
    retire: (fence?: Promise<unknown>) => afterFence(detach(), fence),
  };
}
