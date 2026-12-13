import { createViewerHiZGltfClusterAdapter, type ViewerHiZGltfClusterAdapter } from './geometry/viewer-hiz-gltf-cluster-adapter.ts';
import type { ViewerClusterRenderState, ViewerWorkgroupCompactRenderState } from './geometry/viewer-cluster-stage.ts';
import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { Bounds } from './viewer-scene-geometry.ts';
import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import { formatAvailableDrawModes } from '../gpu/draw-mode-availability.ts';
import type { GltfMaterialDescriptors } from '../gltf/materials/gltf-materials.ts';

export interface ViewerActiveSceneState {
  activeLodMaterialDescriptors: GltfMaterialDescriptors | undefined;
  activeSceneHasAnimation: boolean;
  activeSceneHasSkin: boolean;
  activeSceneHasMorphTargets: boolean;
  activeSceneHasUnlitMaterials: boolean;
  activeSceneHasPbrUv1: boolean;
  activeSceneHasNormalOcclusionUv: boolean;
  modelBounds: Bounds | undefined;
  visibleInstanceCount: number;
  skippedSingularInstanceCount: number;
}

/** Owns the feature gates and visibility metadata of the currently committed scene. */
export function createViewerActiveSceneOwner() {
  const state: ViewerActiveSceneState = {
    activeLodMaterialDescriptors: undefined, activeSceneHasAnimation: false, activeSceneHasSkin: false,
    activeSceneHasMorphTargets: false, activeSceneHasUnlitMaterials: false, activeSceneHasPbrUv1: false,
    activeSceneHasNormalOcclusionUv: false, modelBounds: undefined, visibleInstanceCount: 0,
    skippedSingularInstanceCount: 0,
  };
  return {
    state,
    activateFeatures(input: {
      materials: GltfMaterialDescriptors; hasAnimation: boolean; hasSkin: boolean; hasMorphTargets: boolean;
      hasUnlitMaterials: boolean; hasPbrUv1: boolean; hasNormalOcclusionUv: boolean;
    }): void {
      state.activeLodMaterialDescriptors = input.materials;
      state.activeSceneHasAnimation = input.hasAnimation;
      state.activeSceneHasSkin = input.hasSkin;
      state.activeSceneHasMorphTargets = input.hasMorphTargets;
      state.activeSceneHasUnlitMaterials = input.hasUnlitMaterials;
      state.activeSceneHasPbrUv1 = input.hasPbrUv1;
      state.activeSceneHasNormalOcclusionUv = input.hasNormalOcclusionUv;
    },
    activateBounds(bounds: Bounds): void { state.modelBounds = bounds; },
    updateVisibility(instances: readonly { visible: boolean }[]): void {
      state.visibleInstanceCount = instances.filter(instance => instance.visible).length;
      state.skippedSingularInstanceCount = instances.length - state.visibleInstanceCount;
    },
    clearFeatures(): void {
      state.activeLodMaterialDescriptors = undefined;
      state.activeSceneHasAnimation = false; state.activeSceneHasSkin = false; state.activeSceneHasMorphTargets = false;
      state.activeSceneHasUnlitMaterials = false; state.activeSceneHasPbrUv1 = false; state.activeSceneHasNormalOcclusionUv = false;
    },
    clearBounds(): void { state.modelBounds = undefined; },
    clearCounts(): void { state.visibleInstanceCount = 0; state.skippedSingularInstanceCount = 0; },
  };
}

export function prepareViewerSceneClusterActivation(input: {
  readonly cluster?: ViewerClusterRenderState<ViewerPreparedDrawItem>;
  readonly compact?: ViewerWorkgroupCompactRenderState<ViewerPreparedDrawItem>;
  readonly clusterFailureReason: string;
  readonly compactFailureReason: string;
}): {
  readonly adapter?: ViewerHiZGltfClusterAdapter;
  readonly indexBuffers?: Map<number, GPUBuffer>;
  readonly sceneIdentity?: ViewerClusterRenderState<ViewerPreparedDrawItem>['prepared'];
  readonly hiz?: { readonly disabled: boolean; readonly clearChecked: boolean; readonly status: string };
  readonly clusterUnavailableReason: string;
  readonly compactUnavailableReason: string;
} {
  let adapter: ViewerHiZGltfClusterAdapter | undefined;
  let indexBuffers: Map<number, GPUBuffer> | undefined;
  let hiz: { disabled: boolean; clearChecked: boolean; status: string } | undefined;
  if (input.cluster) {
    try {
      adapter = createViewerHiZGltfClusterAdapter(input.cluster.prepared);
      indexBuffers = new Map();
      input.cluster.prepared.primitives.forEach((primitive, index) => {
        const buffer = input.cluster!.indexBuffers[index];
        if (buffer) indexBuffers!.set(primitive.sourcePrimitiveIndex, buffer);
      });
      hiz = { disabled: false, clearChecked: false,
        status: 'Ready · static OPAQUE Direct scenes only; current depth is rebuilt per frame.' };
    } catch (error) {
      adapter = undefined;
      indexBuffers = undefined;
      hiz = { disabled: true, clearChecked: true,
        status: 'Unavailable · ' + (error instanceof Error ? error.message : String(error)) };
    }
  }
  return { adapter, indexBuffers, sceneIdentity: input.cluster?.prepared, hiz,
    clusterUnavailableReason: input.cluster ? '' :
      `Direct rendering retained. Cluster culling unavailable: ${input.clusterFailureReason || 'unknown preparation failure'}`,
    compactUnavailableReason: input.compact ? '' :
      `Direct/Cluster modes retained. Workgroup compaction unavailable: ${input.compactFailureReason || 'unknown eligibility failure'}` };
}

export interface ViewerSceneLoadReportInput {
  readonly fileName: string;
  readonly primitives: ReadonlySet<StaticPrimitive>;
  readonly materialCount: number;
  readonly animationCount: number;
  readonly instanceCount: number;
  readonly visibleInstanceCount: number;
  readonly skippedSingularInstanceCount: number;
  readonly transparentDrawCount: number;
  readonly transparencyLimitations: string;
  readonly generatedTangentPrimitiveCount: number;
  readonly sceneHasSkins: boolean;
  readonly sceneHasMorphTargets: boolean;
  readonly activeMorphHasAnimation: boolean;
  readonly hasClip: boolean;
  readonly skinningPnCount: number;
  readonly skinningPntCount: number;
  readonly morphDeformerCount: number;
  readonly skinBudget?: { readonly cpuBytes: number; readonly gpuBytes: number };
  readonly clusterAvailable: boolean;
  readonly compactAdditionalBufferBytes?: number;
  readonly clusterUnavailableReason: string;
  readonly compactUnavailableReason: string;
  readonly bounds: Bounds;
  readonly csmBatch?: { readonly casterCount: number; readonly omittedMaskCount: number; readonly omittedBlendCount: number };
  readonly csmUnavailableReason: string;
}

/** Preserves the viewer's existing detail/status text; performs no UI or GPU operations. */
export function formatViewerSceneLoadReport(input: ViewerSceneLoadReportInput): { readonly details: string; readonly status: string } {
  const transparencyNotice = input.transparentDrawCount > 0 ? ` ${input.transparencyLimitations}` : '';
  const names = [...input.primitives].map(primitive =>
    `mesh ${primitive.meshIndex} / primitive ${primitive.primitiveIndex}${primitive.name ? ` (${primitive.name})` : ''}`);
  const skinningDetails = input.sceneHasSkins && input.skinBudget
    ? `GPU skinning: ${input.skinningPnCount} P/N + ${input.skinningPntCount} P/N/T per-instance primitive deformers; conservative scene estimate ${input.skinBudget.cpuBytes} CPU B / ${input.skinBudget.gpuBytes} GPU B. Caps are per scene, not total tab memory.` : '';
  const morphDetails = input.sceneHasMorphTargets
    ? `GPU morphing: ${input.morphDeformerCount} fail-closed primitive draw; ${input.activeMorphHasAnimation ? 'one weights animation channel' : 'static initial weights'}. One compute/gate/render submission per visible morph primitive; invalid output suppresses that primitive only.` : '';
  const compactAvailable = input.compactAdditionalBufferBytes !== undefined;
  let details = `File: ${input.fileName}\n${skinningDetails ? `${skinningDetails}\n` : ''}${morphDetails ? `${morphDetails}\n` : ''}Mesh instances: ${input.instanceCount}\nSkipped singular instances: ${input.skippedSingularInstanceCount}\nTriangle primitives used: ${input.primitives.size}\nMaterials: ${input.materialCount}\nAnimation clips: ${input.animationCount}\nGenerated tangent primitives: ${input.generatedTangentPrimitiveCount}\nAvailable draw modes: ${formatAvailableDrawModes(input.clusterAvailable, compactAvailable)}\nCluster limitation: CPU submits one drawIndexedIndirect call per cluster.\n${input.clusterAvailable ? 'Cluster culling: prepared' : input.clusterUnavailableReason}\n${compactAvailable ? `Workgroup compact: ready; two GPU compute passes + one CPU-submitted indexed indirect draw; additional GPU buffers ${input.compactAdditionalBufferBytes} B.` : input.compactUnavailableReason}\nAuto-fit bounds: initial pose (orbit/zoom changes view)\nBounds center: ${input.bounds.center.map(value => value.toFixed(3)).join(', ')}\nBounds radius: ${input.bounds.radius.toFixed(3)}\n\n${names.join('\n')}`;
  details += input.csmBatch
    ? `\nCSM preparation: ${input.csmBatch.casterCount} static OPAQUE casters; three 512×512 depth maps (3 MiB estimated). MASK omitted ${input.csmBatch.omittedMaskCount}; BLEND omitted ${input.csmBatch.omittedBlendCount}.`
    : `\nCSM unavailable: ${input.csmUnavailableReason}`;
  if (input.transparentDrawCount > 0) details += `\nTransparent draw items: ${input.transparentDrawCount}\nTransparency limits: ${input.transparencyLimitations}`;
  const tangentNotice = input.generatedTangentPrimitiveCount > 0
    ? ` Experimental generated tangents used on ${input.generatedTangentPrimitiveCount} primitive${input.generatedTangentPrimitiveCount === 1 ? '' : 's'}; this is not MikkTSpace.` : '';
  const skinningNotice = input.sceneHasSkins
    ? ` Experimental GPU skinning is active with ${input.skinningPnCount} P/N and ${input.skinningPntCount} P/N/T per-instance primitive deformers; scene estimate ${input.skinBudget?.cpuBytes ?? 0} CPU B / ${input.skinBudget?.gpuBytes ?? 0} GPU B.` : '';
  let status = input.hasClip
    ? `Rendered ${input.visibleInstanceCount} of ${input.instanceCount} mesh instances using ${input.primitives.size} triangle primitives. Playing clip 0; auto-fit bounds stay at the initial pose while orbit/zoom changes the view.` + tangentNotice + transparencyNotice + skinningNotice
    : input.activeMorphHasAnimation
      ? `Rendered ${input.visibleInstanceCount} mesh instance using ${input.primitives.size} fail-closed morph primitive. Playing morph weights; the camera fit uses the initial source pose.`
      : `Rendered ${input.visibleInstanceCount} mesh instance${input.visibleInstanceCount === 1 ? '' : 's'} using ${input.primitives.size} triangle primitive${input.primitives.size === 1 ? '' : 's'}.` +
        (input.skippedSingularInstanceCount > 0 ? ` Skipped ${input.skippedSingularInstanceCount} singular instance${input.skippedSingularInstanceCount === 1 ? '' : 's'}.` : '') + tangentNotice + transparencyNotice;
  if (!input.clusterAvailable) status += `\n${input.clusterUnavailableReason}`;
  return { details, status };
}
