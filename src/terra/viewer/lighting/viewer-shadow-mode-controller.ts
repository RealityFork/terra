import { planGltfMorphSkinPntViewerCsmCascades, type GltfMorphSkinPntViewerCsmCascadeInput } from '../../gltf/animation/gltf-morph-skin-pnt-viewer-csm-cascade-plan.ts';
import { viewerCsmBlockReason, type ViewerCsmEligibilityInput } from './viewer-csm-eligibility.ts';

type MorphInput = GltfMorphSkinPntViewerCsmCascadeInput;
export interface ViewerShadowModeSnapshot {
  readonly csmController?: { readonly config: { readonly cascadeCount: number }; setEnabled(enabled: boolean): void };
  readonly casterBatch?: { readonly omittedMaskCount: number; readonly casterCount: number };
  readonly casterBoundsGeneration: number;
  readonly maskReady: boolean;
  readonly hasMaskDraws: boolean;
  readonly staticPipelinesReady: boolean;
  readonly csmOpaqueReady: boolean;
  readonly csmReceiverReady: boolean;
  readonly morphColorReady: boolean;
  readonly morphDepthReady: boolean;
  readonly morphScenePlan?: MorphInput['scenePlan'];
  readonly morphDirectionalPlan?: MorphInput['directionalShadowPlan'];
  readonly morphMaterialPlan?: MorphInput['materialCsmPlan'];
  readonly splitMode?: { readonly activePattern: string; readonly activeFraction: number };
  readonly cross5Checked: boolean;
  readonly splitChecked: boolean;
  readonly punctualActive: boolean;
  readonly shadowChecked: boolean;
  readonly csmChecked: boolean;
  readonly csmDisabled: boolean;
  readonly sceneAnimated: boolean;
  readonly singularInstances: boolean;
  readonly sceneSkinned: boolean;
  readonly sceneMorphed: boolean;
  readonly sceneUnlit: boolean;
  readonly ssao: boolean;
  readonly specularIbl: boolean;
  readonly cluster: boolean;
  readonly compact: boolean;
  readonly lod: boolean;
  readonly directionalReady: boolean;
  readonly csmUnavailableReason: string;
  readonly directionalUnavailableReason: string;
}
export interface ViewerShadowModeContext {
  read(): ViewerShadowModeSnapshot;
  setCsmActive(value: boolean): void;
  setDirectionalEnabled(value: boolean): void;
  setShadowToggle(disabled: boolean, checked: boolean): void;
  setCsmStatus(text: string): void;
  setShadowStatus(text: string): void;
  boundsDetail(generation: number, eligibility: ViewerCsmEligibilityInput): string;
  updateDrawModeControls(): void;
}

/** Resolves scene gates and publishes the chosen shadow mode synchronously. */
export function createViewerShadowModeController(context: ViewerShadowModeContext) {
  function staticReady(s: ViewerShadowModeSnapshot): boolean {
    return !!s.casterBatch && s.staticPipelinesReady &&
      (s.casterBatch.omittedMaskCount === 0 || (s.maskReady && s.hasMaskDraws));
  }
  function eligibility(): ViewerCsmEligibilityInput {
    const s = context.read();
    return { resourcesReady: !!s.csmController && staticReady(s), shadowsEnabled: s.shadowChecked,
      animated: s.sceneAnimated, hasSingularInstances: s.singularInstances, skinned: s.sceneSkinned,
      morphed: s.sceneMorphed, ssao: s.ssao, specularIbl: s.specularIbl,
      cluster: s.cluster, compact: s.compact, lod: s.lod };
  }
  function morphCascadePlan() {
    const s = context.read();
    if (!s.morphScenePlan || !s.morphDirectionalPlan || !s.morphMaterialPlan) return undefined;
    const cascadeCount = s.csmController?.config.cascadeCount ?? 3;
    const defaultFilterReady = !s.cross5Checked && !s.splitChecked &&
      (!s.splitMode || (s.splitMode.activePattern === 'box9' && s.splitMode.activeFraction === 0));
    const staticCasterReady = staticReady(s);
    return planGltfMorphSkinPntViewerCsmCascades({
      scenePlan: s.morphScenePlan, directionalShadowPlan: s.morphDirectionalPlan, materialCsmPlan: s.morphMaterialPlan,
      cascadeCount,
      gates: { resourcesReady: !!s.csmController && !!s.casterBatch && s.csmReceiverReady && staticCasterReady &&
          s.morphColorReady && s.morphDepthReady && !s.punctualActive,
        shadowsEnabled: s.shadowChecked, csmEnabled: s.csmChecked, hasSingularInstances: s.singularInstances,
        ssao: s.ssao, specularIbl: s.specularIbl, cluster: s.cluster, compact: s.compact, lod: s.lod },
      readiness: { activeCascadeMapCount: s.csmController ? cascadeCount : 0,
        morphDepthCascadePipelineCount: s.morphDepthReady ? cascadeCount : 0, morphColorPipelineReady: s.morphColorReady,
        csmReceiverPipelineReady: s.morphColorReady && defaultFilterReady, staticCasterPathReady: staticCasterReady },
    });
  }
  function blockReason(input = eligibility()): string | undefined {
    const s = context.read();
    if (s.sceneUnlit) return 'CSM is disabled for scenes containing KHR_materials_unlit materials; use direct or single-map shadow rendering.';
    if (s.morphScenePlan) {
      const plan = morphCascadePlan();
      return plan?.enabled ? undefined : plan?.reason ?? 'Morph+skin CSM scene plan is unavailable.';
    }
    const reason = viewerCsmBlockReason(input);
    return input.resourcesReady ? reason : (s.csmUnavailableReason || reason);
  }
  function update(): void {
    const s = context.read();
    const csmReason = s.csmChecked ? blockReason() : undefined;
    let csmActive = !!(s.shadowChecked && s.csmChecked && !csmReason);
    context.setCsmActive(csmActive);
    try { s.csmController?.setEnabled(csmActive); } catch { csmActive = false; context.setCsmActive(false); }
    const directionalEnabled = s.shadowChecked && s.directionalReady && !csmActive;
    context.setDirectionalEnabled(directionalEnabled);
    const anyShadowPath = s.directionalReady || !!(s.casterBatch && s.csmController && s.csmOpaqueReady);
    context.setShadowToggle(!anyShadowPath, anyShadowPath ? s.shadowChecked : false);
    if (s.csmChecked && !csmActive) context.setCsmStatus(csmReason ?? 'Enable the directional-shadow checkbox to use CSM.');
    else if (csmActive && s.casterBatch) {
      const boundsDetail = context.boundsDetail(s.casterBoundsGeneration, eligibility());
      context.setCsmStatus(`Enabled · 3 × 512² cascades; ${s.casterBatch.casterCount} OPAQUE + ${s.hasMaskDraws ? 'alpha-tested MASK' : '0 MASK'} casters. BLEND is omitted.` + boundsDetail);
    } else if (!s.casterBatch && !s.csmDisabled) context.setCsmStatus(s.csmUnavailableReason || 'Load a supported static OPAQUE scene.');
    context.setShadowStatus(!anyShadowPath ? s.directionalUnavailableReason : csmActive
      ? 'Directional source and CSM are enabled; SSAO, deformation and accelerated/LOD draws are gated.'
      : directionalEnabled ? 'Enabled · single directional map. OPAQUE direct light is shadowed; MASK/BLEND remain unshadowed.'
      : 'Disabled · existing punctual direct light. Prepared shadow resources are idle.');
    context.updateDrawModeControls();
  }
  return { eligibility, morphCascadePlan, blockReason, update };
}
