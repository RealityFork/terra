import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';
import type { ViewerCsmController } from './viewer-cascaded-shadow-controller.ts';
import type { TerraViewerCsmSplitBlendLifecycle } from './viewer-csm-split-blend-lifecycle.ts';
import type { TerraViewerCsmSplitBlendPipelineSets } from './viewer-csm-split-blend-mode.ts';

export interface ViewerCsmPipelineSet {
  readonly opaque: GPURenderPipeline;
  readonly mirrored: GPURenderPipeline;
  readonly doubleSided: GPURenderPipeline;
  readonly mirroredDoubleSided: GPURenderPipeline;
}

export function csmPipelineForVariant(set: ViewerCsmPipelineSet, doubleSided: boolean, mirrored: boolean): GPURenderPipeline {
  return doubleSided ? (mirrored ? set.mirroredDoubleSided : set.doubleSided) : (mirrored ? set.mirrored : set.opaque);
}

export interface ViewerCsmSelectionState {
  readonly controller: ViewerCsmController | undefined;
  readonly lifecycle: TerraViewerCsmSplitBlendLifecycle<ViewerCsmPipelineSet> | undefined;
  readonly opaque: GPURenderPipeline | undefined;
  readonly mirrored: GPURenderPipeline | undefined;
  readonly doubleSided: GPURenderPipeline | undefined;
  readonly mirroredDoubleSided: GPURenderPipeline | undefined;
  readonly cross5: ViewerCsmPipelineSet | undefined;
  readonly overlap: Partial<Record<TerraDirectionalShadowPcfPattern, ViewerCsmPipelineSet>>;
  readonly cross5Checked: boolean;
  readonly cross5Disabled: boolean;
  readonly splitChecked: boolean;
  readonly pcfUnavailableReason: string;
  readonly splitUnavailableReason: string;
}

export interface ViewerCsmSelectionContext {
  read(): ViewerCsmSelectionState;
  setChecks(cross5: boolean, split: boolean): void;
  setSplitUnavailableReason(reason: string): void;
  setStatus(text: string): void;
  readonly overlapFraction: number;
}

/** Coordinates UI selection; pipelines and the lifecycle remain borrowed from the viewer. */
export function createViewerCsmSelectionController(context: ViewerCsmSelectionContext) {
  let revision = 0;
  let disposed = false;

  function hardSplitPipelineSet(): ViewerCsmPipelineSet | undefined {
    const s = context.read();
    if (!s.opaque || !s.mirrored || !s.doubleSided || !s.mirroredDoubleSided) return undefined;
    return { opaque: s.opaque, mirrored: s.mirrored, doubleSided: s.doubleSided, mirroredDoubleSided: s.mirroredDoubleSided };
  }
  function pipelineSets(): TerraViewerCsmSplitBlendPipelineSets<ViewerCsmPipelineSet> {
    const s = context.read();
    const hardSplit: Partial<Record<TerraDirectionalShadowPcfPattern, ViewerCsmPipelineSet>> = {};
    const box9 = hardSplitPipelineSet();
    if (box9) hardSplit.box9 = box9;
    if (s.cross5) hardSplit.cross5 = s.cross5;
    return { hardSplit, ...(Object.keys(s.overlap).length ? { overlap: { fraction: context.overlapFraction, byPattern: s.overlap } } : {}) };
  }
  function syncStatus(message?: string): void {
    if (disposed) return;
    const s = context.read();
    let text: string;
    if (message) text = message;
    else if (s.cross5Checked && s.cross5) text = 'Cross5 filter selected · 5 depth comparisons per receiver; box9 remains the rollback baseline.';
    else if (s.pcfUnavailableReason) text = '3×3 box9 baseline selected · cross5 unavailable: ' + s.pcfUnavailableReason;
    else if (s.cross5Disabled) text = '3×3 box9 baseline selected · optional cross5 pipelines are preparing or unavailable.';
    else if (s.splitUnavailableReason) text = 'Hard-split baseline selected · split blending unavailable: ' + s.splitUnavailableReason;
    else if (s.lifecycle?.active.activeFraction) text = 'Experimental split blend active · ' +
      (s.lifecycle.active.activePattern === 'cross5' ? 'cross5' : 'box9') + ' filter, ' +
      Math.round(s.lifecycle.active.activeFraction * 100) + '% receiver overlap; only visibility is blended.';
    else text = (s.lifecycle?.active.activePattern === 'cross5'
      ? 'Cross5 filter selected · 5 depth comparisons per receiver;'
      : '3×3 box9 baseline selected ·') + ' hard cascade split.';
    context.setStatus(text);
  }
  async function requestSelection(): Promise<void> {
    if (disposed) return;
    const s = context.read();
    const { lifecycle, controller } = s;
    if (!lifecycle || !controller) return;
    const current = ++revision;
    const result = await lifecycle.request(s.cross5Checked ? 'cross5' : 'box9',
      s.splitChecked ? context.overlapFraction : 0, pipelineSets(), async activeOverlapFraction => {
        if (disposed || revision !== current || context.read().controller !== controller) return false;
        return controller.reconfigure({ ...controller.config, overlapFraction: activeOverlapFraction });
      });
    const now = context.read();
    if (disposed || revision !== current || lifecycle !== now.lifecycle || controller !== now.controller) return;
    context.setChecks(result.active.activePattern === 'cross5', result.active.activeFraction > 0);
    context.setSplitUnavailableReason(result.status === 'failed' ? result.reason : '');
    syncStatus(result.status === 'failed' ? 'CSM selection retained its prior pipeline/fits: ' + result.reason : undefined);
  }
  function onCross5Change(): void {
    const s = context.read();
    if (s.cross5Checked && !s.cross5) {
      context.setChecks(false, s.splitChecked);
      syncStatus('Cross5 pipelines are unavailable; the box9 hard-split baseline remains selected.');
      return;
    }
    void requestSelection();
  }
  function onSplitChange(): void {
    const s = context.read();
    const pattern = s.cross5Checked ? 'cross5' : 'box9';
    if (s.splitChecked && !s.overlap[pattern]) {
      context.setChecks(s.cross5Checked, false);
      context.setSplitUnavailableReason('No complete overlap pipeline set is available for ' + pattern);
      syncStatus();
      return;
    }
    void requestSelection();
  }
  return {
    hardSplitPipelineSet, pipelineSets, syncStatus, requestSelection, onCross5Change, onSplitChange,
    invalidate() { ++revision; },
    dispose() { disposed = true; ++revision; },
  };
}
