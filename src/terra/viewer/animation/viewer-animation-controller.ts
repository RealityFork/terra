import type { GltfAnimationClip } from '../../gltf/animation/gltf-animation.ts';
import type { GltfMorphSkinPntSceneController } from '../../gltf/animation/gltf-morph-skin-pnt-animation.ts';
import type { GltfMorphSkinPntCrossfadeController } from '../../gltf/animation/gltf-morph-skin-pnt-crossfade.ts';

export interface ViewerAnimationContext {
  activeMorphSkinPntControllers: GltfMorphSkinPntSceneController[];
  activeMorphSkinPntCrossfadeControllers: GltfMorphSkinPntCrossfadeController[];
  activeMorphSkinCrossfadeClipIndices: readonly number[];
  activeMorphAnimationDuration: number | undefined;
  activeMorphHasAnimation: boolean;
  morphSkinCrossfadeEnabled: boolean;
  morphSkinCrossfadeTargetIndex: number;
  skippedSingularInstanceCount: number;
  visibleInstanceCount: number;
  activeInstances: readonly { visible: boolean }[];
  drawItems: readonly { material: { alphaMode: string }; instance: { visible: boolean }; morphSkinPntInstance?: unknown }[];
  animationControls: HTMLDivElement;
  animationToggle: HTMLButtonElement;
  animationReset: HTMLButtonElement;
  animationStatus: HTMLSpanElement;
  morphSkinCrossfadeToggleElement: HTMLInputElement | null;
  morphSkinCrossfadeClipElement: HTMLSelectElement | null;
  morphSkinCrossfadeStatusElement: HTMLElement | null;
  TRANSPARENCY_LIMITATIONS: string;
  refreshTransforms(): number;
  invalidateViewerPunctualShadowRequest(): void;
  setStatus(message: string, state: 'ready' | 'error'): void;
}

export function createViewerAnimationController(ctx: ViewerAnimationContext) {
const state: { activeClip: GltfAnimationClip | undefined; animationPlaying: boolean; animationElapsedSeconds: number; lastAnimationTimestamp: number | undefined; lastSkippedAnimationCount: number } = {
  activeClip: undefined, animationPlaying: false, animationElapsedSeconds: 0,
  lastAnimationTimestamp: undefined, lastSkippedAnimationCount: -1,
};
function activate(clip: GltfAnimationClip | undefined, hasMorph: boolean): void {
  state.activeClip = clip;
  state.animationPlaying = clip !== undefined || hasMorph;
  state.animationElapsedSeconds = 0;
  syncActiveClipToMorphSkinTime(0);
  state.lastAnimationTimestamp = undefined;
  state.lastSkippedAnimationCount = -1;
}
function clear(): void {
  state.activeClip = undefined;
  state.animationPlaying = false;
  state.animationElapsedSeconds = 0;
  state.lastAnimationTimestamp = undefined;
  state.lastSkippedAnimationCount = -1;
}
function updateAnimationControls(): void {
  const clip = state.activeClip;
  if (ctx.morphSkinCrossfadeToggleElement && ctx.morphSkinCrossfadeClipElement) {
    ctx.morphSkinCrossfadeToggleElement.checked = ctx.morphSkinCrossfadeEnabled;
    ctx.morphSkinCrossfadeToggleElement.disabled = ctx.activeMorphSkinCrossfadeClipIndices.length < 2 || !ctx.activeMorphSkinCrossfadeClipIndices.includes(0);
    ctx.morphSkinCrossfadeClipElement.disabled = !ctx.morphSkinCrossfadeEnabled || ctx.activeMorphSkinCrossfadeClipIndices.length < 2;
  }
  const hasMorphClip = ctx.activeMorphHasAnimation && ctx.activeMorphAnimationDuration !== undefined;
  const hasClip = clip !== undefined || hasMorphClip;
  const duration = clip?.duration ?? ctx.activeMorphAnimationDuration;
  ctx.animationControls.hidden = !hasClip;
  ctx.animationToggle.disabled = !hasClip;
  ctx.animationReset.disabled = !hasClip;
  ctx.animationToggle.textContent = state.animationPlaying ? 'Pause animation' : 'Play animation';
  ctx.animationStatus.textContent = hasClip
    ? `${hasMorphClip ? 'Morph weights' : 'Clip 0'} · ${duration!.toFixed(2)} s · ${state.animationPlaying ? 'playing' : 'paused'}` +
      (ctx.skippedSingularInstanceCount > 0 ? ` · ${ctx.skippedSingularInstanceCount} singular instance${ctx.skippedSingularInstanceCount === 1 ? '' : 's'} skipped` : '')
    : 'Static scene';
}



function syncActiveClipToMorphSkinTime(elapsedSeconds: number): number | undefined {
  const combinedController = ctx.activeMorphSkinPntControllers[0];
  if (combinedController) {
    const sourceTime = combinedController.loopSourceTime(elapsedSeconds);
    if (state.activeClip) state.activeClip.update(Math.max(0, sourceTime - state.activeClip.startTime));
    return sourceTime;
  }
  state.activeClip?.update(elapsedSeconds, { loop: true });
  return undefined;
}

function advanceAnimation(timestamp: number): void {
  if ((!state.activeClip && !ctx.activeMorphHasAnimation) || !state.animationPlaying) return;
  if (state.lastAnimationTimestamp !== undefined) {
    state.animationElapsedSeconds += Math.max(0, (timestamp - state.lastAnimationTimestamp) / 1000);
  }
  state.lastAnimationTimestamp = timestamp;
  syncActiveClipToMorphSkinTime(state.animationElapsedSeconds);
  if (state.activeClip) {
    ctx.skippedSingularInstanceCount = ctx.refreshTransforms();
    ctx.visibleInstanceCount = ctx.activeInstances.length - ctx.skippedSingularInstanceCount;
  }
  ctx.animationStatus.textContent =
    `${ctx.activeMorphHasAnimation ? 'Morph weights' : 'Clip 0'} · ${(state.activeClip?.duration ?? ctx.activeMorphAnimationDuration ?? 0).toFixed(2)} s · playing` +
    (ctx.skippedSingularInstanceCount > 0 ? ` · ${ctx.skippedSingularInstanceCount} singular instance${ctx.skippedSingularInstanceCount === 1 ? '' : 's'} skipped` : '');
  const blendWarning = ctx.drawItems.some((item) => item.material.alphaMode === 'BLEND')
    ? ` ${ctx.TRANSPARENCY_LIMITATIONS}`
    : '';
  if (ctx.skippedSingularInstanceCount !== state.lastSkippedAnimationCount) {
    state.lastSkippedAnimationCount = ctx.skippedSingularInstanceCount;
    ctx.setStatus(
      ctx.skippedSingularInstanceCount > 0
        ? `Animation playing. Skipping ${ctx.skippedSingularInstanceCount} singular instance${ctx.skippedSingularInstanceCount === 1 ? '' : 's'} this frame.` + blendWarning
        : 'Animation playing. Auto-fit bounds stay at the initial pose; orbit/zoom remains available.' + blendWarning,
      'ready',
    );
  }
}
function bind(): void {
ctx.animationToggle.addEventListener('click', () => {
  if (!state.activeClip && !ctx.activeMorphHasAnimation) return;
  ctx.invalidateViewerPunctualShadowRequest();
  state.animationPlaying = !state.animationPlaying;
  state.lastAnimationTimestamp = undefined;
  updateAnimationControls();
  ctx.setStatus(
    state.animationPlaying ? 'Animation playing. Auto-fit bounds stay at the initial pose; orbit/zoom remains available.' : 'Animation paused.',
    'ready',
  );
});

ctx.animationReset.addEventListener('click', () => {
  if (!state.activeClip && !ctx.activeMorphHasAnimation) return;
  ctx.invalidateViewerPunctualShadowRequest();
  state.activeClip?.reset();
  state.animationElapsedSeconds = 0;
  if (ctx.morphSkinCrossfadeEnabled) {
    for (const controller of ctx.activeMorphSkinPntCrossfadeControllers) controller.reset(0);
  }
  syncActiveClipToMorphSkinTime(state.animationElapsedSeconds);
  state.lastAnimationTimestamp = undefined;
  if (state.activeClip) {
    ctx.skippedSingularInstanceCount = ctx.refreshTransforms();
    ctx.visibleInstanceCount = ctx.activeInstances.length - ctx.skippedSingularInstanceCount;
  }
  state.lastSkippedAnimationCount = ctx.skippedSingularInstanceCount;
  if (ctx.morphSkinCrossfadeEnabled && ctx.activeMorphSkinPntCrossfadeControllers.length > 0 && ctx.morphSkinCrossfadeClipElement) {
    const resetClip = ctx.activeMorphSkinPntCrossfadeControllers[0]!.activeAnimationIndex ?? 0;
    ctx.morphSkinCrossfadeTargetIndex = resetClip;
    ctx.morphSkinCrossfadeClipElement.value = String(resetClip);
    if (ctx.morphSkinCrossfadeStatusElement) ctx.morphSkinCrossfadeStatusElement.textContent = `Reset · Clip ${resetClip + 1} selected; no transition is pending.`;
  }
  updateAnimationControls();
  ctx.setStatus(
    ctx.skippedSingularInstanceCount > 0
      ? `Animation reset. Skipping ${ctx.skippedSingularInstanceCount} singular instance${ctx.skippedSingularInstanceCount === 1 ? '' : 's'} in the initial pose.`
      : 'Animation reset to the initial pose. Auto-fit bounds stay initial; orbit/zoom changes the view.',
    'ready',
  );
});

ctx.morphSkinCrossfadeToggleElement?.addEventListener('change', () => {
  if (!ctx.morphSkinCrossfadeToggleElement) return;
  ctx.invalidateViewerPunctualShadowRequest();
  if (ctx.activeMorphSkinCrossfadeClipIndices.length < 2 || !ctx.activeMorphSkinCrossfadeClipIndices.includes(0)) {
    ctx.morphSkinCrossfadeToggleElement.checked = false;
    ctx.morphSkinCrossfadeToggleElement.disabled = true;
    if (ctx.morphSkinCrossfadeStatusElement) ctx.morphSkinCrossfadeStatusElement.textContent = 'Unavailable · clip 1 and another compatible joint/weight clip are required.';
    return;
  }
  ctx.morphSkinCrossfadeEnabled = ctx.morphSkinCrossfadeToggleElement.checked;
  state.animationElapsedSeconds = 0;
  state.lastAnimationTimestamp = undefined;
  state.activeClip?.reset();
  for (const controller of ctx.activeMorphSkinPntCrossfadeControllers) controller.selectClip(0, 0);
  syncActiveClipToMorphSkinTime(0);
  if (ctx.morphSkinCrossfadeEnabled) {
    const initialTarget = ctx.activeMorphSkinCrossfadeClipIndices.find((index) => index !== 0) ?? 0;
    ctx.morphSkinCrossfadeTargetIndex = initialTarget;
    if (initialTarget !== 0) {
      for (const controller of ctx.activeMorphSkinPntCrossfadeControllers) controller.transitionTo(initialTarget, 0, 0.5);
    }
    state.animationPlaying = true;
    if (ctx.morphSkinCrossfadeClipElement) ctx.morphSkinCrossfadeClipElement.value = String(initialTarget);
    if (ctx.morphSkinCrossfadeStatusElement) ctx.morphSkinCrossfadeStatusElement.textContent = `Enabled · transitioning to Clip ${initialTarget + 1} over 0.5 s on the shared scene timeline.`;
  } else {
    ctx.morphSkinCrossfadeTargetIndex = 0;
    if (ctx.morphSkinCrossfadeClipElement) ctx.morphSkinCrossfadeClipElement.value = '0';
    if (ctx.morphSkinCrossfadeStatusElement) ctx.morphSkinCrossfadeStatusElement.textContent = 'Disabled · combined morph+skin uses its default compatible clip.';
  }
  updateAnimationControls();
});

ctx.morphSkinCrossfadeClipElement?.addEventListener('change', () => {
  if (!ctx.morphSkinCrossfadeClipElement) return;
  if (!ctx.morphSkinCrossfadeEnabled || !ctx.activeMorphSkinCrossfadeClipIndices.length) return;
  ctx.invalidateViewerPunctualShadowRequest();
  const target = Number(ctx.morphSkinCrossfadeClipElement.value);
  if (!Number.isSafeInteger(target) || !ctx.activeMorphSkinCrossfadeClipIndices.includes(target)) {
    if (ctx.morphSkinCrossfadeStatusElement) ctx.morphSkinCrossfadeStatusElement.textContent = 'Rejected · selected clip is outside the validated compatible set.';
    ctx.morphSkinCrossfadeClipElement.value = String(ctx.activeMorphSkinPntCrossfadeControllers[0]?.activeAnimationIndex ?? 0);
    return;
  }
  if (target === ctx.morphSkinCrossfadeTargetIndex) return;
  try {
    for (const controller of ctx.activeMorphSkinPntCrossfadeControllers) {
      controller.transitionTo(target, state.animationElapsedSeconds, 0.5);
    }
    ctx.morphSkinCrossfadeTargetIndex = target;
    state.animationPlaying = true;
    state.lastAnimationTimestamp = undefined;
    if (ctx.morphSkinCrossfadeStatusElement) ctx.morphSkinCrossfadeStatusElement.textContent = `Transitioning to Clip ${target + 1} · 0.5 s · shared elapsed time.`;
    updateAnimationControls();
  } catch (error) {
    state.animationPlaying = false;
    state.lastAnimationTimestamp = undefined;
    for (const item of ctx.drawItems) {
      if (item.morphSkinPntInstance) item.instance.visible = false;
    }
    ctx.morphSkinCrossfadeToggleElement && (ctx.morphSkinCrossfadeToggleElement.disabled = true);
    ctx.morphSkinCrossfadeClipElement && (ctx.morphSkinCrossfadeClipElement.disabled = true);
    if (ctx.morphSkinCrossfadeStatusElement) ctx.morphSkinCrossfadeStatusElement.textContent = 'Cross-fade failed; combined draws are suppressed until the scene is reloaded: ' + (error instanceof Error ? error.message : String(error));
    ctx.setStatus('Morph+skin cross-fade failed. Combined draws are suppressed; no bind-pose fallback is submitted.', 'error');
  }
});


}
return { state, activate, clear, updateAnimationControls, syncActiveClipToMorphSkinTime, advanceAnimation, bind };
}
