import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerAnimationController } from '../src/terra/viewer/animation/viewer-animation-controller.ts';

function element() {
  const handlers = new Map<string, () => void>();
  return { hidden: false, disabled: false, checked: false, value: '', textContent: '',
    addEventListener(type: string, handler: () => void) { handlers.set(type, handler); },
    fire(type: string) { handlers.get(type)?.(); } };
}

function fixture() {
  const calls: unknown[][] = [];
  const clip = { duration: 4, startTime: 1, update: (...args: unknown[]) => calls.push(args),
    reset: () => calls.push(['reset']) };
  const crossfade = { activeAnimationIndex: 0, reset: (...args: unknown[]) => calls.push(['crossfadeReset', ...args]),
    selectClip: (...args: unknown[]) => calls.push(['select', ...args]),
    transitionTo: (...args: unknown[]) => calls.push(['transition', ...args]) };
  const combined = { loopSourceTime: (time: number) => time + 1 };
  const ctx = {
    activeClip: clip, activeMorphSkinPntControllers: [combined], activeMorphSkinPntCrossfadeControllers: [crossfade],
    activeMorphSkinCrossfadeClipIndices: [0, 1], activeMorphAnimationDuration: 4, activeMorphHasAnimation: true,
    morphSkinCrossfadeEnabled: false, morphSkinCrossfadeTargetIndex: 0, animationPlaying: true,
    animationElapsedSeconds: 0, lastAnimationTimestamp: undefined as number | undefined, lastSkippedAnimationCount: -1,
    skippedSingularInstanceCount: 0, visibleInstanceCount: 0, activeInstances: [{ visible: true }, { visible: false }],
    drawItems: [{ material: { alphaMode: 'OPAQUE' }, instance: { visible: true }, morphSkinPntInstance: {} }],
    animationControls: element(), animationToggle: element(), animationReset: element(), animationStatus: element(),
    morphSkinCrossfadeToggleElement: element(), morphSkinCrossfadeClipElement: element(),
    morphSkinCrossfadeStatusElement: element(), TRANSPARENCY_LIMITATIONS: 'blend warning',
    refreshTransforms: () => 1, invalidateViewerPunctualShadowRequest: () => calls.push(['invalidate']),
    setStatus: (message: string, state: string) => calls.push([state, message]),
  };
  const controller = createViewerAnimationController(ctx as any);
  controller.activate(clip as any, true);
  calls.length = 0;
  controller.bind();
  return { ctx, controller, calls, crossfade };
}

test('animation timeline shares combined source time and pause does not accumulate elapsed time', () => {
  const { ctx, controller, calls } = fixture();
  controller.advanceAnimation(1000);
  controller.advanceAnimation(1500);
  assert.equal(controller.state.animationElapsedSeconds, 0.5);
  assert.ok(calls.some(call => call[0] === 0.5));
  assert.equal(ctx.visibleInstanceCount, 1);
  ctx.animationToggle.fire('click');
  controller.advanceAnimation(5000);
  assert.equal(controller.state.animationElapsedSeconds, 0.5);
  ctx.animationToggle.fire('click');
  controller.advanceAnimation(6000);
  assert.equal(controller.state.animationElapsedSeconds, 0.5);
});

test('reset clears timeline and resets crossfade on the shared timeline', () => {
  const { ctx, controller, calls } = fixture();
  ctx.morphSkinCrossfadeEnabled = true;
  controller.state.animationElapsedSeconds = 3;
  controller.state.lastAnimationTimestamp = 12;
  ctx.animationReset.fire('click');
  assert.equal(controller.state.animationElapsedSeconds, 0);
  assert.equal(controller.state.lastAnimationTimestamp, undefined);
  assert.ok(calls.some(call => call[0] === 'crossfadeReset' && call[1] === 0));
  assert.equal(ctx.visibleInstanceCount, 1);
});

test('scene clear and reactivation discard the previous frame timestamp', () => {
  const { ctx, controller } = fixture();
  controller.advanceAnimation(1000);
  controller.clear();
  controller.advanceAnimation(5000);
  assert.equal(controller.state.animationElapsedSeconds, 0);
  controller.activate(ctx.activeClip as any, true);
  controller.advanceAnimation(9000);
  assert.equal(controller.state.animationElapsedSeconds, 0);
  controller.advanceAnimation(9250);
  assert.equal(controller.state.animationElapsedSeconds, 0.25);
});

test('failed crossfade suppresses combined draws and disables its controls', () => {
  const { ctx, controller, calls, crossfade } = fixture();
  ctx.morphSkinCrossfadeEnabled = true;
  crossfade.transitionTo = () => { throw new Error('bad transition'); };
  ctx.morphSkinCrossfadeClipElement.value = '1';
  ctx.morphSkinCrossfadeClipElement.fire('change');
  assert.equal(controller.state.animationPlaying, false);
  assert.equal(ctx.drawItems[0]!.instance.visible, false);
  assert.equal(ctx.morphSkinCrossfadeToggleElement.disabled, true);
  assert.equal(ctx.morphSkinCrossfadeClipElement.disabled, true);
  assert.ok(calls.some(call => call[0] === 'error'));
});
