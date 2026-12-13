import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { createViewerAnimationController } from '../src/terra/viewer/animation/viewer-animation-controller.ts';
import {
  commitTerraPunctualShadowRequestCandidate,
  createTerraPunctualShadowRequestEpoch,
} from '../src/terra/gltf/lighting/gltf-punctual-shadow-viewer-planner.ts';

const viewerSource = await readFile(new URL('./support/terra/viewer/glb-viewer.ts', import.meta.url), 'utf8');
const shadowControllerSource = await readFile(new URL('../src/terra/viewer/lighting/viewer-punctual-shadow-controller.ts', import.meta.url), 'utf8');
const sceneOwnerSource = await readFile(new URL('../src/terra/viewer/lighting/viewer-punctual-scene-owner.ts', import.meta.url), 'utf8');

function mockDelayedRequest() {
  const epoch = createTerraPunctualShadowRequestEpoch();
  const stamp = epoch.capture();
  let resolveCandidate!: (candidate: { destroy(): void }) => void;
  const candidatePromise = new Promise<{ destroy(): void }>(resolve => { resolveCandidate = resolve; });
  let published = false;
  let destroyed = false;
  const completion = candidatePromise.then(candidate => commitTerraPunctualShadowRequestCandidate(
    epoch.isCurrent(stamp),
    candidate,
    () => { published = true; },
    value => { value.destroy(); destroyed = true; },
  ));
  return {
    epoch,
    completion,
    resolve: resolveCandidate,
    wasPublished: () => published,
    wasDestroyed: () => destroyed,
  };
}

test('viewer source routes control, reset, scene-release and async candidate publication through the request epoch', () => {
  assert.match(viewerSource, /document\.addEventListener\('change',\s*\(\)\s*=>\s*invalidateViewerPunctualShadowRequest\(\),\s*true\)/);
  assert.match(viewerSource, /createViewerAnimationController\(\{[\s\S]*?\binvalidateViewerPunctualShadowRequest\s*,[\s\S]*?\}\)/);
  assert.match(viewerSource, /animationController\.bind\(\)/);
  assert.match(viewerSource, /createViewerPunctualSceneOwner\(\{[\s\S]*?invalidateShadow: \(\) => punctualShadowController\.invalidate\(\)/);
  assert.match(viewerSource, /releaseViewerPunctualShadowIntegration = punctualOwner\.releaseShadow/);
  assert.match(sceneOwnerSource, /function releaseShadow\([\s\S]*?context\.invalidateShadow\(\)/);
  assert.match(viewerSource, /createViewerPunctualShadowController\(\{/);
  assert.match(viewerSource, /function invalidateViewerPunctualShadowRequest\(\)[\s\S]*?punctualShadowController\.invalidate\(\)/);
  assert.match(shadowControllerSource, /createTerraPunctualShadowRequestEpoch\(\)/);
  assert.match(shadowControllerSource, /epoch\.isCurrent\(stamp\)/);
  assert.match(shadowControllerSource, /if \(!isCurrent\(\)\) return;\s*publish\(\{ frame, plan/);
});

test('DOM-style control and reset events invalidate a deferred candidate before it can publish', async () => {
  for (const eventType of ['change', 'click']) {
    const doc = new EventTarget();
    const control = new EventTarget();
    const delayed = mockDelayedRequest();
    doc.addEventListener('change', () => delayed.epoch.invalidate());
    control.addEventListener('click', () => delayed.epoch.invalidate());

    if (eventType === 'change') doc.dispatchEvent(new Event('change'));
    else control.dispatchEvent(new Event('click'));

    let candidateDestroyed = false;
    delayed.resolve({ destroy() { candidateDestroyed = true; } });
    assert.equal(await delayed.completion, false);
    assert.equal(delayed.wasPublished(), false);
    assert.equal(delayed.wasDestroyed(), true);
    assert.equal(candidateDestroyed, true);
  }
});

test('real animation reset invalidates a pending punctual-shadow candidate before resetting the clip', async () => {
  const delayed = mockDelayedRequest();
  const element = () => Object.assign(new EventTarget(), { hidden: false, disabled: false, textContent: '' });
  const animationReset = element();
  let currentWhenReset = true;
  const stamp = delayed.epoch.capture();
  const ctx = {
    activeClip: {
      duration: 1, startTime: 0,
      reset() { currentWhenReset = delayed.epoch.isCurrent(stamp); },
      update() {},
    },
    activeMorphHasAnimation: false,
    activeMorphAnimationDuration: undefined,
    activeMorphSkinPntControllers: [],
    activeMorphSkinPntCrossfadeControllers: [],
    activeMorphSkinCrossfadeClipIndices: [],
    morphSkinCrossfadeEnabled: false,
    morphSkinCrossfadeTargetIndex: 0,
    animationPlaying: true, animationElapsedSeconds: 1, lastAnimationTimestamp: 10,
    lastSkippedAnimationCount: -1, skippedSingularInstanceCount: 0, visibleInstanceCount: 0,
    activeInstances: [], drawItems: [],
    animationControls: element(), animationToggle: element(), animationReset, animationStatus: element(),
    morphSkinCrossfadeToggleElement: null, morphSkinCrossfadeClipElement: null, morphSkinCrossfadeStatusElement: null,
    TRANSPARENCY_LIMITATIONS: '', refreshTransforms: () => 0,
    invalidateViewerPunctualShadowRequest: () => delayed.epoch.invalidate(),
    setStatus() {},
  };
  const controller = createViewerAnimationController(ctx as any);
  controller.activate(ctx.activeClip as any, false);
  controller.bind();
  animationReset.dispatchEvent(new Event('click'));
  assert.equal(currentWhenReset, false, 'epoch must be invalidated before clip reset');
  let destroyed = false;
  delayed.resolve({ destroy() { destroyed = true; } });
  assert.equal(await delayed.completion, false);
  assert.equal(delayed.wasPublished(), false);
  assert.equal(delayed.wasDestroyed(), true);
  assert.equal(destroyed, true);
});
