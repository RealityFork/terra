import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerShadowModeController, type ViewerShadowModeSnapshot } from '../src/terra/viewer/lighting/viewer-shadow-mode-controller.ts';

function setup() {
  const events: string[] = [];
  const state: ViewerShadowModeSnapshot = {
    csmController: { config: { cascadeCount: 3 }, setEnabled: value => { events.push('enabled:' + value); } },
    casterBatch: { omittedMaskCount: 0, casterCount: 2 }, casterBoundsGeneration: 7,
    maskReady: false, hasMaskDraws: false, staticPipelinesReady: true, csmOpaqueReady: true,
    csmReceiverReady: true, morphColorReady: false, morphDepthReady: false,
    cross5Checked: false, splitChecked: false, punctualActive: false, shadowChecked: true, csmChecked: true,
    csmDisabled: false, sceneAnimated: false, singularInstances: false, sceneSkinned: false, sceneMorphed: false,
    sceneUnlit: false, ssao: false, specularIbl: false, cluster: false, compact: false, lod: false,
    directionalReady: true, csmUnavailableReason: '', directionalUnavailableReason: 'unavailable',
  };
  const mutable = state as { -readonly [K in keyof ViewerShadowModeSnapshot]: ViewerShadowModeSnapshot[K] };
  const owner = createViewerShadowModeController({
    read: () => state, setCsmActive: v => events.push('csm:' + v),
    setDirectionalEnabled: v => events.push('direct:' + v), setShadowToggle: (d,c) => events.push('toggle:' + d + ':' + c),
    setCsmStatus: v => events.push('csm-status:' + v), setShadowStatus: v => events.push('shadow-status:' + v),
    boundsDetail: (generation, eligibility) => { assert.equal(generation, 7); assert.equal(eligibility.resourcesReady, true); return ' bounds'; },
    updateDrawModeControls: () => events.push('draw-controls'),
  });
  return { owner, mutable, events };
}
test('CSM mode uses caster bounds and publishes in synchronous order', () => {
  const x = setup(); x.owner.update();
  assert.deepEqual(x.events.slice(0,4), ['csm:true', 'enabled:true', 'direct:false', 'toggle:false:true']);
  assert.match(x.events[4], /2 OPAQUE \+ 0 MASK.*bounds/);
  assert.equal(x.events.at(-1), 'draw-controls');
});
test('MASK readiness and unsupported scene fall back to directional map', () => {
  const x = setup();
  x.mutable.casterBatch = { omittedMaskCount: 1, casterCount: 1 };
  x.mutable.csmUnavailableReason = 'mask not ready';
  assert.equal(x.owner.eligibility().resourcesReady, false);
  x.owner.update();
  assert.ok(x.events.includes('direct:true'));
  assert.ok(x.events.includes('csm-status:mask not ready'));
  x.mutable.maskReady = true; x.mutable.hasMaskDraws = true;
  assert.equal(x.owner.eligibility().resourcesReady, true);
  x.mutable.sceneUnlit = true;
  assert.match(x.owner.blockReason()!, /KHR_materials_unlit/);
});
test('failed enable falls back and partial CSM pipelines preserve toggle availability', () => {
  const x = setup();
  x.mutable.csmController = { config: { cascadeCount: 3 }, setEnabled: () => { throw Error('lost'); } };
  x.owner.update();
  assert.ok(x.events.includes('csm:false'));
  assert.ok(x.events.includes('direct:true'));
  x.mutable.staticPipelinesReady = false;
  x.mutable.directionalReady = false;
  x.events.length = 0;
  x.owner.update();
  assert.ok(x.events.includes('toggle:false:true'));
});
