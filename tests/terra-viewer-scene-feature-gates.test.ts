import assert from 'node:assert/strict';
import test from 'node:test';
import { applyViewerSceneFeatureGates } from '../src/terra/viewer/viewer-scene-feature-gates.ts';
import { createViewerActiveSceneOwner } from '../src/terra/viewer/viewer-scene-activation.ts';

function fixture() {
  const events: string[] = [];
  const toggle = () => ({ checked: true, disabled: false });
  const status = () => ({ textContent: '', dataset: {} });
  const input: any = {
    sceneHasSkins: false, sceneHasMorphTargets: false, sceneHasPbrUv1: false,
    sceneHasNormalOcclusionUv: false, sceneHasUnlitMaterials: false, morphHasAnimation: false,
    skinningPnCount: 0, skinningPntCount: 0, morphSkinCount: 0, morphDeformerCount: 0,
    gpuSkinningToggle: toggle(), gpuSkinningStatus: status(), gpuMorphStatus: status(),
    attributeAwareLodToggle: toggle(), attributeAwareLodStatus: status(), ssaoToggle: toggle(),
    shadowToggle: toggle(), specularIblToggle: toggle(), specularIblStatus: status(), csmToggle: toggle(),
    hizToggle: toggle(), hizStatus: status(), pbrUv1Toggle: toggle(), pbrUv1Status: status(),
    normalOcclusionUvToggle: toggle(), normalOcclusionUvStatus: status(), punctualLightToggle: toggle(),
    punctualLightStatus: status(), pickResult: status(),
    releaseSsao: () => events.push('ssao'), disableDirectional: () => events.push('directional'),
    clearSpecular: (dispose: boolean) => events.push(dispose ? 'specular-dispose' : 'specular-frame'),
    releaseCsm: () => events.push('csm'),
  };
  return { input, events };
}
test('transformed PBR scene gates direct mode and retires resource owners in order', () => {
  const env = fixture();
  env.input.sceneHasNormalOcclusionUv = true;
  applyViewerSceneFeatureGates(env.input);
  assert.deepEqual(env.events, ['ssao', 'directional', 'specular-dispose', 'csm']);
  assert.equal(env.input.hizToggle.disabled, true);
  assert.match(env.input.hizStatus.textContent, /224-byte/);
  assert.equal(env.input.attributeAwareLodToggle.checked, false);
  assert.equal(env.input.attributeAwareLodToggle.disabled, true);
});

test('normal-occlusion scene activation gates direct rendering and clears for the next scene', () => {
  const owner = createViewerActiveSceneOwner();
  owner.activateFeatures({ materials: {} as any, hasAnimation: false, hasSkin: false, hasMorphTargets: false,
    hasUnlitMaterials: false, hasPbrUv1: false, hasNormalOcclusionUv: true });
  const env = fixture();
  env.input.sceneHasNormalOcclusionUv = owner.state.activeSceneHasNormalOcclusionUv;
  applyViewerSceneFeatureGates(env.input);
  assert.equal(env.input.hizToggle.disabled, true);
  assert.equal(env.input.attributeAwareLodToggle.disabled, true);
  assert.match(env.input.normalOcclusionUvStatus.textContent, /224-byte/);
  owner.clearFeatures();
  assert.equal(owner.state.activeSceneHasNormalOcclusionUv, false);
  assert.equal(owner.state.activeLodMaterialDescriptors, undefined);
});
test('morph scene disables incompatible effects and reports unavailable picking', () => {
  const env = fixture();
  env.input.sceneHasMorphTargets = true;
  env.input.morphDeformerCount = 1;
  applyViewerSceneFeatureGates(env.input);
  assert.deepEqual(env.events, ['ssao', 'directional']);
  assert.equal(env.input.attributeAwareLodToggle.disabled, true);
  assert.match(env.input.pickResult.textContent, /morph/);
  assert.match(env.input.gpuMorphStatus.textContent, /static weights/);
});
test('unlit scene clears specular frame and disables punctual lighting', () => {
  const env = fixture();
  env.input.sceneHasUnlitMaterials = true;
  applyViewerSceneFeatureGates(env.input);
  assert.deepEqual(env.events, ['specular-frame']);
  assert.equal(env.input.punctualLightToggle.disabled, true);
  assert.equal(env.input.specularIblToggle.disabled, true);
});
