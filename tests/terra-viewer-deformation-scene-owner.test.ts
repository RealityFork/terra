import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerDeformationSceneOwner } from '../src/terra/viewer/animation/viewer-deformation-scene-owner.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfMorphSkinPntCrossfadeController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-crossfade.ts';

test('real compatible crossfade creates options using the select ownerDocument', () => {
  const bytes = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(bytes, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntCrossfadeController(bytes, prepared);
  const options: any[] = [];
  const select: any = { ownerDocument: { createElement(tag: string) { assert.equal(tag, 'option'); return {}; } },
    replaceChildren() { options.length = 0; }, append(option: any) { options.push(option); } };
  const owner = createViewerDeformationSceneOwner({ getInstances: () => [], crossfadeToggle: {} as any,
    crossfadeClip: select, crossfadeStatus: {} as any });
  owner.installTransferred({ resources: { skinningDeformers: [], skinningPntDeformers: [], morphSkinPntInstances: [],
    morphSkinPntControllers: [], morphSkinPntCrossfadeControllers: [controller], morphDeformers: [] },
    fileBytes: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer,
    drawItems: [{ morphSkinPntPlan: { prepared } } as any], skinBudget: undefined, morphAutoFit: undefined, morphDuration: 1 });
  assert.deepEqual(options.map(o => [o.value, o.textContent]), [['0', 'Clip 1'], ['1', 'Clip 2']]);
  owner.releaseSkinning();
});

test('transferred deformers remain owned and releasable when crossfade UI throws', () => {
  const calls: string[] = [];
  const resource = (name: string) => ({ dispose() { calls.push(name); } });
  const owner = createViewerDeformationSceneOwner({
    getInstances: () => [], crossfadeToggle: {} as any,
    crossfadeClip: { replaceChildren() { throw new Error('UI failure'); } } as any,
    crossfadeStatus: {} as any,
  });
  const resources: any = {
    skinningDeformers: [resource('skin')], skinningPntDeformers: [resource('pnt')],
    morphSkinPntInstances: [resource('morph-skin')], morphSkinPntControllers: [resource('controller')],
    morphSkinPntCrossfadeControllers: [resource('crossfade')], morphDeformers: [resource('morph')],
  };
  assert.throws(() => owner.installTransferred({ resources, fileBytes: new ArrayBuffer(0), drawItems: [],
    skinBudget: undefined, morphAutoFit: undefined, morphDuration: 2 }), /UI failure/);
  owner.releaseSkinning(); owner.releaseMorphing();
  assert.deepEqual(calls, ['skin', 'pnt', 'morph-skin', 'controller', 'crossfade', 'morph']);
});

test('release clears deformation ownership before disposal and preserves resource order', () => {
  const calls: string[] = [];
  const instance: any = { skinPose: {} };
  const toggle: any = { checked: true, disabled: false };
  const clip: any = { disabled: false, replaceChildren() { calls.push('clear-options'); } };
  const status: any = {};
  const owner = createViewerDeformationSceneOwner({
    getInstances: () => [instance], crossfadeToggle: toggle, crossfadeClip: clip, crossfadeStatus: status,
  });
  const resource = (name: string) => ({ dispose() {
    assert.equal(owner.state.activeSkinningDeformers.length, 0);
    calls.push(name);
  } });
  owner.state.activeSkinningDeformers = [resource('skin')] as any;
  owner.state.activeSkinningPntDeformers = [resource('pnt')] as any;
  owner.state.activeMorphSkinPntInstances = [resource('morph-skin')] as any;
  owner.state.activeMorphSkinPntControllers = [resource('controller')] as any;
  owner.state.activeMorphSkinPntCrossfadeControllers = [resource('crossfade')] as any;
  owner.state.activeMorphSkinCrossfadeClipIndices = [0, 1];
  owner.state.morphSkinCrossfadeEnabled = true;
  owner.state.activeMorphDeformers = [resource('morph')] as any;
  owner.state.activeMorphHasAnimation = true;
  owner.releaseSkinning();
  owner.releaseMorphing();
  assert.deepEqual(calls, ['clear-options', 'skin', 'pnt', 'morph-skin', 'controller', 'crossfade', 'morph']);
  assert.equal(instance.skinPose, undefined);
  assert.deepEqual(owner.state.activeMorphSkinCrossfadeClipIndices, []);
  assert.equal(owner.state.activeMorphHasAnimation, false);
  assert.equal(toggle.checked, false);
  assert.equal(toggle.disabled, true);
  assert.equal(clip.disabled, true);
  assert.match(status.textContent, /Unavailable/);
});
