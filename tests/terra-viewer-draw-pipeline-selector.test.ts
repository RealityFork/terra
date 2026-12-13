import { test } from 'node:test';
import assert from 'node:assert/strict';
import { selectViewerDrawPipeline } from '../src/terra/viewer/viewer-draw-pipeline-selector.ts';

function fixture() {
  const item = { instance: { mirrored: false }, material: { doubleSided: false, alphaMode: 'OPAQUE', isUnlit: false } } as any;
  const group = (name: string) => (i: number) => name + i;
  const snapshot = { csmActive: false, directionalActive: false, directionalReady: false,
    ssaoEnabled: false, specularActive: false, punctualActive: false, clusterEnabled: false,
    compactEnabled: false, hizRequested: false, lodActive: false, sceneHasNormalOcclusionUv: false,
    sceneHasPbrUv1: false, direct: group('direct'), transparent: group('transparent'), directional: group('shadow'),
    ssao: group('ssao'), ssaoShadow: group('ssaoShadow'), skinned: group('skin'), skinnedPnt: group('pnt'),
    selectMorphCsm: () => 'morphCsm', selectStaticCsm: () => 'csm' } as any;
  return { item, snapshot };
}
test('selects correct mirrored/double-sided direct, shadow, blend and skin variants', () => {
  const f = fixture();
  f.item.instance.mirrored = true; f.item.material.doubleSided = true;
  assert.equal(selectViewerDrawPipeline(f.item, f.snapshot), 'direct3');
  f.snapshot.directionalActive = f.snapshot.directionalReady = true;
  assert.equal(selectViewerDrawPipeline(f.item, f.snapshot), 'shadow3');
  f.item.material.alphaMode = 'BLEND';
  assert.equal(selectViewerDrawPipeline(f.item, f.snapshot), 'transparent3');
  f.item.skinningPntDeformer = {};
  assert.equal(selectViewerDrawPipeline(f.item, f.snapshot), 'pnt3');
});
test('rejects incompatible transformed UV gates and fails closed for missing morph CSM', () => {
  const f = fixture();
  f.item.material.usesNormalOcclusionUv = true;
  f.snapshot.sceneHasNormalOcclusionUv = true;
  f.snapshot.normalOcclusion = { direct: ['normal'], directUv1: ['uv1'] };
  f.snapshot.lodActive = true;
  assert.throws(() => selectViewerDrawPipeline(f.item, f.snapshot), /direct OPAQUE PBR mode/);
  f.item.material.usesNormalOcclusionUv = false;
  f.item.morphSkinPntInstance = {};
  f.snapshot.csmActive = true;
  f.snapshot.selectMorphCsm = () => undefined;
  assert.throws(() => selectViewerDrawPipeline(f.item, f.snapshot), /suppressing the deformed draw/);
});
