import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerCsmSelectionController, csmPipelineForVariant } from '../src/terra/viewer/lighting/viewer-csm-selection-controller.ts';
import { TerraViewerCsmSplitBlendLifecycle } from '../src/terra/viewer/lighting/viewer-csm-split-blend-lifecycle.ts';

function setup() {
  const set = { opaque: {} as GPURenderPipeline, mirrored: {} as GPURenderPipeline,
    doubleSided: {} as GPURenderPipeline, mirroredDoubleSided: {} as GPURenderPipeline };
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(set);
  const config = { overlapFraction: 0 };
  let reconfigure = async (_config: unknown) => true;
  const controller = { config, reconfigure: (v: unknown) => reconfigure(v) } as any;
  const state = { controller, lifecycle, ...set, cross5: set, overlap: { box9: set, cross5: set },
    cross5Checked: false, cross5Disabled: false, splitChecked: false, pcfUnavailableReason: '', splitUnavailableReason: '' };
  let status = '';
  const owner = createViewerCsmSelectionController({
    read: () => state, overlapFraction: 0.4,
    setChecks: (cross5, split) => { state.cross5Checked = cross5; state.splitChecked = split; },
    setSplitUnavailableReason: reason => { state.splitUnavailableReason = reason; },
    setStatus: value => { status = value; },
  });
  return { set, lifecycle, state, owner, getStatus: () => status,
    setReconfigure: (fn: (config: unknown) => Promise<boolean>) => { reconfigure = fn; } };
}

test('selects each winding variant and reports status precedence', () => {
  const x = setup();
  assert.deepEqual(x.owner.hardSplitPipelineSet(), x.set);
  assert.equal(csmPipelineForVariant(x.set, false, true), x.set.mirrored);
  assert.equal(csmPipelineForVariant(x.set, true, true), x.set.mirroredDoubleSided);
  x.state.pcfUnavailableReason = 'failed';
  x.owner.syncStatus();
  assert.match(x.getStatus(), /cross5 unavailable: failed/);
  x.owner.syncStatus('explicit');
  assert.equal(x.getStatus(), 'explicit');
  x.state.cross5Checked = true;
  x.owner.syncStatus();
  assert.match(x.getStatus(), /Cross5 filter selected/);
});

test('commits selection and retains previous fit on failed reconfigure', async () => {
  const x = setup();
  x.state.cross5Checked = true;
  x.state.splitChecked = true;
  await x.owner.requestSelection();
  assert.equal(x.lifecycle.active.activeFraction, Math.fround(0.4));
  assert.equal(x.lifecycle.active.activePattern, 'cross5');
  x.setReconfigure(async () => false);
  x.state.cross5Checked = false;
  x.state.splitChecked = false;
  await x.owner.requestSelection();
  assert.equal(x.state.cross5Checked, true);
  assert.equal(x.state.splitChecked, true);
  assert.match(x.getStatus(), /retained its prior pipeline\/fits/);
});

test('invalidated or disposed requests cannot publish stale UI', async () => {
  const x = setup();
  let finish!: (value: boolean) => void;
  x.setReconfigure(() => new Promise(resolve => { finish = resolve; }));
  x.state.splitChecked = true;
  const pending = x.owner.requestSelection();
  await Promise.resolve();
  x.owner.invalidate();
  finish(true);
  await pending;
  assert.equal(x.getStatus(), '');
  x.owner.dispose();
  x.owner.syncStatus('late');
  assert.equal(x.getStatus(), '');
});

test('unavailable toggles roll back without a request', () => {
  const x = setup();
  x.state.cross5 = undefined as any;
  x.state.cross5Checked = true;
  x.owner.onCross5Change();
  assert.equal(x.state.cross5Checked, false);
  assert.match(x.getStatus(), /unavailable/);
  x.state.overlap = {};
  x.state.splitChecked = true;
  x.owner.onSplitChange();
  assert.equal(x.state.splitChecked, false);
  assert.match(x.state.splitUnavailableReason, /box9/);
});
