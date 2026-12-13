import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bootstrapViewerCsmPipelines } from '../src/terra/viewer/lighting/viewer-csm-pipeline-bootstrap.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
function fixture() {
  let updates = 0;
  const device = {};
  const ctx = {
    terra: { device, state: 'active' }, modelLayout: {},
    state: { csmController: { config: {} }, csmPipelineLayout: {},
      csmOpaquePipeline: undefined, csmMirroredPipeline: undefined, csmDoubleSidedPipeline: undefined,
      csmMirroredDoubleSidedPipeline: undefined, csmRendererUnavailableReason: '', csmUnavailableReason: '',
      csmMorphPntPipelines: undefined, csmMorphPntCasterPipeline: undefined, csmCross5Pipelines: undefined,
      csmPcfUnavailableReason: '', csmSplitBlendLifecycle: undefined, csmOverlapPipelines: {}, csmSplitBlendUnavailableReason: '' },
    onLifecycleChanged: () => {},
    csmToggle: { disabled: false, checked: true }, csmStatus: { textContent: '' },
    csmPcfCross5Toggle: { disabled: false, checked: true }, csmSplitBlendToggle: { disabled: false },
    syncViewerCsmPcfStatus: () => { updates++; },
    viewerCsmHardSplitPipelineSet: () => undefined,
  };
  return { ctx, device, get updates() { return updates; } };
}

test('baseline CSM pipeline failure keeps directional fallback and disables optional filters', async () => {
  const f = fixture();
  const result = await bootstrapViewerCsmPipelines(f.ctx as any, f.device as any, 'rgba16float',
    async () => { throw Error('compile failure'); }, 0.4);
  assert.equal(result, true);
  assert.equal(f.ctx.csmToggle.disabled, true);
  assert.match(f.ctx.csmStatus.textContent, /single-map directional shadows remain available/);
  assert.equal(f.ctx.csmPcfCross5Toggle.disabled, true);
  assert.equal(f.ctx.csmSplitBlendToggle.disabled, true);
  assert.equal(f.updates, 2);
});

test('replacement CSM controller on the same device rejects old pipeline candidates', async () => {
  const f = fixture(); const pending = deferred<any>();
  const result = bootstrapViewerCsmPipelines(f.ctx as any, f.device as any, 'rgba16float', () => pending.promise, 0.4);
  f.ctx.state.csmController = { config: {} };
  pending.resolve({});
  assert.equal(await result, false);
  assert.equal(f.ctx.state.csmOpaquePipeline, undefined);
  assert.equal(f.updates, 0);
});

test('device loss during pipeline setup discards late candidate without publishing UI state', async () => {
  const f = fixture();
  const pending = deferred<any>();
  const result = bootstrapViewerCsmPipelines(f.ctx as any, f.device as any, 'rgba16float',
    () => pending.promise, 0.4);
  f.ctx.terra.state = 'lost';
  pending.resolve({});
  assert.equal(await result, false);
  assert.equal(f.ctx.state.csmOpaquePipeline, undefined);
  assert.equal(f.updates, 0);
});
