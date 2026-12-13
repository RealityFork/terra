import assert from 'node:assert/strict';
import test from 'node:test';
import { submitViewerDirectFrame, type ViewerDirectFrameInput } from '../src/terra/viewer/viewer-direct-frame-submission.ts';
import type { ViewerPreparedDrawItem } from '../src/terra/viewer/viewer-scene-draw-stage.ts';

function fixture() {
  const events: string[] = [];
  const pass = { setBindGroup() {}, end() { events.push('pass end'); } } as unknown as GPURenderPassEncoder;
  const encoder = { beginRenderPass() { events.push('pass begin'); return pass; }, finish() { events.push('finish original'); return {}; } } as unknown as GPUCommandEncoder;
  const post = { finish() { events.push('finish post'); return {}; } } as unknown as GPUCommandEncoder;
  const device = { createCommandEncoder() { events.push('encoder'); return encoder; },
    queue: { submit() { events.push('submit'); } } } as unknown as GPUDevice;
  const deformation = { encode() { events.push('deform'); }, drawSkinPnt() {}, drawMorphSkin() { events.push('morph draw'); },
    submitMorphBoundary(value: GPUCommandEncoder) { assert.equal(value, encoder); events.push('morph boundary'); return post; },
    commitSubmitted() { events.push('commit'); }, abort() { events.push('abort'); }, preparePoses() {} };
  const texture = { createView: () => ({}) } as unknown as GPUTexture;
  const input = { device, hdrColorTexture: texture, depthTexture: texture, clearColor: {},
    deformation, encodePunctualShadowCasters() { events.push('punctual'); },
    onDirectionalShadowFailure() { events.push('shadow fallback'); }, onCompactFailure() { events.push('compact fallback'); },
    makeGeometryInput(pass: GPURenderPassEncoder) { return {
      pass, drawItems: [], transparentDrawItems: [], sceneGroup: {} as GPUBindGroup,
      pipelineFor() { return {} as GPURenderPipeline; }, bindGeometry() {}, bindSsao() {}, drawSkinPnt() {},
      drawMorphSkin() { events.push('morph draw'); },
    }; }, encodePostprocess(value: GPUCommandEncoder) { assert.equal(value, post); events.push('post'); return true; },
  } as unknown as ViewerDirectFrameInput<ViewerPreparedDrawItem>;
  return { input, events };
}
test('direct submission preserves shadow/deformation/color/morph/post/submit ordering', () => {
  const f = fixture();
  assert.equal(submitViewerDirectFrame(f.input), 'submitted');
  assert.deepEqual(f.events, ['encoder', 'punctual', 'deform', 'pass begin', 'morph draw', 'pass end',
    'morph boundary', 'post', 'finish post', 'submit', 'commit']);
});
test('discarded postprocess aborts and never submits its incomplete encoder', () => {
  const f = fixture();
  const result = submitViewerDirectFrame({ ...f.input, encodePostprocess() { f.events.push('post fail'); return false; } });
  assert.equal(result, 'discarded');
  assert.deepEqual(f.events.slice(-3), ['morph boundary', 'post fail', 'abort']);
  assert.equal(f.events.includes('submit'), false);
});
test('compact encode failure falls back while cluster encode failure aborts', () => {
  const f = fixture();
  let compactActive = true;
  const compact = { encode() { throw new Error('compact'); } };
  assert.equal(submitViewerDirectFrame({ ...f.input, compact,
    makeGeometryInput(pass, active) { compactActive = active; return f.input.makeGeometryInput(pass, active, false); } }), 'submitted');
  assert.equal(compactActive, false);
  assert.ok(f.events.includes('compact fallback'));
  const failed = fixture();
  assert.throws(() => submitViewerDirectFrame({ ...failed.input, cluster: { encode() { throw new Error('cluster'); } } }), /cluster/);
  assert.equal(failed.events.at(-1), 'abort');
});
