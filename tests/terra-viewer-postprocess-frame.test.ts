import assert from 'node:assert/strict';
import test from 'node:test';
import { encodeViewerPostprocessFrame, type ViewerPostprocessFrameInput } from '../src/terra/viewer/effects/viewer-postprocess-frame.ts';

function fixture() {
  const events: string[] = [];
  const encoder = { beginRenderPass(descriptor: GPURenderPassDescriptor) {
    events.push('pass ' + String((descriptor.colorAttachments as any[])[0].view));
    return { setPipeline: () => events.push('pipeline'), setBindGroup: (_: number, group: string) => events.push('group ' + group),
      draw: (count: number) => events.push('draw ' + count), end: () => events.push('end') };
  } } as unknown as GPUCommandEncoder;
  const input = { encoder, width: 20, height: 10, canvasView: () => { events.push('canvas'); return 'canvas' as unknown as GPUTextureView; },
    toneMapPipeline: {} as GPURenderPipeline, toneMapBindGroup: 'base' as unknown as GPUBindGroup } satisfies ViewerPostprocessFrameInput;
  return { input, events };
}
test('bloom, tonemap and edge AA encode in order with matching selected targets', () => {
  const f = fixture();
  const result = encodeViewerPostprocessFrame({ ...f.input, bloom: {
    resource: { encode: () => f.events.push('bloom') }, toneMapBindGroup: 'bloom-group' as unknown as GPUBindGroup,
  }, edgeAa: { beginFrame: () => ({ toneMapTargetView: 'aa', appliesEdgeAa: true,
    encodeAfterToneMap: () => { f.events.push('aa'); return true; } }) } as never });
  assert.equal(result, true);
  assert.deepEqual(f.events, ['bloom', 'canvas', 'pass aa', 'pipeline', 'group bloom-group', 'draw 3', 'end', 'aa']);
});
test('only selected AA postpass failures use the optional direct fallback policy', () => {
  const f = fixture(), fail = () => { throw new Error('lost AA target'); };
  const aa = { beginFrame: () => ({ toneMapTargetView: 'aa', appliesEdgeAa: true, encodeAfterToneMap: fail }) } as never;
  assert.throws(() => encodeViewerPostprocessFrame({ ...f.input, edgeAa: aa }), /lost AA target/);
  assert.equal(encodeViewerPostprocessFrame({ ...f.input, edgeAa: aa, onEdgeAaError: () => false }), false);
  assert.throws(() => encodeViewerPostprocessFrame({ ...f.input, onEdgeAaError: () => false,
    bloom: { resource: { encode: fail }, toneMapBindGroup: {} as GPUBindGroup } }), /lost AA target/);
});
