import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerDeformationFrame, type ViewerDeformationFrameInput } from '../src/terra/viewer/animation/viewer-deformation-frame.ts';
import type { ViewerPreparedDrawItem } from '../src/terra/viewer/viewer-scene-draw-stage.ts';

function fixture() {
  const events: string[] = [];
  const pose = new Float32Array(16);
  const instance = { nodeIndex: 3, visible: true, modelBindGroup: {}, skinPose: { update() { events.push('pose'); return pose; } } };
  const pnt = { beginFrame(matrices: Float32Array) {
    assert.equal(matrices, pose); events.push('reserve');
    return { encode() { events.push('encode pnt'); }, draw() { events.push('draw pnt'); },
      markSubmitted() { events.push('commit pnt'); }, abort() { events.push('abort pnt'); } };
  } };
  const item = { instance, skinningPntDeformer: pnt, geometry: {}, material: {} } as unknown as ViewerPreparedDrawItem;
  const deform = { encodeFrame() { events.push('encode skin'); } };
  const device = { queue: { submit() { events.push('submit'); } },
    createCommandEncoder() { events.push('post encoder'); return {} as GPUCommandEncoder; } } as unknown as GPUDevice;
  const input = { device, drawItems: [item], instances: [instance], skinningDeformers: [deform],
    hasSkin: true, hasMorphSkinInstances: false, crossfadeEnabled: () => false, animationTime: () => 0,
    sceneGroup: () => ({}), hdrColorTexture: () => ({}), depthTexture: () => ({}), pipelineFor: () => ({}) } as unknown as ViewerDeformationFrameInput<ViewerPreparedDrawItem>;
  return { events, input, item };
}
test('pose and compute reserve once, submit commit and abort remain distinct', () => {
  const f = fixture(), owner = createViewerDeformationFrame(f.input);
  const encoder = {} as GPUCommandEncoder, pass = {} as GPURenderPassEncoder;
  owner.preparePoses(); owner.encode(encoder); owner.drawSkinPnt(pass, f.item);
  assert.equal(owner.submitMorphBoundary(encoder), encoder);
  owner.commitSubmitted(); owner.abort();
  assert.deepEqual(f.events, ['pose', 'encode skin', 'reserve', 'encode pnt', 'draw pnt', 'commit pnt']);
});
test('discarded encoder aborts every acquired transaction and never submits', () => {
  const f = fixture(), owner = createViewerDeformationFrame(f.input);
  owner.preparePoses(); owner.encode({} as GPUCommandEncoder); owner.abort(); owner.abort();
  assert.deepEqual(f.events, ['pose', 'encode skin', 'reserve', 'encode pnt', 'abort pnt']);
});
test('separate morph boundary submits original then records morph before post encoder', () => {
  const f = fixture();
  const morphItem = { instance: { visible: true, modelBindGroup: {} }, geometry: { vertexBuffer: {}, indexBuffer: {} },
    material: { materialBindGroup: {} }, morphInitialWeights: new Float32Array([1]),
    morphDeformer: { submitFrame(_weights: unknown, descriptor: GPURenderPassDescriptor) {
      assert.equal((descriptor.colorAttachments as GPURenderPassColorAttachment[])[0]!.view, currentView);
      f.events.push('morph submit');
    } } } as unknown as ViewerPreparedDrawItem;
  let currentView = {} as GPUTextureView;
  const texture = { createView: () => currentView } as unknown as GPUTexture;
  const owner = createViewerDeformationFrame({ ...f.input, drawItems: [f.item, morphItem],
    hdrColorTexture: () => texture, depthTexture: () => texture });
  owner.preparePoses(); owner.encode({} as GPUCommandEncoder);
  currentView = {} as GPUTextureView;
  owner.submitMorphBoundary({ finish() { f.events.push('finish'); return {}; } } as unknown as GPUCommandEncoder);
  owner.abort();
  assert.deepEqual(f.events, ['pose', 'encode skin', 'reserve', 'encode pnt', 'finish', 'submit', 'commit pnt', 'morph submit', 'post encoder']);
});
