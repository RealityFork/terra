import assert from 'node:assert/strict';
import test from 'node:test';
import { submitViewerCsmFrame, type ViewerCsmFrameSubmissionInput } from '../src/terra/viewer/lighting/viewer-csm-frame-submission.ts';
import type { ViewerCsmController, ViewerCsmFramePlan } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import type { GltfMorphSkinPntViewerCsmCascadePlan } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-csm-cascade-plan.ts';

function base(controller: ViewerCsmController): ViewerCsmFrameSubmissionInput {
  return { device: {} as GPUDevice, controller, casters: {} as ViewerCsmFrameSubmissionInput['casters'],
    bounds: { center: [1, 2, 3], radius: 2 }, cameraPosition: [1, 2, 8], cameraForward: [0, 0, -1],
    viewportWidth: 1200, viewportHeight: 600, encodeReceiver() {} };
}
test('static frame passes fitted camera, bounds and mask callback to existing CSM owner', () => {
  const frame = {} as ViewerCsmFramePlan;
  const bounds = [] as ViewerCsmFrameSubmissionInput['staticCasterBounds'];
  const mask = () => {};
  let received: unknown[] = [];
  const controller = { submitFrame(...args: unknown[]) { received = args; return frame; } } as unknown as ViewerCsmController;
  const input = { ...base(controller), staticCasterBounds: bounds, encodeMaskCasters: mask };
  assert.equal(submitViewerCsmFrame(input), frame);
  const camera = received[0] as { aspect: number; nearDistance: number; farDistance: number };
  assert.equal(camera.aspect, 2);
  assert.equal(camera.nearDistance, 0.002);
  assert.equal(camera.farDistance, 13);
  assert.equal(received[4], bounds);
  assert.equal(received[5], mask);
});
test('morph admission and item construction fail closed and cancel acquired recording', () => {
  let cancelled = 0;
  const controller = { beginFrameRecording() {
    return { plan: { receiverBindGroup: {}, fits: [] }, cancel() { cancelled++; } };
  } } as unknown as ViewerCsmController;
  const enabled = { enabled: true, morphKeys: ['0/0/0'] } as GltfMorphSkinPntViewerCsmCascadePlan;
  assert.throws(() => submitViewerCsmFrame({ ...base(controller), morph: {
    admission: enabled, sourceTime: 0, createItems() { throw new Error('stale draw'); },
  } }), /stale draw/);
  assert.equal(cancelled, 1);
  assert.throws(() => submitViewerCsmFrame({ ...base(controller), morph: {
    admission: undefined, sourceTime: 0, createItems: () => [],
  } }), /admission/);
  assert.equal(cancelled, 1);
});
