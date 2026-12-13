import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerCameraUniformController } from '../src/terra/viewer/viewer-camera-uniform-controller.ts';
import { multiplyViewerHiZMatrices } from '../src/terra/viewer/geometry/viewer-hiz-lod-indirect-compose.ts';

function fixture() {
  const writes: Array<{ buffer: unknown; data: Uint8Array }> = [];
  const scene = {}, shadow = {};
  const ctx = {
    terra: { device: { queue: { writeBuffer(buffer: unknown, _offset: number, data: Uint8Array) {
      writes.push({ buffer, data: new Uint8Array(data) });
    } } } },
    sceneUniformBuffer: scene, shadowUniformBuffer: shadow,
    modelBounds: { center: [0, 0, 0], radius: 2 },
    canvas: { width: 800, height: 600 },
    viewerOrbitCamera: { pose: () => ({ eye: [0, 0, 5], distance: 5 }) },
    shadowMatrix: undefined, viewerCameraPosition: [0, 0, 0], viewerCameraForward: [0, 0, 0],
    viewerProjection: undefined as Float32Array | undefined, viewerInverseProjection: undefined,
    viewerView: undefined as Float32Array | undefined, viewerViewProjection: undefined as Float32Array | undefined,
    viewerInverseViewProjection: undefined, activeFrustumPlanes: undefined as any,
  };
  return { ctx, writes, scene, shadow, controller: createViewerCameraUniformController(ctx as any) };
}

test('camera writes same exact clip matrix used by Hi-Z and prepares finite frustum planes', () => {
  const f = fixture();
  f.controller.upload();
  assert.deepEqual(f.controller.state.viewerViewProjection, multiplyViewerHiZMatrices(f.controller.state.viewerProjection!, f.controller.state.viewerView!));
  const sceneWrite = f.writes.find(write => write.buffer === f.scene)!;
  assert.deepEqual(new Float32Array(sceneWrite.data.buffer).slice(0, 16), f.controller.state.viewerViewProjection);
  assert.equal(f.controller.state.activeFrustumPlanes.length, 6);
  assert.ok(f.controller.state.activeFrustumPlanes.flat().every(Number.isFinite));
  assert.ok(f.writes.some(write => write.buffer === f.shadow));
});

test('failed matrix preparation preserves the previous snapshot and scene clear resets frustum', () => {
  const f = fixture();
  f.controller.upload();
  const previous = { ...f.controller.state };
  f.ctx.viewerOrbitCamera.pose = () => ({ eye: [Number.NaN, 0, 5], distance: 5 });
  assert.throws(() => f.controller.upload());
  assert.deepEqual(f.controller.state, previous);
  f.controller.clearScene();
  assert.equal(f.controller.state.activeFrustumPlanes, undefined);
  assert.equal(f.controller.state.viewerViewProjection, previous.viewerViewProjection);
});

test('missing bounds or empty viewport does not publish camera data', () => {
  const f = fixture();
  f.ctx.canvas.height = 0;
  f.controller.upload();
  assert.equal(f.writes.length, 0);
  assert.equal(f.controller.state.viewerViewProjection, undefined);
});
