import test from 'node:test';
import assert from 'node:assert/strict';
import { TerraOrbitCamera, terraFitCameraBounds, terraOrbitPerspectiveFrame, terraPanCameraTarget } from '../src/terra/index.ts';

test('public orbit defaults preserve the viewer orientation, zoom and reset', () => {
  const camera = new TerraOrbitCamera();
  const pose = camera.pose([2, 3, 4], 10, 1);
  const magnitude = Math.hypot(0.55, 0.42, 1);
  [0.55, 0.42, 1].forEach((component, axis) =>
    assert.ok(Math.abs(pose.eye[axis]! - ([2, 3, 4][axis]! + component / magnitude * 10)) < 1e-10));
  camera.orbit(100, 25, 800, 600);
  camera.zoomByWheel(1e6);
  assert.equal(camera.zoom, 8);
  camera.reset();
  assert.equal(camera.isDefault, true);
  assert.deepEqual(camera.pose([2, 3, 4], 10, 1), pose);
  assert.throws(() => new TerraOrbitCamera({ minZoom: 2 }), /options/);
  assert.throws(() => camera.orbit(Number.MAX_VALUE, 0, Number.MIN_VALUE, 1), /range/);
  assert.equal(camera.isDefault, true);
});

test('public perspective uses WebGPU forward Z and pan stays in camera plane', () => {
  const fit = terraFitCameraBounds({ min: [-2, -4, -6], max: [4, 2, 6] });
  assert.deepEqual(fit?.center, [1, -1, 0]);
  assert.ok(Math.abs(fit!.radius - Math.sqrt(54)) < 1e-10);
  assert.equal(terraFitCameraBounds(null), undefined);
  const frame = terraOrbitPerspectiveFrame([0, 0, 0], 100, 0, 0, 400, 2);
  const clip = frame.clip;
  const project = (z: number) => (clip[10]! * z + clip[14]!) / (clip[11]! * z + clip[15]!);
  const far = 400 + 100 * 20;
  assert.ok(Math.abs(project(400 - frame.near)) < 1e-4);
  assert.ok(Math.abs(project(400 - far) - 1) < 1e-6);
  const moved = terraPanCameraTarget([0, 0, 0], frame, 400, 20, 10, 400);
  assert.ok(moved[0] < 0 && moved[1] > 0);
  assert.equal(moved[2], 0);
  assert.throws(() => terraOrbitPerspectiveFrame([0, 0, 0], 1, 0, 0, 1, 0), /positive/);
  assert.throws(() => terraPanCameraTarget([0, 0, 0], frame, 1, 1, 1, 0), /positive/);
});
