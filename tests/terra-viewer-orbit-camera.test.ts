import assert from 'node:assert/strict';
import test from 'node:test';
import { ViewerOrbitCamera } from '../src/terra/viewer/viewer-orbit-camera.ts';

test('initial orbit pose preserves the viewer auto-fit camera direction and distance', () => {
  const camera = new ViewerOrbitCamera();
  const pose = camera.pose([2, -1, 4], 10, 2);
  const direction = [
    (pose.eye[0] - 2) / pose.distance,
    (pose.eye[1] + 1) / pose.distance,
    (pose.eye[2] - 4) / pose.distance,
  ];
  const originalLength = Math.hypot(0.55, 0.42, 1);
  assert.ok(Math.abs(direction[0]! - 0.55 / originalLength) < 1e-12);
  assert.ok(Math.abs(direction[1]! - 0.42 / originalLength) < 1e-12);
  assert.ok(Math.abs(direction[2]! - 1 / originalLength) < 1e-12);
  assert.equal(pose.distance, 10);
});

test('orbit changes direction, clamps away from the up-vector singularity, and reset restores framing', () => {
  const camera = new ViewerOrbitCamera();
  const start = camera.pose([0, 0, 0], 10, 1);
  assert.equal(camera.isDefault, true);
  camera.orbit(80, 1000, 400, 300);
  assert.equal(camera.isDefault, false);
  const moved = camera.pose([0, 0, 0], 10, 1);
  assert.notDeepEqual(moved.eye, start.eye);
  assert.ok(moved.eye.every(Number.isFinite));
  camera.reset();
  const reset = camera.pose([0, 0, 0], 10, 1);
  assert.deepEqual(reset.eye, start.eye);
  assert.equal(camera.zoom, 1);
  assert.equal(camera.isDefault, true);
});

test('wheel zoom is bounded and respects a caller minimum distance', () => {
  const camera = new ViewerOrbitCamera();
  const fit = camera.pose([0, 0, 0], 10, 1);
  assert.equal(fit.distance, 10);
  for (let step = 0; step < 10; step += 1) camera.zoomByWheel(-1000);
  const close = camera.pose([0, 0, 0], 10, 9);
  assert.equal(camera.zoom, 0.25);
  assert.equal(close.distance, 9);
  for (let step = 0; step < 10; step += 1) camera.zoomByWheel(1000);
  const far = camera.pose([0, 0, 0], 10, 1);
  assert.equal(camera.zoom, 8);
  assert.equal(far.distance, 80);
  camera.zoomByWheel(1e100);
  assert.equal(camera.zoom, 8);
});

test('rejects malformed orbit and pose input', () => {
  const camera = new ViewerOrbitCamera();
  assert.throws(() => camera.orbit(1, 2, 0, 10), /positive dimensions/);
  assert.throws(() => camera.orbit(Number.NaN, 0, 10, 10), /finite/);
  assert.throws(() => camera.zoomByWheel(Number.NaN), /finite/);
  assert.throws(() => camera.pose([0, 0, 0], 0, 1), /invalid/);
});
