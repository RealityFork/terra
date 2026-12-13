import assert from 'node:assert/strict';
import test from 'node:test';
import { applyViewerCsmOffCameraSamplePreset } from './support/terra/viewer/viewer-csm-off-camera-camera.ts';
import { ViewerOrbitCamera } from '../src/terra/viewer/viewer-orbit-camera.ts';
import { VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';

function transform(matrix: ArrayLike<number>, point: readonly [number, number, number, number]): [number, number, number, number] {
  const output: [number, number, number, number] = [0, 0, 0, 0];
  for (let row = 0; row < 4; row += 1) {
    output[row] = matrix[row]! * point[0] + matrix[4 + row]! * point[1] +
      matrix[8 + row]! * point[2] + matrix[12 + row]! * point[3];
  }
  return output;
}

const camera = VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET.camera;
const focus = VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET.focusPoint;
const presetDistance = Math.hypot(
  camera.position[0] - focus[0],
  camera.position[1] - focus[1],
  camera.position[2] - focus[2],
);

function apply(aspect: number, fitDistance = presetDistance, minimumDistance = 0) {
  return applyViewerCsmOffCameraSamplePreset(new ViewerOrbitCamera(), {
    aspect,
    viewportWidth: 1280,
    viewportHeight: 720,
    fitDistance,
    minimumDistance,
  });
}

test('adapter reconstructs authored camera position and view direction in the orbit controller', () => {
  const state = apply(camera.aspect);
  assert.equal(state.distanceMatchesPreset, true);
  assert.ok(Math.hypot(
    state.camera.position[0] - camera.position[0],
    state.camera.position[1] - camera.position[1],
    state.camera.position[2] - camera.position[2],
  ) < 1e-5);
  assert.ok(Math.hypot(
    state.camera.forward[0] - camera.forward[0],
    state.camera.forward[1] - camera.forward[1],
    state.camera.forward[2] - camera.forward[2],
  ) < 1e-6);
  assert.ok(state.pose.distance > 0);
  assert.equal(state.actualAspect, camera.aspect);
  assert.equal(state.aspectScale, 1);
  assert.equal(state.appliedZoomFactor, 1);
});

test('projection matrices are recomputed for aspect while orbit pose and view matrix stay stable', () => {
  const wide = apply(16 / 9);
  const square = apply(1);
  assert.equal(wide.camera.aspect, 16 / 9);
  assert.equal(square.camera.aspect, 1);
  assert.equal(square.aspectScale, 9 / 16);
  assert.equal(wide.pose.distance, square.pose.distance);
  assert.deepEqual([...wide.camera.position], [...square.camera.position]);
  assert.deepEqual([...wide.viewMatrix], [...square.viewMatrix]);
  assert.notEqual(wide.projectionMatrix[0], square.projectionMatrix[0]);
  assert.notDeepEqual([...wide.viewProjectionMatrix], [...square.viewProjectionMatrix]);

  const ahead = [
    focus[0] + camera.forward[0] * 5,
    focus[1] + camera.forward[1] * 5,
    focus[2] + camera.forward[2] * 5,
    1,
  ] as const;
  const wideClip = transform(wide.viewProjectionMatrix, ahead);
  const squareClip = transform(square.viewProjectionMatrix, ahead);
  assert.ok(Math.abs(wideClip[0] / wideClip[3]) < 1e-6);
  assert.ok(Math.abs(wideClip[1] / wideClip[3]) < 1e-6);
  assert.ok(Math.abs(squareClip[0] / squareClip[3]) < 1e-6);
  assert.ok(Math.abs(squareClip[1] / squareClip[3]) < 1e-6);
});

test('view-projection matrix maps preset near and far planes to WebGPU depth range', () => {
  const state = apply(camera.aspect);
  const nearPoint = [
    state.camera.position[0] + camera.forward[0] * camera.nearDistance,
    state.camera.position[1] + camera.forward[1] * camera.nearDistance,
    state.camera.position[2] + camera.forward[2] * camera.nearDistance,
    1,
  ] as const;
  const farPoint = [
    state.camera.position[0] + camera.forward[0] * camera.farDistance,
    state.camera.position[1] + camera.forward[1] * camera.farDistance,
    state.camera.position[2] + camera.forward[2] * camera.farDistance,
    1,
  ] as const;
  const nearClip = transform(state.viewProjectionMatrix, nearPoint);
  const farClip = transform(state.viewProjectionMatrix, farPoint);
  assert.ok(Math.abs(nearClip[2] / nearClip[3]) < 1e-5);
  assert.ok(Math.abs(farClip[2] / farClip[3] - 1) < 1e-5);
});

test('distance clamps are reported and invalid viewport/aspect inputs are rejected', () => {
  const zoomMinimum = apply(camera.aspect, presetDistance * 100, 2);
  assert.equal(zoomMinimum.distanceMatchesPreset, false);
  assert.equal(zoomMinimum.appliedZoomFactor, 0.25);
  const zoomMaximum = apply(camera.aspect, presetDistance / 100, 0);
  assert.equal(zoomMaximum.distanceMatchesPreset, false);
  assert.ok(Math.abs(zoomMaximum.appliedZoomFactor - 8) < 1e-12);
  assert.throws(() => apply(0), /aspect/);
  assert.throws(() => apply(1, Number.NaN), /fitDistance/);
  assert.throws(() => apply(1, 10, -1), /minimumDistance/);
});

test('custom preset with focus off its forward ray fails closed', () => {
  const inconsistent = {
    ...VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET,
    focusPoint: [10, 0, -5] as const,
  };
  assert.throws(() => applyViewerCsmOffCameraSamplePreset(new ViewerOrbitCamera(), {
    aspect: 16 / 9,
    viewportWidth: 1280,
    viewportHeight: 720,
    fitDistance: presetDistance,
    minimumDistance: 0,
  }, inconsistent), /forward ray/);
});
