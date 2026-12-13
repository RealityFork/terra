import type { PerspectiveShadowCamera } from '../../../../src/terra/lighting/shadows/cascaded-shadow.ts';
import {
  VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET,
  type ViewerCsmOffCameraSampleCameraPreset,
} from './viewer-csm-off-camera-sample.ts';
import { ViewerOrbitCamera, type ViewerOrbitPose, type ViewerOrbitVec3 } from '../../../../src/terra/viewer/viewer-orbit-camera.ts';

export interface ViewerCsmSampleOrbitApplicationOptions {
  /** Actual drawing-buffer aspect ratio, width / height. */
  readonly aspect: number;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  /** The viewer's current bounds-derived orbit fit distance for this aspect. */
  readonly fitDistance: number;
  readonly minimumDistance: number;
}

export interface ViewerCsmSampleAppliedCameraState {
  readonly camera: PerspectiveShadowCamera;
  readonly pose: ViewerOrbitPose;
  readonly viewMatrix: Float32Array;
  readonly projectionMatrix: Float32Array;
  readonly viewProjectionMatrix: Float32Array;
  readonly presetAspect: number;
  readonly actualAspect: number;
  readonly aspectScale: number;
  readonly requestedZoomFactor: number;
  readonly appliedZoomFactor: number;
  readonly distanceMatchesPreset: boolean;
}

/**
 * Apply the authored off-camera CSM sample orientation/distance to the
 * viewer's existing orbit controller and build matrices for the actual
 * viewport aspect. The camera projection is recomputed for that aspect, while
 * sample-object visibility is only authored for the preset's 16:9 aspect.
 * Strongly different viewport ratios can change what lies inside the frustum.
 */
export function applyViewerCsmOffCameraSamplePreset(
  orbitCamera: ViewerOrbitCamera,
  options: ViewerCsmSampleOrbitApplicationOptions,
  preset: ViewerCsmOffCameraSampleCameraPreset = VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET,
): ViewerCsmSampleAppliedCameraState {
  if (!orbitCamera || typeof orbitCamera.reset !== 'function' || typeof orbitCamera.pose !== 'function') {
    throw new TypeError('orbitCamera must be a ViewerOrbitCamera-like instance');
  }
  if (!options || typeof options !== 'object' ||
      !Number.isFinite(options.aspect) || options.aspect <= 0 ||
      !Number.isFinite(options.viewportWidth) || options.viewportWidth <= 0 ||
      !Number.isFinite(options.viewportHeight) || options.viewportHeight <= 0 ||
      !Number.isFinite(options.fitDistance) || options.fitDistance <= 0 ||
      !Number.isFinite(options.minimumDistance) || options.minimumDistance < 0) {
    throw new RangeError('aspect, viewport size, fitDistance, or minimumDistance is invalid');
  }
  const sourceCamera = preset?.camera;
  if (!sourceCamera || !Array.isArray(preset.focusPoint) || preset.focusPoint.length !== 3 ||
      !preset.focusPoint.every(Number.isFinite) || !Array.isArray(sourceCamera.position) ||
      sourceCamera.position.length !== 3 || !sourceCamera.position.every(Number.isFinite) ||
      !Array.isArray(sourceCamera.forward) || sourceCamera.forward.length !== 3 ||
      !sourceCamera.forward.every(Number.isFinite) || !Array.isArray(sourceCamera.up) ||
      sourceCamera.up.length !== 3 || !sourceCamera.up.every(Number.isFinite) ||
      !Number.isFinite(sourceCamera.verticalFovRadians) || sourceCamera.verticalFovRadians <= 0 ||
      sourceCamera.verticalFovRadians >= Math.PI ||
      !Number.isFinite(sourceCamera.nearDistance) || sourceCamera.nearDistance <= 0 ||
      !Number.isFinite(sourceCamera.farDistance) || sourceCamera.farDistance <= sourceCamera.nearDistance ||
      !Number.isFinite(sourceCamera.aspect) || sourceCamera.aspect <= 0) {
    throw new RangeError('preset camera/focus data is invalid');
  }

  const center = preset.focusPoint as ViewerOrbitVec3;
  const offset: [number, number, number] = [
    sourceCamera.position[0] - center[0],
    sourceCamera.position[1] - center[1],
    sourceCamera.position[2] - center[2],
  ];
  const distance = Math.hypot(...offset);
  if (!Number.isFinite(distance) || distance <= 1e-8) {
    throw new RangeError('preset camera position must differ from its orbit focus');
  }
  const outward: [number, number, number] = [offset[0] / distance, offset[1] / distance, offset[2] / distance];
  const forwardLength = Math.hypot(...sourceCamera.forward);
  if (!Number.isFinite(forwardLength) || forwardLength <= 1e-8) {
    throw new RangeError('preset camera forward must be nonzero');
  }
  const forward: [number, number, number] = [
    sourceCamera.forward[0] / forwardLength,
    sourceCamera.forward[1] / forwardLength,
    sourceCamera.forward[2] / forwardLength,
  ];
  const alignment = -(outward[0] * forward[0] + outward[1] * forward[1] + outward[2] * forward[2]);
  if (alignment < 1 - 1e-6) {
    throw new RangeError('preset focus must lie on the authored camera forward ray');
  }

  const targetAzimuth = Math.atan2(outward[0], outward[2]);
  const targetElevation = Math.asin(Math.max(-1, Math.min(1, outward[1])));
  orbitCamera.reset();
  const defaultDirection = orbitCamera.pose([0, 0, 0], 1, 0).eye;
  const defaultAzimuth = Math.atan2(defaultDirection[0], defaultDirection[2]);
  const defaultElevation = Math.asin(Math.max(-1, Math.min(1, defaultDirection[1])));
  const deltaAzimuth = Math.atan2(
    Math.sin(targetAzimuth - defaultAzimuth),
    Math.cos(targetAzimuth - defaultAzimuth),
  );
  const deltaElevation = targetElevation - defaultElevation;
  orbitCamera.orbit(
    -deltaAzimuth / (2 * Math.PI) * options.viewportWidth,
    deltaElevation / Math.PI * options.viewportHeight,
    options.viewportWidth,
    options.viewportHeight,
  );

  const requestedZoomFactor = distance / options.fitDistance;
  const clampedZoomTarget = Math.max(0.25, Math.min(8, requestedZoomFactor));
  orbitCamera.zoomByWheel(Math.log(clampedZoomTarget) * 1000);
  const pose = orbitCamera.pose(center, options.fitDistance, options.minimumDistance);
  const actualForward: [number, number, number] = [
    (center[0] - pose.eye[0]) / pose.distance,
    (center[1] - pose.eye[1]) / pose.distance,
    (center[2] - pose.eye[2]) / pose.distance,
  ];
  const actualCamera: PerspectiveShadowCamera = Object.freeze({
    position: pose.eye,
    forward: Object.freeze(actualForward),
    up: sourceCamera.up,
    verticalFovRadians: sourceCamera.verticalFovRadians,
    aspect: options.aspect,
    nearDistance: sourceCamera.nearDistance,
    farDistance: sourceCamera.farDistance,
  });

  const viewMatrix = makeViewMatrix(actualCamera.position, actualCamera.forward, actualCamera.up);
  const projectionMatrix = makePerspectiveZoMatrix(actualCamera);
  const viewProjectionMatrix = multiply4x4(projectionMatrix, viewMatrix);
  return Object.freeze({
    camera: actualCamera,
    pose,
    viewMatrix,
    projectionMatrix,
    viewProjectionMatrix,
    presetAspect: sourceCamera.aspect,
    actualAspect: options.aspect,
    aspectScale: options.aspect / sourceCamera.aspect,
    requestedZoomFactor,
    appliedZoomFactor: orbitCamera.zoom,
    distanceMatchesPreset: Math.abs(pose.distance - distance) <= Math.max(1, distance) * 1e-6,
  });
}

function makeViewMatrix(
  eye: readonly [number, number, number],
  forward: readonly [number, number, number],
  upInput: readonly [number, number, number],
): Float32Array {
  const upLength = Math.hypot(...upInput);
  if (upLength <= 1e-8 || !Number.isFinite(upLength)) throw new RangeError('preset camera up must be nonzero');
  const up = upInput.map(value => value / upLength) as [number, number, number];
  const rightRaw: [number, number, number] = [
    forward[1] * up[2] - forward[2] * up[1],
    forward[2] * up[0] - forward[0] * up[2],
    forward[0] * up[1] - forward[1] * up[0],
  ];
  const rightLength = Math.hypot(...rightRaw);
  if (!Number.isFinite(rightLength) || rightLength <= 1e-8) {
    throw new RangeError('preset camera up is parallel to forward');
  }
  const right: [number, number, number] = [
    rightRaw[0] / rightLength,
    rightRaw[1] / rightLength,
    rightRaw[2] / rightLength,
  ];
  const upOrtho: [number, number, number] = [
    right[1] * forward[2] - right[2] * forward[1],
    right[2] * forward[0] - right[0] * forward[2],
    right[0] * forward[1] - right[1] * forward[0],
  ];
  const dot = (a: readonly number[], b: readonly number[]) =>
    a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  return new Float32Array([
    right[0], upOrtho[0], -forward[0], 0,
    right[1], upOrtho[1], -forward[1], 0,
    right[2], upOrtho[2], -forward[2], 0,
    -dot(right, eye), -dot(upOrtho, eye), dot(forward, eye), 1,
  ]);
}

function makePerspectiveZoMatrix(camera: PerspectiveShadowCamera): Float32Array {
  const f = 1 / Math.tan(camera.verticalFovRadians * 0.5);
  const near = camera.nearDistance;
  const far = camera.farDistance;
  return new Float32Array([
    f / camera.aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, far * near / (near - far), 0,
  ]);
}

function multiply4x4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let value = 0;
      for (let inner = 0; inner < 4; inner += 1) {
        value += a[inner * 4 + row]! * b[column * 4 + inner]!;
      }
      out[column * 4 + row] = value;
    }
  }
  return out;
}
