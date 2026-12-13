export type TerraCameraVec3 = readonly [number, number, number];
export interface TerraCameraFit { center: [number, number, number]; radius: number }

/** Enclose a finite world AABB in an orbit sphere; an empty or invalid bound has no fit. */
export function terraFitCameraBounds(bounds: { readonly min: TerraCameraVec3; readonly max: TerraCameraVec3 } | null): TerraCameraFit | undefined {
  if (!bounds || ![...bounds.min, ...bounds.max].every(Number.isFinite) ||
      bounds.min.some((value, axis) => value > bounds.max[axis]!)) return undefined;
  const center: [number, number, number] = [
    bounds.min[0] / 2 + bounds.max[0] / 2,
    bounds.min[1] / 2 + bounds.max[1] / 2,
    bounds.min[2] / 2 + bounds.max[2] / 2,
  ];
  const radius = Math.max(0.001, Math.hypot(
    bounds.max[0] / 2 - bounds.min[0] / 2,
    bounds.max[1] / 2 - bounds.min[1] / 2,
    bounds.max[2] / 2 - bounds.min[2] / 2,
  ));
  return Number.isFinite(radius) ? { center, radius } : undefined;
}

/** WebGPU forward-Z perspective frame with a centered orbit view, in column-major order. */
export function terraOrbitPerspectiveFrame(
  center: TerraCameraVec3, radius: number, yaw: number, pitch: number, distance: number, aspect: number,
  fov = Math.PI / 3,
) {
  if (center.length !== 3 || !center.every(Number.isFinite) ||
      ![radius, yaw, pitch, distance, aspect].every(Number.isFinite) ||
      radius <= 0 || distance <= 0 || aspect <= 0) {
    throw new RangeError('Camera center, angles, radius, distance and aspect must be finite with positive sizes');
  }
  if (!Number.isFinite(fov) || fov <= 0 || fov >= Math.PI) {
    throw new RangeError('Vertical field of view must be between 0 and pi radians');
  }
  const cp = Math.cos(pitch), sp = Math.sin(pitch), sy = Math.sin(yaw), cy = Math.cos(yaw);
  const eye: [number, number, number] = [center[0] + distance * cp * sy, center[1] + distance * sp, center[2] + distance * cp * cy];
  const z = [cp * sy, sp, cp * cy], x = [cy, 0, -sy];
  const y = [-sp * sy, cp, -sp * cy];
  const dot = (a: number[], b: readonly number[]) => a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
  const view = new Float32Array([x[0]!, y[0]!, z[0]!, 0, x[1]!, y[1]!, z[1]!, 0, x[2]!, y[2]!, z[2]!, 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  const near = Math.max(0.001, radius / 1000), far = Math.max(near + 1, distance + radius * 20);
  const f = 1 / Math.tan(fov / 2);
  const projection = new Float32Array([f / Math.max(0.01, aspect), 0, 0, 0, 0, f, 0, 0,
    0, 0, far / (near - far), -1, 0, 0, near * far / (near - far), 0]);
  const clip = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += projection[k * 4 + r]! * view[c * 4 + k]!;
    clip[c * 4 + r] = sum;
  }
  if (![...eye, ...view, ...projection, ...clip].every(Number.isFinite)) {
    throw new RangeError('Camera frame exceeds the representable range');
  }
  return { eye, view, projection, clip, fov, near };
}

/** Move a target parallel to the camera plane by CSS-pixel deltas. */
export function terraPanCameraTarget(
  center: TerraCameraVec3, frame: ReturnType<typeof terraOrbitPerspectiveFrame>,
  distance: number, deltaX: number, deltaY: number, viewportHeight: number,
): [number, number, number] {
  if (center.length !== 3 || !center.every(Number.isFinite) ||
      ![distance, deltaX, deltaY, viewportHeight, frame.projection[5]].every(Number.isFinite) ||
      distance <= 0 || viewportHeight <= 0 || frame.projection[5]! <= 0) {
    throw new RangeError('Pan inputs must be finite with positive distance and viewport height');
  }
  const scale = 2 * distance / (frame.projection[5]! * viewportHeight);
  const view = frame.view;
  const target: [number, number, number] = [
    center[0] + scale * (-deltaX * view[0]! + deltaY * view[1]!),
    center[1] + scale * (-deltaX * view[4]! + deltaY * view[5]!),
    center[2] + scale * (-deltaX * view[8]! + deltaY * view[9]!),
  ];
  if (!target.every(Number.isFinite)) throw new RangeError('Pan target exceeds the representable range');
  return target;
}
