import { mat4 } from '../../math.ts';
import { invertWebGpuViewProjection } from '../interaction/cursor-ray.ts';
import { multiplyViewerHiZMatrices } from './geometry/viewer-hiz-lod-indirect-compose.ts';
import { makeViewerDirectionalShadowMatrix } from './lighting/viewer-shadow.ts';
import type { TerraDevice } from '../gpu/device.ts';
import type { Bounds } from './viewer-scene-geometry.ts';
import type { ViewerOrbitCamera } from './viewer-orbit-camera.ts';
import type { FrustumPlane } from '../geometry/cluster-cull-gpu.ts';

export interface ViewerCameraUniformContext {
  readonly terra: TerraDevice | undefined;
  readonly sceneUniformBuffer: GPUBuffer | undefined;
  readonly shadowUniformBuffer: GPUBuffer | undefined;
  readonly modelBounds: Bounds | undefined;
  readonly canvas: HTMLCanvasElement;
  readonly viewerOrbitCamera: ViewerOrbitCamera;
  readonly shadowMatrix: Float32Array | undefined;
}

export interface ViewerCameraUniformState {
  viewerCameraPosition: [number, number, number];
  viewerCameraForward: [number, number, number];
  viewerProjection: Float32Array | undefined;
  viewerInverseProjection: Float32Array | undefined;
  viewerView: Float32Array | undefined;
  viewerViewProjection: Float32Array | undefined;
  viewerInverseViewProjection: Float32Array | undefined;
  activeFrustumPlanes: readonly FrustumPlane[] | undefined;
}

const SCENE_UNIFORM_BYTES = 112;
const SHADOW_UNIFORM_BYTES = 96;

function normalizeVector(x: number, y: number, z: number): [number, number, number] {
  const length = Math.hypot(x, y, z);
  if (!Number.isFinite(length) || length <= 1e-12) return [0, 0, 1];
  return [x / length, y / length, z / length];
}


/** Updates the shared color, picking and Hi-Z camera snapshot and its uniform buffers. */
export function createViewerCameraUniformController(ctx: ViewerCameraUniformContext) {
const state: ViewerCameraUniformState = {
  viewerCameraPosition: [0, 0, 0], viewerCameraForward: [0, 0, -1],
  viewerProjection: undefined, viewerInverseProjection: undefined, viewerView: undefined,
  viewerViewProjection: undefined, viewerInverseViewProjection: undefined, activeFrustumPlanes: undefined,
};
function extractFrustumPlanes(viewProjection: Float32Array): readonly FrustumPlane[] {
  const rows: number[][] = [
    [viewProjection[0]!, viewProjection[4]!, viewProjection[8]!, viewProjection[12]!],
    [viewProjection[1]!, viewProjection[5]!, viewProjection[9]!, viewProjection[13]!],
    [viewProjection[2]!, viewProjection[6]!, viewProjection[10]!, viewProjection[14]!],
    [viewProjection[3]!, viewProjection[7]!, viewProjection[11]!, viewProjection[15]!],
  ];
  const [r0, r1, r2, r3] = rows as [number[], number[], number[], number[]];
  const rawPlanes: number[][] = [
    r3.map((value, index) => value + r0[index]!),
    r3.map((value, index) => value - r0[index]!),
    r3.map((value, index) => value + r1[index]!),
    r3.map((value, index) => value - r1[index]!),
    [...r2],
    r3.map((value, index) => value - r2[index]!),
  ];
  return Object.freeze(rawPlanes.map((plane, index) => {
    const length = Math.hypot(plane[0]!, plane[1]!, plane[2]!);
    if (!Number.isFinite(length) || length <= 1e-12) {
      throw new Error(`Camera frustum plane ${index} is degenerate.`);
    }
    return Object.freeze([
      plane[0]! / length,
      plane[1]! / length,
      plane[2]! / length,
      plane[3]! / length,
    ]) as FrustumPlane;
  }));
}

function uploadSceneUniforms(): void {
  if (!ctx.terra || !ctx.sceneUniformBuffer || !ctx.modelBounds || ctx.canvas.height === 0) return;
  const { center, radius } = ctx.modelBounds;
  const aspect = ctx.canvas.width / ctx.canvas.height;
  const verticalFov = Math.PI * 50 / 180;
  const horizontalFov = 2 * Math.atan(Math.tan(verticalFov * 0.5) * aspect);
  const limitingHalfFov = Math.min(verticalFov, horizontalFov) * 0.5;
  const cameraDistance = radius / Math.sin(limitingHalfFov) * 1.35;
  const cameraPose = ctx.viewerOrbitCamera.pose(center, cameraDistance, Math.max(radius * 1.05, 0.001));
  const eye: [number, number, number] = [...cameraPose.eye];
  const actualCameraDistance = cameraPose.distance;
  const cameraForward = normalizeVector(center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]);
  const near = Math.max(radius * 0.001, 0.001);
  const far = actualCameraDistance + radius * 4;
  const projection = mat4.create();
  const view = mat4.create();
  mat4.perspectiveZO(projection, verticalFov, aspect, near, far);
  mat4.lookAt(view, new Float32Array(eye), new Float32Array(center), [0, 1, 0]);
  const inverseProjection = invertWebGpuViewProjection(projection);
  const viewProjection = multiplyViewerHiZMatrices(projection, view);
  const inverseViewProjection = invertWebGpuViewProjection(viewProjection);
  const frustumPlanes = extractFrustumPlanes(viewProjection);
  Object.assign(state, {
    viewerCameraPosition: eye, viewerCameraForward: cameraForward,
    viewerProjection: new Float32Array(projection), viewerInverseProjection: inverseProjection,
    viewerView: new Float32Array(view), viewerViewProjection: new Float32Array(viewProjection),
    viewerInverseViewProjection: inverseViewProjection, activeFrustumPlanes: frustumPlanes,
  });

  const lightPosition: [number, number, number] = [
    center[0] + radius * 1.25,
    center[1] + radius * 1.65,
    center[2] + radius * 2.1,
  ];
  const lightRange = radius * 12;
  const uniforms = new Float32Array(SCENE_UNIFORM_BYTES / 4);
  uniforms.set(viewProjection, 0);
  uniforms.set([eye[0], eye[1], eye[2], 1], 16);
  uniforms.set([lightPosition[0], lightPosition[1], lightPosition[2], lightRange], 20);
  // Scale source intensity with scene size so inverse-square lighting remains
  // comparable for the same model expressed in different world units.
  const lightScale = radius * radius * 24;
  uniforms.set([lightScale, lightScale * 0.94, lightScale * 0.86, 0], 24);
  ctx.terra.device.queue.writeBuffer(
    ctx.sceneUniformBuffer,
    0,
    new Uint8Array(uniforms.buffer, uniforms.byteOffset, uniforms.byteLength),
  );
  if (ctx.shadowUniformBuffer) {
    const shadowMatrix = ctx.shadowMatrix ?? makeViewerDirectionalShadowMatrix(center, radius);
    const shadowUniforms = new Float32Array(SHADOW_UNIFORM_BYTES / 4);
    shadowUniforms.set(shadowMatrix, 0);
    const inverseRootThree = 1 / Math.sqrt(3);
    shadowUniforms.set([inverseRootThree, inverseRootThree, inverseRootThree, 0], 16);
    shadowUniforms.set([4, 3.76, 3.44, 0], 20);
    ctx.terra.device.queue.writeBuffer(
      ctx.shadowUniformBuffer,
      0,
      new Uint8Array(shadowUniforms.buffer, shadowUniforms.byteOffset, shadowUniforms.byteLength),
    );
  }
}


return { state, upload: uploadSceneUniforms, clearScene: () => { state.activeFrustumPlanes = undefined; } };
}
