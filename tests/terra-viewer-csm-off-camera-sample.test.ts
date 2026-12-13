import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  expandCascadeForCasterAabbs,
} from '../src/terra/lighting/shadows/cascaded-shadow-caster-expansion.ts';
import { fitPerspectiveCascadeToDirectionalLight } from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { deriveViewerCsmWorldCasterBounds } from '../src/terra/viewer/lighting/viewer-cascaded-shadow-caster-bounds.ts';
import {
  createViewerCsmOffCameraCasterSampleGlb,
  VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY,
  VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET,
} from './support/terra/viewer/viewer-csm-off-camera-sample.ts';

type Vec3 = readonly [number, number, number];
function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function cross(a: Vec3, b: Vec3): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function cameraContains(point: Vec3): boolean {
  const camera = VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET.camera;
  const relative: Vec3 = [
    point[0] - camera.position[0],
    point[1] - camera.position[1],
    point[2] - camera.position[2],
  ];
  const right = cross(camera.forward, camera.up);
  const rightLength = Math.hypot(...right);
  const unitRight: Vec3 = [right[0] / rightLength, right[1] / rightLength, right[2] / rightLength];
  const up = cross(unitRight, camera.forward);
  const depth = dot(relative, camera.forward);
  if (depth < camera.nearDistance || depth > camera.farDistance) return false;
  const halfHeight = depth * Math.tan(camera.verticalFovRadians * 0.5);
  const halfWidth = halfHeight * camera.aspect;
  return Math.abs(dot(relative, unitRight)) <= halfWidth &&
    Math.abs(dot(relative, up)) <= halfHeight;
}
function rayHitsAabb(origin: Vec3, direction: Vec3, bounds: { min: Vec3; max: Vec3 }): boolean {
  let near = 0;
  let far = Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < 3; axis += 1) {
    const component = direction[axis]!;
    if (Math.abs(component) < 1e-12) {
      if (origin[axis]! < bounds.min[axis]! || origin[axis]! > bounds.max[axis]!) return false;
      continue;
    }
    let a = (bounds.min[axis]! - origin[axis]!) / component;
    let b = (bounds.max[axis]! - origin[axis]!) / component;
    if (a > b) [a, b] = [b, a];
    near = Math.max(near, a);
    far = Math.min(far, b);
    if (far < near) return false;
  }
  return far >= Math.max(near, 0);
}
function transformPoint(matrix: ArrayLike<number>, point: Vec3): Vec3 {
  return [
    matrix[0]! * point[0] + matrix[4]! * point[1] + matrix[8]! * point[2] + matrix[12]!,
    matrix[1]! * point[0] + matrix[5]! * point[1] + matrix[9]! * point[2] + matrix[13]!,
    matrix[2]! * point[0] + matrix[6]! * point[1] + matrix[10]! * point[2] + matrix[14]!,
  ];
}

test('generated GLB puts its OPAQUE caster outside the preset camera while its shadow point stays visible', () => {
  const scene = parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
  assert.equal(scene.scene.meshInstances.length, 2);
  assert.equal(scene.primitives.length, 2);
  assert.equal(scene.materials.every(material => material.alphaMode === 'OPAQUE'), true);

  const preset = VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET;
  assert.equal(cameraContains(preset.visibleReceiverPoint), true);
  assert.equal(cameraContains(preset.expectedShadowPoint), true);

  const caster = scene.scene.meshInstances[1]!;
  const primitive = scene.primitives.find(item => item.meshIndex === caster.meshIndex)!;
  const casterVertexPoints: Vec3[] = [];
  for (let offset = 0; offset < primitive.positions.length; offset += 3) {
    casterVertexPoints.push(transformPoint(caster.node.worldMatrix, [
      primitive.positions[offset]!,
      primitive.positions[offset + 1]!,
      primitive.positions[offset + 2]!,
    ]));
  }
  assert.equal(casterVertexPoints.length, 8);
  assert.ok(casterVertexPoints.every(point => !cameraContains(point)),
    'the cuboid vertices should all be outside the fixed camera frustum');

  const bounds = deriveViewerCsmWorldCasterBounds(scene);
  assert.equal(bounds.status, 'ready');
  if (bounds.status !== 'ready') return;
  assert.equal(bounds.records.length, 2);
  const casterBounds = bounds.records.find(item => item.instanceIndex === 1)!;
  const towardLight: Vec3 = [
    -VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY[0],
    -VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY[1],
    -VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY[2],
  ];
  assert.equal(rayHitsAabb(preset.expectedShadowPoint, towardLight, casterBounds), true,
    'the visible receiver point rays toward the light through the off-camera cuboid bounds');
});

test('off-camera sample bounds extend the same cascade fit passed to the viewer controller', () => {
  const scene = parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
  const bounds = deriveViewerCsmWorldCasterBounds(scene);
  assert.equal(bounds.status, 'ready');
  if (bounds.status !== 'ready') return;

  const camera = VIEWER_CSM_OFF_CAMERA_SAMPLE_PRESET.camera;
  const fit = fitPerspectiveCascadeToDirectionalLight(camera, VIEWER_CSM_OFF_CAMERA_SAMPLE_LIGHT_RAY, {
    width: 512,
    height: 512,
    nearDistance: 0.1,
    farDistance: 30,
    lightDepthPadding: 1,
  });
  const expanded = expandCascadeForCasterAabbs(fit, bounds.records);
  assert.equal(expanded.testedCasterCount, 2);
  assert.ok(expanded.includedCasterIndices.includes(1),
    'the off-camera cuboid projects a ray bundle into the camera slice');
  assert.equal(expanded.expanded, true);
  assert.ok(expanded.fit.lightSpaceBounds.minDepth < fit.lightSpaceBounds.minDepth,
    'the off-camera cuboid extends the fit toward incoming light-ray depth');
});
