import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { mat4 } from '../src/math.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import {
  viewerAttributeAwareLodSphere,
  viewerAttributeAwareLodTargets,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';

const VIEWER_FOV_RADIANS = Math.PI * 50 / 180;
const VIEWER_SLIDER_MIN = 1;
const VIEWER_SLIDER_MAX = 2048;

function viewerAutoFit(parsed: ReturnType<typeof parseAnimatedSceneGLB>, width: number, height: number) {
  const primitive = parsed.primitives[0]!;
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];

  // Mirror glb-viewer's calculateBounds: transform each primitive AABB corner
  // for every instance, then find the sphere enclosing all transformed corners.
  const localMinimum = [Infinity, Infinity, Infinity];
  const localMaximum = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < primitive.positions.length; i += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = primitive.positions[i + axis]!;
      localMinimum[axis] = Math.min(localMinimum[axis]!, value);
      localMaximum[axis] = Math.max(localMaximum[axis]!, value);
    }
  }
  for (const instance of parsed.scene.meshInstances) {
    const world = instance.node.worldMatrix;
    for (let corner = 0; corner < 8; corner += 1) {
      const x = (corner & 1) === 0 ? localMinimum[0]! : localMaximum[0]!;
      const y = (corner & 2) === 0 ? localMinimum[1]! : localMaximum[1]!;
      const z = (corner & 4) === 0 ? localMinimum[2]! : localMaximum[2]!;
      const point = [
        world[0]! * x + world[4]! * y + world[8]! * z + world[12]!,
        world[1]! * x + world[5]! * y + world[9]! * z + world[13]!,
        world[2]! * x + world[6]! * y + world[10]! * z + world[14]!,
      ];
      for (let axis = 0; axis < 3; axis += 1) {
        minimum[axis] = Math.min(minimum[axis]!, point[axis]!);
        maximum[axis] = Math.max(maximum[axis]!, point[axis]!);
      }
    }
  }
  const center = minimum.map((value, axis) => (value + maximum[axis]!) * 0.5);
  let radius = 0;
  for (let corner = 0; corner < 8; corner += 1) {
    const x = (corner & 1) === 0 ? minimum[0]! : maximum[0]!;
    const y = (corner & 2) === 0 ? minimum[1]! : maximum[1]!;
    const z = (corner & 4) === 0 ? minimum[2]! : maximum[2]!;
    radius = Math.max(radius, Math.hypot(x - center[0]!, y - center[1]!, z - center[2]!));
  }

  const aspect = width / height;
  const horizontalFov = 2 * Math.atan(Math.tan(VIEWER_FOV_RADIANS * 0.5) * aspect);
  const limitingHalfFov = Math.min(VIEWER_FOV_RADIANS, horizontalFov) * 0.5;
  const cameraDistance = radius / Math.sin(limitingHalfFov) * 1.35;
  const directionLength = Math.hypot(0.55, 0.42, 1);
  const eye = center.map((value, axis) =>
    value + [0.55, 0.42, 1][axis]! / directionLength * cameraDistance);
  const view = mat4.create();
  mat4.lookAt(view, new Float32Array(eye), new Float32Array(center), [0, 1, 0]);
  return { center, radius, view, nearPlane: Math.max(radius * 0.001, 0.001), width, height };
}

function modelView(view: Float32Array, world: Float32Array): Float32Array {
  const result = mat4.create();
  mat4.multiply(result, view, world);
  return result;
}

function sliderRangeFromPage(): { min: number; max: number; step: number; value: number } {
  const html = readFileSync(new URL('./browser/terra-glb-viewer-harness.html', import.meta.url), 'utf8');
  const match = html.match(/<input id="attribute-aware-lod-pixel-tolerance" type="range" min="(\d+)" max="(\d+)" step="(\d+)" value="(\d+)">/);
  assert.ok(match, 'viewer must expose the documented numeric pixel-tolerance range input');
  return { min: Number(match[1]), max: Number(match[2]), step: Number(match[3]), value: Number(match[4]) };
}

test('viewer LOD fixture reaches a reduced level within the actual auto-fit camera and public slider range', () => {
  const range = sliderRangeFromPage();
  assert.deepEqual(range, { min: VIEWER_SLIDER_MIN, max: VIEWER_SLIDER_MAX, step: 1, value: 2 });

  const parsed = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  assert.equal(parsed.primitives.length, 1);
  assert.equal(parsed.scene.meshInstances.length, 2);
  const primitive = parsed.primitives[0]!;
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const prepared = prepareAttributeAwareLods(input, {
    targetTriangleCounts: viewerAttributeAwareLodTargets(input.indices.length / 3),
  });
  assert.equal(prepared.status, 'prepared');
  assert.ok(prepared.levels.length > 1);

  const selectorSet = adaptAttributeAwareLodSet(prepared);
  const sphere = viewerAttributeAwareLodSphere(primitive.positions);
  // A landscape viewport with aspect >= 1 matches the viewer's vertical-FOV
  // limiting case. Height is also the selector's actual render-pixel height.
  const camera = viewerAutoFit(parsed, 800, 600);
  let selectedReduced: { instance: number; tolerance: number; levelIndex: number; errorPixels: number } | undefined;

  for (let instanceIndex = 0; instanceIndex < parsed.scene.meshInstances.length; instanceIndex += 1) {
    const instance = parsed.scene.meshInstances[instanceIndex]!;
    for (let tolerance = range.min; tolerance <= range.max; tolerance += range.step) {
      const result = new PerInstancePositionLodSelector().select(
        selectorSet,
        sphere,
        modelView(camera.view, instance.node.worldMatrix),
        {
          verticalFovRadians: VIEWER_FOV_RADIANS,
          viewportHeightPixels: camera.height,
          nearPlane: camera.nearPlane,
        },
        {
          pixelTolerance: tolerance,
          hysteresisPixels: Math.min(0.25, tolerance * 0.25),
        },
      );
      assert.ok(result.selection.screenSpaceErrorBound <= tolerance);
      if (result.selection.levelIndex > 0) {
        selectedReduced = {
          instance: instanceIndex,
          tolerance,
          levelIndex: result.selection.levelIndex,
          errorPixels: result.selection.screenSpaceErrorBound,
        };
        break;
      }
    }
    if (selectedReduced) break;
  }

  assert.ok(
    selectedReduced,
    'at least one fixture instance must select a reduced level at a tolerance exposed by the viewer slider',
  );
  assert.ok(selectedReduced.tolerance >= range.min && selectedReduced.tolerance <= range.max);
  assert.ok(selectedReduced.errorPixels <= selectedReduced.tolerance);

  // Exercise the public 1024/2048 px settings at several render-pixel heights.
  // This keeps the guarantee tied to the viewer's real viewport input: projected
  // error scales with height, so a fixed tolerance may choose a finer level
  // after a high-DPI or larger render target is used.
  for (const height of [600, 1024, 1440, 2048]) {
    const sizedCamera = viewerAutoFit(parsed, Math.ceil(height * 4 / 3), height);
    for (const tolerance of [1024, 2048]) {
      const results = parsed.scene.meshInstances.map((instance) =>
        new PerInstancePositionLodSelector().select(
          selectorSet,
          sphere,
          modelView(sizedCamera.view, instance.node.worldMatrix),
          {
            verticalFovRadians: VIEWER_FOV_RADIANS,
            viewportHeightPixels: sizedCamera.height,
            nearPlane: sizedCamera.nearPlane,
          },
          {
            pixelTolerance: tolerance,
            hysteresisPixels: Math.min(0.25, tolerance * 0.25),
          },
        ).selection,
      );
      for (const result of results) assert.ok(result.screenSpaceErrorBound <= tolerance);
      assert.ok(
        results.some((result) => result.levelIndex > 0),
        `fixture must reduce at tolerance ${tolerance}px for render height ${height}px`,
      );
    }
  }
});
