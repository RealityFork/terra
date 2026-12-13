import assert from 'node:assert/strict';
import test from 'node:test';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import {
  ViewerAttributeAwareLodSceneCache,
  type ViewerAttributeAwareLodGpuLevel,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-scene-cache.ts';
import { repackAttributeAwareLodSetForViewer, type RepackedViewerLodLevel } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { viewerAttributeAwareLodSphere, viewerAttributeAwareLodTargets } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';

interface MockBuffer {
  readonly size: number;
  destroyed: boolean;
  destroy(): void;
}
function mockDevice(): GPUDevice {
  const lost = new Promise<unknown>(() => {});
  return {
    limits: { maxBufferSize: 64 * 1024 * 1024 },
    lost,
    createBuffer(descriptor: { size: number }): GPUBuffer {
      const buffer: MockBuffer = { size: descriptor.size, destroyed: false, destroy() { this.destroyed = true; } };
      return buffer as unknown as GPUBuffer;
    },
    queue: { writeBuffer() {} },
    pushErrorScope() {},
    popErrorScope() { return Promise.resolve(null); },
  } as unknown as GPUDevice;
}

function identityView(): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  return matrix;
}

function select(
  selector: PerInstancePositionLodSelector,
  prepared: ReturnType<typeof adaptAttributeAwareLodSet>,
  sphere: ReturnType<typeof viewerAttributeAwareLodSphere>,
  view: Float32Array,
  world: Float32Array,
  height: number,
  pixelTolerance: number,
  hysteresisPixels = 0,
) {
  const modelView = new Float32Array(16);
  // Same camera-view × node-world matrix composition as the viewer.
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      modelView[column * 4 + row] =
        view[row]! * world[column * 4]! +
        view[4 + row]! * world[column * 4 + 1]! +
        view[8 + row]! * world[column * 4 + 2]! +
        view[12 + row]! * world[column * 4 + 3]!;
    }
  }
  return selector.select(
    prepared,
    sphere,
    modelView,
    { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: height, nearPlane: 0.1 },
    { pixelTolerance, hysteresisPixels },
  );
}

function viewerGeometryAt(
  selectedIndex: number,
  source: { readonly indexCount: number; readonly marker: string },
  uploaded: readonly ViewerAttributeAwareLodGpuLevel[],
): { readonly indexCount: number; readonly marker: string; readonly uploaded?: ViewerAttributeAwareLodGpuLevel } {
  if (selectedIndex === 0) return source;
  const level = uploaded[selectedIndex - 1];
  if (!level) throw new Error('selected reduced level has no uploaded GPU buffers');
  return { indexCount: level.indexCount, marker: 'cached LOD ' + (selectedIndex - 1), uploaded: level };
}

test('per-instance selection maps to matching scene-cache GPU buffers and remains safe across resize/hysteresis', async () => {
  const parsed = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  assert.equal(parsed.primitives.length, 1);
  assert.equal(parsed.scene.meshInstances.length, 2);
  const primitive = parsed.primitives[0]!;
  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  const preparedSet = prepareAttributeAwareLods(input, {
    targetTriangleCounts: viewerAttributeAwareLodTargets(input.indices.length / 3),
  });
  assert.equal(preparedSet.status, 'prepared');
  assert.deepEqual(preparedSet.levels.map((level) => level.triangleCount), [242, 228, 216, 204, 192]);
  assert.equal(preparedSet.levels.length, 5, 'the fixture must expose gradual reduced levels');
  const selectorSet = adaptAttributeAwareLodSet(preparedSet);
  const repacked = repackAttributeAwareLodSetForViewer(preparedSet);
  const cache = new ViewerAttributeAwareLodSceneCache(mockDevice());
  const lease = await cache.acquire(repacked.slice(1));
  const sphere = viewerAttributeAwareLodSphere(primitive.positions);
  const nearWorld = parsed.scene.meshInstances[0]!.node.worldMatrix;
  const farWorld = parsed.scene.meshInstances[1]!.node.worldMatrix;
  const view = identityView();
  const nearSelector = new PerInstancePositionLodSelector();
  const farSelector = new PerInstancePositionLodSelector();
  const nearSource = { indexCount: primitive.indices.length, marker: 'source geometry' };

  // At high DPI the near object reaches an intermediate level at 1024 px.
  // Both objects fit the coarsest level at the maximum viewer setting of 2048 px.
  const nearIntermediate = select(nearSelector, selectorSet, sphere, view, nearWorld, 1440, 1024);
  const farIntermediate = select(farSelector, selectorSet, sphere, view, farWorld, 1440, 1024);
  assert.ok(nearIntermediate.selection.levelIndex > 0);
  assert.ok(nearIntermediate.selection.levelIndex < farIntermediate.selection.levelIndex);
  assert.ok(nearIntermediate.selection.screenSpaceErrorBound <= 1024);
  const nearSelected = preparedSet.levels[nearIntermediate.selection.levelIndex]!;
  assert.equal(viewerGeometryAt(nearIntermediate.selection.levelIndex, nearSource, lease.levels).indexCount,
    nearSelected.indices.length);
  const nearAtMaxTolerance = select(nearSelector, selectorSet, sphere, view, nearWorld, 1440, 2048);
  const farAtMaxTolerance = select(farSelector, selectorSet, sphere, view, farWorld, 1440, 2048);
  assert.equal(nearAtMaxTolerance.selection.levelIndex, preparedSet.levels.length - 1);
  assert.ok(nearAtMaxTolerance.selection.screenSpaceErrorBound <= 2048);
  assert.equal(farAtMaxTolerance.selection.levelIndex, preparedSet.levels.length - 1);
  assert.ok(farAtMaxTolerance.selection.screenSpaceErrorBound <= 2048);
  assert.equal(viewerGeometryAt(farAtMaxTolerance.selection.levelIndex, nearSource, lease.levels).indexCount,
    preparedSet.levels.at(-1)!.indices.length);

  // Find a valid tolerance that gives the imported near/far nodes distinct levels.
  let tolerance: number | undefined;
  let nearSelection = select(nearSelector, selectorSet, sphere, view, nearWorld, 600, 1, 0);
  let farSelection = select(farSelector, selectorSet, sphere, view, farWorld, 600, 1, 0);
  for (let candidate = 0.05; candidate <= 1_000_000; candidate *= 1.12) {
    nearSelector.reset();
    farSelector.reset();
    const near = select(nearSelector, selectorSet, sphere, view, nearWorld, 600, candidate);
    const far = select(farSelector, selectorSet, sphere, view, farWorld, 600, candidate);
    if (near.selection.levelIndex < far.selection.levelIndex) {
      tolerance = candidate;
      nearSelection = near;
      farSelection = far;
      break;
    }
  }
  assert.notEqual(tolerance, undefined, 'sample instances must select different levels at a shared tolerance');
  assert.ok(nearSelection.selection.levelIndex < farSelection.selection.levelIndex);

  for (const result of [nearSelection, farSelection]) {
    const selectedLevel = preparedSet.levels[result.selection.levelIndex]!;
    const mapped = viewerGeometryAt(result.selection.levelIndex, nearSource, lease.levels);
    assert.equal(mapped.indexCount, selectedLevel.indices.length);
    assert.equal(mapped.indexCount / 3, result.selection.triangleCount);
    if (result.selection.levelIndex === 0) {
      assert.equal(mapped.marker, 'source geometry');
    } else {
      const expectedUpload = lease.levels[result.selection.levelIndex - 1]!;
      assert.equal(mapped.uploaded, expectedUpload);
      assert.equal(mapped.uploaded?.indexCount, selectedLevel.indices.length);
      assert.equal(mapped.uploaded?.triangleCount, selectedLevel.triangleCount);
      assert.equal(mapped.uploaded?.objectSpaceErrorBound, selectedLevel.objectSpaceErrorBound);
    }
    assert.ok(result.selection.screenSpaceErrorBound <= result.selection.pixelTolerance);
  }

  // Isolated hysteresis boundary: enter a coarser level, then retain it only
  // while its current viewport-projected error remains within tolerance.
  const farProbe = new PerInstancePositionLodSelector();
  const transitions: Array<{ index: number; pixels: number }> = [];
  for (let candidate = 0.01; candidate <= 1_000_000; candidate *= 1.12) {
    farProbe.reset();
    const result = select(farProbe, selectorSet, sphere, view, farWorld, 600, candidate);
    transitions.push({ index: result.selection.levelIndex, pixels: result.selection.screenSpaceErrorBound });
  }
  const intermediate = transitions.find((entry) => entry.index > 0 && entry.index < preparedSet.levels.length - 1);
  if (!intermediate) throw new Error('fixture needs an intermediate LOD for hysteresis regression');
  const intermediateError = intermediate.pixels;
  const hysteresis = Math.max(intermediateError * 0.1, 0.001);
  const boundaryTolerance = intermediateError + hysteresis * 0.5;
  const hystereticSelector = new PerInstancePositionLodSelector();
  const seededFine = select(hystereticSelector, selectorSet, sphere, view, farWorld, 600, 0.01);
  assert.equal(seededFine.selection.levelIndex, 0);
  const held = select(hystereticSelector, selectorSet, sphere, view, farWorld, 600, boundaryTolerance, hysteresis);
  const fresh = select(new PerInstancePositionLodSelector(), selectorSet, sphere, view, farWorld, 600, boundaryTolerance, hysteresis);
  assert.equal(held.selection.levelIndex, 0, 'existing finer level should wait until the coarsening entry threshold');
  assert.equal(fresh.selection.levelIndex, intermediate.index, 'fresh selector should immediately enter the candidate coarser level');
  assert.ok(held.selection.screenSpaceErrorBound <= boundaryTolerance);

  let resizeTolerance: number | undefined;
  let smallViewportIndex = -1;
  let largeViewportIndex = -1;
  for (let candidate = 0.01; candidate <= 1_000_000; candidate *= 1.12) {
    const small = select(new PerInstancePositionLodSelector(), selectorSet, sphere, view, farWorld, 600, candidate);
    const large = select(new PerInstancePositionLodSelector(), selectorSet, sphere, view, farWorld, 1200, candidate);
    if (small.selection.levelIndex > large.selection.levelIndex) {
      resizeTolerance = candidate;
      smallViewportIndex = small.selection.levelIndex;
      largeViewportIndex = large.selection.levelIndex;
      break;
    }
  }
  assert.notEqual(resizeTolerance, undefined, 'height resize should cross a screen-error threshold');
  const resizeSelector = new PerInstancePositionLodSelector();
  const smallViewport = select(resizeSelector, selectorSet, sphere, view, farWorld, 600, resizeTolerance!);
  assert.equal(smallViewport.selection.levelIndex, smallViewportIndex);
  const resized = select(resizeSelector, selectorSet, sphere, view, farWorld, 1200, resizeTolerance!);
  assert.equal(resized.selection.levelIndex, largeViewportIndex,
    'selector must recompute screen error using the resized viewport even with prior-level history');
  assert.ok(resized.selection.screenSpaceErrorBound <= resizeTolerance!);
  const resizedGeometry = viewerGeometryAt(resized.selection.levelIndex, nearSource, lease.levels);
  const resizedPrepared = preparedSet.levels[resized.selection.levelIndex]!;
  assert.equal(resizedGeometry.indexCount, resizedPrepared.indices.length);
  if (resized.selection.levelIndex > 0) {
    assert.equal(resizedGeometry.uploaded, lease.levels[resized.selection.levelIndex - 1]);
  }

  const nearPlaneWorld = new Float32Array(nearWorld);
  nearPlaneWorld[14] = -(sphere.radius + 0.05);
  const farLevelBefore = farSelector.select(
    selectorSet, sphere, farWorld,
    { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: 600, nearPlane: 0.1 },
    { pixelTolerance: tolerance! },
  ).selection.levelIndex;
  const nearPlane = select(nearSelector, selectorSet, sphere, view, nearPlaneWorld, 600, tolerance!, 0.25);
  assert.equal(nearPlane.selection.levelIndex, 0);
  assert.equal(nearPlane.selection.nearPlaneUnbounded, true);
  assert.equal(viewerGeometryAt(0, nearSource, lease.levels).marker, 'source geometry');
  assert.equal(farSelector.select(
    selectorSet, sphere, farWorld,
    { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: 600, nearPlane: 0.1 },
    { pixelTolerance: tolerance! },
  ).selection.levelIndex, farLevelBefore, 'near-plane fallback on one instance must not affect another selector');

  lease.release();
  cache.dispose();
});
