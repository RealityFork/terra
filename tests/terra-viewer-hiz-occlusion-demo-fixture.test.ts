import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  createViewerHiZOcclusionDemoCamera,
  createViewerHiZOcclusionDemoGlb,
  VIEWER_HIZ_OCCLUSION_DEMO_EXPECTED,
} from './support/terra/fixtures/viewer-hiz-occlusion-demo-fixture.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { projectViewerHiZAabb } from '../src/terra/viewer/geometry/viewer-hiz-projection.ts';
import { evaluateViewerHiZOcclusion, type ViewerHiZDepthLevel } from '../src/terra/viewer/geometry/viewer-hiz-occlusion.ts';

/** CPU-only synthetic depth pattern; this does not claim real GLB raster/GPU culling validation. */
function makePyramid(width: number, height: number, rect: { minX: number; minY: number; maxX: number; maxY: number }, depth: number): ViewerHiZDepthLevel[] {
  const levels: ViewerHiZDepthLevel[] = [];
  let levelWidth = width;
  let levelHeight = height;
  let data = new Float32Array(width * height);
  data.fill(1);
  const x0 = Math.ceil(rect.minX + 4);
  const y0 = Math.ceil(rect.minY + 4);
  const x1 = Math.floor(rect.maxX - 4);
  const y1 = Math.floor(rect.maxY - 4);
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) data[y * width + x] = depth;
  }
  levels.push({ width, height, data });
  while (levelWidth > 1 || levelHeight > 1) {
    const nextWidth = Math.max(1, Math.ceil(levelWidth / 2));
    const nextHeight = Math.max(1, Math.ceil(levelHeight / 2));
    const next = new Float32Array(nextWidth * nextHeight);
    for (let y = 0; y < nextHeight; y += 1) {
      for (let x = 0; x < nextWidth; x += 1) {
        let maximum = 0;
        for (let oy = 0; oy < 2; oy += 1) {
          for (let ox = 0; ox < 2; ox += 1) {
            const sx = x * 2 + ox;
            const sy = y * 2 + oy;
            if (sx < levelWidth && sy < levelHeight) maximum = Math.max(maximum, data[sy * levelWidth + sx]!);
          }
        }
        next[y * nextWidth + x] = maximum;
      }
    }
    levelWidth = nextWidth;
    levelHeight = nextHeight;
    data = next;
    levels.push({ width: levelWidth, height: levelHeight, data });
  }
  return levels;
}

test('generated Hi-Z sample imports as one broad opaque occluder, one hidden target, and two shared-mesh side instances', () => {
  const imported = parseStaticSceneGLB(createViewerHiZOcclusionDemoGlb());
  assert.equal(imported.scene.meshInstances.length, 4);
  assert.equal(imported.primitives.length, 3);
  assert.equal(imported.materials.length, 3);
  assert.deepEqual(imported.scene.meshInstances.map((instance) => instance.node.name), [
    'Occluder · red',
    'Occluded target · green',
    'Left visible target · blue',
    'Right visible target · blue',
  ]);
  assert.deepEqual(imported.scene.meshInstances.map((instance) => instance.meshIndex), [0, 1, 2, 2]);
  assert.ok(imported.materials.every((material) => material.alphaMode === 'OPAQUE'));
  assert.equal(imported.materials[0]!.doubleSided, true, 'the depth occluder must not depend on face-winding convention');

  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 2 });
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const update = adapter.updateWorldBounds();
  assert.equal(update.state, 'ready');
  if (update.state !== 'ready') return;
  assert.equal(update.commands.length, VIEWER_HIZ_OCCLUSION_DEMO_EXPECTED.clusterCommands);

  const camera = createViewerHiZOcclusionDemoCamera();
  const projectedByName = new Map<string, ReturnType<typeof projectViewerHiZAabb>>();
  for (const command of update.commands) {
    const name = imported.scene.getNode(command.nodeIndex)!.name;
    projectedByName.set(name, projectViewerHiZAabb(command.bounds, camera.clipFromWorld, {
      viewportWidth: camera.viewportWidth,
      viewportHeight: camera.viewportHeight,
      jitterMarginPixels: 1,
    }));
  }
  const occluder = projectedByName.get('Occluder · red')!;
  const hidden = projectedByName.get('Occluded target · green')!;
  const left = projectedByName.get('Left visible target · blue')!;
  const right = projectedByName.get('Right visible target · blue')!;
  assert.equal(occluder.state, 'projected');
  assert.equal(hidden.state, 'projected');
  assert.equal(left.state, 'projected');
  assert.equal(right.state, 'projected');
  if (occluder.state !== 'projected' || hidden.state !== 'projected' ||
      left.state !== 'projected' || right.state !== 'projected') return;

  assert.ok(hidden.bounds.minX > occluder.bounds.minX + 32 && hidden.bounds.maxX < occluder.bounds.maxX - 32);
  assert.ok(hidden.bounds.minY > occluder.bounds.minY + 32 && hidden.bounds.maxY < occluder.bounds.maxY - 32);
  assert.ok(left.bounds.maxX < occluder.bounds.minX - 32);
  assert.ok(right.bounds.minX > occluder.bounds.maxX + 32);
  assert.ok(hidden.bounds.nearestDepth > occluder.bounds.nearestDepth + 1e-4);

  const pyramid = makePyramid(camera.viewportWidth, camera.viewportHeight, occluder.bounds, occluder.bounds.nearestDepth + 0.0002);
  const candidates = [occluder, hidden, left, right].map((value) =>
    value.state === 'projected' ? value.bounds : null);
  const visible = evaluateViewerHiZOcclusion(
    camera.viewportWidth,
    camera.viewportHeight,
    pyramid,
    candidates,
    { depthBias: 1e-5 },
  );
  assert.deepEqual(visible.map((entry) => entry.visible), [true, false, true, true]);
  assert.deepEqual(visible.map((entry) => entry.reason), ['depth-visible', 'occluded', 'depth-visible', 'depth-visible']);
});
