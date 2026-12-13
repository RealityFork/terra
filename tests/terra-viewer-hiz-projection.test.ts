import assert from 'node:assert/strict';
import test from 'node:test';
import { buildViewerHiZDepthPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';
import { evaluateViewerHiZOcclusion } from '../src/terra/viewer/geometry/viewer-hiz-occlusion.ts';
import {
  projectViewerHiZAabb,
  projectedViewerHiZCandidate,
  type ViewerHiZWorldAabb,
} from '../src/terra/viewer/geometry/viewer-hiz-projection.ts';

function perspective(near = 0.1, far = 100, aspect = 2): Float32Array {
  const f = 1;
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far / (near - far), -1,
    0, 0, far * near / (near - far), 0,
  ]);
}

function box(min: readonly number[], max: readonly number[]): ViewerHiZWorldAabb {
  return { min, max };
}

test('projects a perspective AABB into conservative pixel bounds and nearest forward-Z', () => {
  const projection = perspective();
  const bounds = projectViewerHiZAabb(
    box([-0.5, -0.5, -10], [0.5, 0.5, -8]),
    projection,
    { viewportWidth: 200, viewportHeight: 100 },
  );
  assert.equal(bounds.state, 'projected');
  if (bounds.state !== 'projected') return;
  assert.ok(bounds.bounds.minX < 96.875);
  assert.ok(bounds.bounds.maxX > 103.125);
  assert.ok(bounds.bounds.minY < 46.875);
  assert.ok(bounds.bounds.maxY > 53.125);
  const exactNearest = (100 / (0.1 - 100) * -8 + (100 * 0.1 / (0.1 - 100))) / 8;
  assert.ok(bounds.bounds.nearestDepth <= exactNearest);
  assert.ok(bounds.bounds.nearestDepth >= 0 && bounds.bounds.nearestDepth < 1);
  assert.equal(bounds.bounds.crossesNearPlane, false);
});

test('fail-opens for near/far crossings, non-positive clip w, and viewport escapes', () => {
  const projection = perspective();
  const near = projectViewerHiZAabb(box([-0.01, -0.01, -0.2], [0.01, 0.01, -0.05]), projection, {
    viewportWidth: 64, viewportHeight: 64,
  });
  assert.deepEqual(near, { state: 'fail-open', visible: true, reason: 'near-plane' });

  const behind = projectViewerHiZAabb(box([-0.01, -0.01, 0.2], [0.01, 0.01, 0.4]), projection, {
    viewportWidth: 64, viewportHeight: 64,
  });
  assert.deepEqual(behind, { state: 'fail-open', visible: true, reason: 'clip-w' });

  const far = projectViewerHiZAabb(box([-0.01, -0.01, -120], [0.01, 0.01, -110]), projection, {
    viewportWidth: 64, viewportHeight: 64,
  });
  assert.deepEqual(far, { state: 'fail-open', visible: true, reason: 'far-plane' });

  const offscreen = projectViewerHiZAabb(box([30, -0.1, -5], [31, 0.1, -4]), projection, {
    viewportWidth: 64, viewportHeight: 64,
  });
  assert.deepEqual(offscreen, { state: 'fail-open', visible: true, reason: 'outside-viewport' });
});

test('jitter margin is explicit and can turn edge bounds into a fail-open viewport result', () => {
  const projection = perspective(0.1, 100, 1);
  const centered = projectViewerHiZAabb(box([-0.2, -0.2, -4], [0.2, 0.2, -3]), projection, {
    viewportWidth: 100, viewportHeight: 100, jitterMarginPixels: 2,
  });
  assert.equal(centered.state, 'projected');
  if (centered.state === 'projected') {
    assert.ok(centered.bounds.minX <= 45);
    assert.ok(centered.bounds.maxX >= 55);
    assert.ok(centered.bounds.minY <= 45);
    assert.ok(centered.bounds.maxY >= 55);
  }

  const edge = projectViewerHiZAabb(box([1.5, -0.1, -2], [1.8, 0.1, -1.5]), projection, {
    viewportWidth: 100, viewportHeight: 100, jitterMarginPixels: 1,
  });
  assert.deepEqual(edge, { state: 'fail-open', visible: true, reason: 'outside-viewport' });
});

test('rejects malformed input, bad viewport, and unstable clip-w cancellation', () => {
  const projection = perspective();
  assert.deepEqual(projectViewerHiZAabb(box([0, 0, 0], [1, 1, 1]), projection, {
    viewportWidth: 0, viewportHeight: 10,
  }), { state: 'fail-open', visible: true, reason: 'invalid-viewport' });
  assert.deepEqual(projectViewerHiZAabb(box([2, 0, -2], [1, 1, -1]), projection, {
    viewportWidth: 64, viewportHeight: 64,
  }), { state: 'fail-open', visible: true, reason: 'invalid-input' });
  const badMatrix = new Float32Array(projection);
  badMatrix[0] = Number.NaN;
  assert.deepEqual(projectViewerHiZAabb(box([-0.1, -0.1, -2], [0.1, 0.1, -1]), badMatrix, {
    viewportWidth: 64, viewportHeight: 64,
  }), { state: 'fail-open', visible: true, reason: 'invalid-input' });

  const cancellation = new Float32Array(16);
  cancellation[0] = 1;
  cancellation[5] = 1;
  cancellation[10] = 1;
  cancellation[3] = 1e20;
  cancellation[7] = -1e20;
  assert.deepEqual(projectViewerHiZAabb(box([1e20, 1e20, 0.2], [1e20, 1e20, 0.3]), cancellation, {
    viewportWidth: 16, viewportHeight: 16,
  }), { state: 'fail-open', visible: true, reason: 'clip-w' });
});

test('Float32 clip evaluation at every AABB corner remains inside projected bounds', () => {
  let seed = 0x45a2d71b;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x1_0000_0000;
  };
  const matrix = perspective(0.1, 100, 1.4);
  matrix[4] = Math.fround(0.025);
  matrix[1] = Math.fround(-0.017);
  matrix[12] = Math.fround(0.006);
  for (let sample = 0; sample < 120; sample += 1) {
    const centerX = (random() - 0.5) * 1.2;
    const centerY = (random() - 0.5) * 0.8;
    const depth = 2 + random() * 20;
    const radius = 0.01 + random() * 0.08;
    const aabb = box(
      [centerX - radius, centerY - radius, -depth - radius],
      [centerX + radius, centerY + radius, -depth + radius],
    );
    const result = projectViewerHiZAabb(aabb, matrix, { viewportWidth: 512, viewportHeight: 512 });
    if (result.state !== 'projected') continue;
    let observedNearest = Number.POSITIVE_INFINITY;
    for (let corner = 0; corner < 8; corner += 1) {
      const point = [
        Math.fround(corner & 1 ? aabb.max[0]! : aabb.min[0]!),
        Math.fround(corner & 2 ? aabb.max[1]! : aabb.min[1]!),
        Math.fround(corner & 4 ? aabb.max[2]! : aabb.min[2]!),
        1,
      ];
      const clip: number[] = [];
      for (let row = 0; row < 4; row += 1) {
        let value = 0;
        for (let column = 0; column < 4; column += 1) {
          value = Math.fround(value + Math.fround(matrix[column * 4 + row]! * point[column]!));
        }
        clip.push(value);
      }
      assert.ok(clip[3]! > 0);
      const pixelX = (clip[0]! / clip[3]! * 0.5 + 0.5) * 512;
      const pixelY = (0.5 - clip[1]! / clip[3]! * 0.5) * 512;
      assert.ok(pixelX >= result.bounds.minX && pixelX <= result.bounds.maxX);
      assert.ok(pixelY >= result.bounds.minY && pixelY <= result.bounds.maxY);
      observedNearest = Math.min(observedNearest, clip[2]! / clip[3]!);
    }
    assert.ok(result.bounds.nearestDepth <= observedNearest + 1e-7);
  }
});

test('projected candidates connect to the CPU Hi-Z predicate without shrinking projected coverage', () => {
  const projection = perspective(0.1, 100, 1);
  const farBounds = projectViewerHiZAabb(box([-0.1, -0.1, -10], [0.1, 0.1, -8]), projection, {
    viewportWidth: 64, viewportHeight: 64,
  });
  const nearBounds = projectViewerHiZAabb(box([-0.1, -0.1, -2], [0.1, 0.1, -1.5]), projection, {
    viewportWidth: 64, viewportHeight: 64,
  });
  assert.equal(farBounds.state, 'projected');
  assert.equal(nearBounds.state, 'projected');

  const depth = new Float32Array(64 * 64).fill(Math.fround(0.95));
  const levels = buildViewerHiZDepthPyramid(64, 64, depth);
  const results = evaluateViewerHiZOcclusion(64, 64, levels, [
    projectedViewerHiZCandidate(farBounds),
    projectedViewerHiZCandidate(nearBounds),
  ]);
  assert.deepEqual(results.map((result) => result.visible), [false, true]);
});
