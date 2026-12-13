import assert from 'node:assert/strict';
import test from 'node:test';
import { ViewerLodDiagnosticCache } from '../src/terra/viewer/geometry/viewer-lod-diagnostic-cache.ts';

function identity(): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  return matrix;
}

test('diagnostic cache hits only for exact prepared identity and equivalent selection values', () => {
  const cache = new ViewerLodDiagnosticCache<{ levelIndex: number }>();
  const prepared = {};
  const matrix = identity();
  const sphere = { center: [0, 0, -20] as [number, number, number], radius: 3 };
  const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 1440, nearPlane: 0.1 };
  const options = { pixelTolerance: Number.MAX_SAFE_INTEGER };
  let computes = 0;
  let activePrepared = prepared;
  const compute = () => ({ levelIndex: ++computes });

  const first = cache.getOrCompute(prepared, sphere, matrix, camera, options, compute);
  assert.equal(first.levelIndex, 1);
  assert.equal(cache.lastHit, false);
  const equalObjects = cache.getOrCompute(
    prepared,
    { center: [0, 0, -20], radius: 3 },
    identity(),
    { ...camera },
    { ...options },
    compute,
  );
  assert.equal(equalObjects, first);
  assert.equal(cache.lastHit, true);
  assert.equal(computes, 1);

  const missAndHit = (): void => {
    const value = cache.getOrCompute(activePrepared, sphere, matrix, camera, options, compute);
    assert.equal(cache.lastHit, false);
    assert.equal(value.levelIndex, computes);
    const hit = cache.getOrCompute(activePrepared, sphere, matrix, camera, options, compute);
    assert.equal(cache.lastHit, true);
    assert.equal(hit, value);
    assert.equal(computes, value.levelIndex);
  };

  activePrepared = {};
  const afterPreparedChange = cache.getOrCompute(activePrepared, sphere, matrix, camera, options, compute);
  assert.equal(cache.lastHit, false);
  assert.equal(afterPreparedChange.levelIndex, computes);
  assert.equal(cache.getOrCompute(activePrepared, sphere, matrix, camera, options, compute), afterPreparedChange);
  assert.equal(cache.lastHit, true);

  // Every affine matrix component that may vary must invalidate the entry.
  for (const component of [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]) {
    matrix[component] += 0.01;
    missAndHit();
  }
  for (const axis of [0, 1, 2] as const) {
    sphere.center[axis] += 0.25;
    missAndHit();
  }
  sphere.radius += 0.5;
  missAndHit();

  camera.verticalFovRadians += 0.01;
  missAndHit();
  camera.viewportHeightPixels += 1;
  missAndHit();
  camera.nearPlane += 0.01;
  missAndHit();
  options.pixelTolerance = 1024;
  missAndHit();
  options.hysteresisPixels = 0.25;
  missAndHit();

  cache.clear();
  const afterClear = cache.getOrCompute(activePrepared, sphere, matrix, camera, options, compute);
  assert.equal(cache.lastHit, false);
  assert.equal(afterClear.levelIndex, computes);
  assert.equal(cache.hitCount, 0);
  assert.equal(cache.missCount, 1);
});

test('invalid keys and failed computations cannot return or preserve stale diagnostics', () => {
  const cache = new ViewerLodDiagnosticCache<number>();
  const prepared = {};
  const matrix = identity();
  const sphere = { center: [0, 0, -10] as [number, number, number], radius: 1 };
  const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 720, nearPlane: 0.1 };
  const options = { pixelTolerance: 2 };
  let computes = 0;
  const base = () => cache.getOrCompute(prepared, sphere, matrix, camera, options, () => ++computes);
  assert.equal(base(), 1);

  const projective = identity();
  projective[3] = 0.1;
  assert.throws(
    () => cache.getOrCompute(prepared, sphere, projective, camera, options, () => ++computes),
    /must be affine/,
  );
  assert.equal(computes, 1);
  assert.equal(base(), 1, 'an invalid call does not corrupt a still-valid prior key');
  assert.equal(cache.lastHit, true);

  matrix[12] = 2;
  assert.throws(
    () => cache.getOrCompute(prepared, sphere, matrix, camera, options, () => { throw new Error('diagnostic failed'); }),
    /diagnostic failed/,
  );
  assert.equal(cache.lastHit, false);
  assert.equal(base(), 2, 'failed recomputation invalidates the old cached key');
  assert.equal(cache.lastHit, false);
  assert.equal(computes, 2);
});
