import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerMorphBoundsController } from '../src/terra/viewer/animation/viewer-morph-bounds-controller.ts';
import {
  createViewerMorphBoundsUpdater,
  type ViewerMorphBoundsUpdater,
} from '../src/terra/viewer/animation/viewer-morph-bounds.ts';

function identity(): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

test('NaN returned bounds become infinite for the current frame and do not leak stale or NaN extents', () => {
  const base = createViewerMorphBoundsUpdater({
    positions: new Float32Array([0, 0, 0, 1, 1, 1]),
    targets: [new Float32Array([1, 0, 0, 0, 1, 0])],
  });
  let returnNaN = true;
  const updater: ViewerMorphBoundsUpdater = {
    vertexCount: base.vertexCount,
    targetCount: base.targetCount,
    persistentCpuBytes: base.persistentCpuBytes,
    get bounds() { return base.bounds; },
    update(weights, world) {
      if (returnNaN) {
        const valid = base.update(weights, world);
        return {
          local: valid.local,
          world: {
            min: new Float64Array([Number.NaN, 0, 0]),
            max: new Float64Array([1, 1, 1]),
          },
        };
      }
      return base.update(weights, world);
    },
  };
  const controller = createViewerMorphBoundsController([{ id: 'instance', updater }]);
  const input = [{ weights: new Float32Array([0.5]), meshWorldMatrix: identity() }];

  const failed = controller.update(input);
  assert.equal(failed.failOpen, true);
  assert.match(failed.reason ?? '', /non-finite or inverted world AABB/);
  assert.equal(failed.instances[0]!.unbounded, true);
  for (let axis = 0; axis < 3; axis += 1) {
    assert.equal(failed.instances[0]!.bounds.min[axis], -Infinity);
    assert.equal(failed.instances[0]!.bounds.max[axis], Infinity);
    assert.equal(failed.bounds.min[axis], -Infinity);
    assert.equal(failed.bounds.max[axis], Infinity);
    assert.equal(Number.isNaN(failed.instances[0]!.bounds.min[axis]), false);
    assert.equal(Number.isNaN(failed.instances[0]!.bounds.max[axis]), false);
  }

  returnNaN = false;
  const recovered = controller.update(input);
  assert.equal(recovered.failOpen, false);
  assert.equal(recovered.reason, undefined);
  assert.equal(recovered.instances[0]!.unbounded, false);
  assert.ok(Number.isFinite(recovered.instances[0]!.bounds.min[0]));
  assert.ok(Number.isFinite(recovered.instances[0]!.bounds.max[0]));
  assert.ok(Number.isFinite(recovered.bounds.min[0]));
  assert.ok(Number.isFinite(recovered.bounds.max[0]));
});
