import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraPatchGiCpuTemporalAccumulator,
  createTerraPatchGiTemporalSignature,
} from '../src/terra/gi/patch/patch-gi-temporal.ts';
import type { TerraDiffusePatch, TerraGiTriangle } from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const patch: TerraDiffusePatch = {
  center: [0, 0, 0], area: 1, normal: [0, 1, 0],
  albedo: [0.8, 0.7, 0.6], radiance: [1, 0.5, 0.25],
};
const wall = (x: number): TerraGiTriangle[] => [{
  a: [x, 0, -1], b: [x, 2, -1], c: [x, 1, 1],
}];

function signature(blockers: readonly TerraGiTriangle[] = wall(3), sourceValues = [0, 2, 0, 10, 10, 10]): Float32Array {
  return createTerraPatchGiTemporalSignature({ patches: [patch], blockers, sourceValues });
}

test('unchanged patch scene/source accumulates bounded history', () => {
  const history = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.5, maxPatches: 2 });
  const a = history.accumulate(new Float32Array([1, 0.5, 0.25]), signature());
  const b = history.accumulate(new Float32Array([0.5, 0.5, 0.5]), signature());

  assert.equal(a.usedHistory, false);
  assert.deepEqual([...a.radiance], [1, 0.5, 0.25]);
  assert.equal(b.usedHistory, true);
  assert.deepEqual([...b.radiance], [0.75, 0.5, 0.375]);
});

test('moving a wall invalidates prior bright history and cannot leave a ghost', () => {
  const history = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.9, maxPatches: 2 });
  const oldWall = history.accumulate(new Float32Array([8, 4, 2]), signature(wall(3)));
  const movedWall = history.accumulate(new Float32Array([0.25, 0.5, 0.75]), signature(wall(9)));

  assert.equal(oldWall.usedHistory, false);
  assert.equal(movedWall.usedHistory, false);
  assert.deepEqual([...movedWall.radiance], [0.25, 0.5, 0.75]);
});

test('moving or changing the emitter invalidates history even when topology is fixed', () => {
  const history = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.8, maxPatches: 2 });
  history.accumulate(new Float32Array([5, 5, 5]), signature(wall(3), [0, 2, 0, 10, 10, 10]));
  const movedLight = history.accumulate(
    new Float32Array([1, 2, 3]),
    signature(wall(3), [4, 2, 0, 10, 10, 10]),
  );

  assert.equal(movedLight.usedHistory, false);
  assert.deepEqual([...movedLight.radiance], [1, 2, 3]);
});

test('explicit invalidation rejects history without changing the supplied current frame', () => {
  const history = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.6, maxPatches: 2 });
  history.accumulate(new Float32Array([9, 9, 9]), signature());
  history.invalidate();
  const result = history.accumulate(new Float32Array([0.1, 0.2, 0.3]), signature());

  assert.equal(result.usedHistory, false);
  assert.deepEqual([...result.radiance], [Math.fround(0.1), Math.fround(0.2), Math.fround(0.3)]);
});

test('signature snapshot is Float32 exact, changes for patch/material/blocker/source data and is bounded', () => {
  const base = signature();
  assert.deepEqual(signature(), base);
  assert.notDeepEqual(signature(wall(3.001)), base, 'blocker movement is observed after Float32 conversion');
  assert.notDeepEqual(signature(wall(3), [0, 2, 0, 10, 11, 10]), base, 'source intensity is included');
  assert.throws(() => createTerraPatchGiTemporalSignature({
    patches: Array.from({ length: 129 }, () => patch),
    blockers: [],
    sourceValues: [],
  }), /patch count/);
  assert.throws(() => createTerraPatchGiTemporalSignature({
    patches: [patch],
    blockers: Array.from({ length: 257 }, () => wall(1)[0]!),
    sourceValues: [],
  }), /blocker count/);
  assert.equal(createTerraPatchGiTemporalSignature({
    patches: [patch], blockers: [], sourceValues: Array.from({ length: 64 }, (_, index) => index),
  }).length > 64, true, 'signature accepts the bounded eight-light source payload');
  assert.throws(() => createTerraPatchGiTemporalSignature({
    patches: [patch], blockers: [], sourceValues: Array.from({ length: 65 }, (_, index) => index),
  }), /at most 64/);
});

test('CPU accumulator rejects malformed, non-finite, and out-of-range data', () => {
  const history = createTerraPatchGiCpuTemporalAccumulator({ maxPatches: 2 });
  const sig = signature();
  assert.throws(() => history.accumulate(new Float32Array([1, 2]), sig), /RGB triples/);
  assert.throws(() => history.accumulate(new Float32Array([Number.NaN, 0, 0]), sig), /finite/);
  assert.throws(() => history.accumulate(new Float32Array([1_270_001, 0, 0]), sig), /supported ranges/);
  const multiPatchHistory = createTerraPatchGiCpuTemporalAccumulator({ maxPatches: 3 });
  assert.equal(multiPatchHistory.accumulate(new Float32Array([10_001, 0, 0]), sig).radiance[0], 10_001,
    'patch sums may exceed a single source patch radiance cap when multiple sources fit the budget');
  assert.throws(() => history.accumulate(new Float32Array([1, 0, 0]), new Float32Array([1, Number.POSITIVE_INFINITY, 0])), /finite/);
  assert.throws(() => createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 1 }), /historyWeight/);
});
