import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerMorphBoundsUpdater, ViewerMorphBoundsError } from '../src/terra/viewer/animation/viewer-morph-bounds.ts';

function transform(matrix: ArrayLike<number>, x: number, y: number, z: number): [number, number, number] {
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

function applyMorph(
  positions: Float32Array,
  targets: readonly Float32Array[],
  weights: Float32Array,
): Float32Array {
  const output = positions.slice();
  for (let target = 0; target < targets.length; target += 1) {
    const delta = targets[target]!;
    for (let value = 0; value < output.length; value += 1) {
      output[value] += delta[value]! * weights[target]!;
    }
  }
  return output;
}

function assertContains(box: { min: ArrayLike<number>; max: ArrayLike<number> }, x: number, y: number, z: number, label: string): void {
  const actual = [x, y, z];
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(box.min[axis]! <= actual[axis]!, label + ' below min axis ' + axis);
    assert.ok(box.max[axis]! >= actual[axis]!, label + ' above max axis ' + axis);
  }
}

function randomAffine(random: () => number): Float32Array {
  return new Float32Array([
    (random() < 0.5 ? -1 : 1) * (0.3 + random() * 2), (random() - 0.5) * 0.4, (random() - 0.5) * 0.4, 0,
    (random() - 0.5) * 0.5, (random() < 0.5 ? -1 : 1) * (0.3 + random() * 2), (random() - 0.5) * 0.4, 0,
    (random() - 0.5) * 0.5, (random() - 0.5) * 0.5, (random() < 0.5 ? -1 : 1) * (0.3 + random() * 2), 0,
    (random() - 0.5) * 4, (random() - 0.5) * 4, (random() - 0.5) * 4, 1,
  ]);
}

test('signed morph weights swap target intervals and cover exact local/world displaced vertices', () => {
  const positions = new Float32Array([
    -1, 0, 0,
    2, 1, 0,
    0, -2, 1,
  ]);
  const targets = [
    new Float32Array([
      1, 0, 0,
      -2, 1, 0,
      0.5, -1, 0,
    ]),
    new Float32Array([
      4, -2, 0,
      -1, 2, 0,
      0, 3, -1,
    ]),
  ];
  const weights = new Float32Array([0.5, -1.25]);
  const world = new Float32Array([
    -1.5, 0.1, 0, 0,
    0.2, 2, 0.05, 0,
    0, 0.1, 0.75, 0,
    3, -4, 2, 1,
  ]);
  const updater = createViewerMorphBoundsUpdater({ positions, targets });
  assert.equal(updater.vertexCount, 3);
  assert.equal(updater.targetCount, 2);
  assert.equal(updater.persistentCpuBytes, (27 + 6 * targets.length) * 8);

  const result = updater.update(weights, world);
  const morphed = applyMorph(positions, targets, weights);
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    const x = morphed[vertex * 3]!;
    const y = morphed[vertex * 3 + 1]!;
    const z = morphed[vertex * 3 + 2]!;
    assertContains(result.local, x, y, z, 'local vertex ' + vertex);
    assertContains(result.world, ...transform(world, x, y, z), 'world vertex ' + vertex);
  }
  assert.ok(result.local.min[0]! < -7, 'negative weight should use the target maximum for the lower bound');
  assert.ok(result.local.max[0]! > 3.7, 'signed interval combination should retain the upper extreme');
});

test('random signed multi-target deltas remain inside local and transformed AABBs', () => {
  let seed = 0x13ac791;
  const random = () => {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    return seed / 0x1_0000_0000;
  };
  for (let trial = 0; trial < 50; trial += 1) {
    const vertexCount = 3 + Math.floor(random() * 15);
    const targetCount = 1 + Math.floor(random() * 5);
    const positions = new Float32Array(vertexCount * 3);
    for (let index = 0; index < positions.length; index += 1) positions[index] = (random() - 0.5) * 20;
    const targets = Array.from({ length: targetCount }, () => {
      const delta = new Float32Array(vertexCount * 3);
      for (let index = 0; index < delta.length; index += 1) delta[index] = (random() - 0.5) * 3;
      return delta;
    });
    const weights = new Float32Array(targetCount);
    for (let index = 0; index < targetCount; index += 1) weights[index] = (random() - 0.5) * 4;
    const world = randomAffine(random);
    const sourceSnapshot = [positions.slice(), ...targets.map((target) => target.slice())];
    const updater = createViewerMorphBoundsUpdater({ positions, targets });
    const result = updater.update(weights, world);
    const morphed = applyMorph(positions, targets, weights);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const x = morphed[vertex * 3]!;
      const y = morphed[vertex * 3 + 1]!;
      const z = morphed[vertex * 3 + 2]!;
      assertContains(result.local, x, y, z, 'trial ' + trial + ' local vertex ' + vertex);
      assertContains(result.world, ...transform(world, x, y, z), 'trial ' + trial + ' world vertex ' + vertex);
    }
    assert.deepEqual(positions, sourceSnapshot[0]);
    for (let target = 0; target < targetCount; target += 1) {
      assert.deepEqual(targets[target], sourceSnapshot[target + 1]);
    }
  }
});

test('updates reuse boxes and input/cap/overflow violations throw for fail-open handling', () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const target = new Float32Array([1, 0, 0, 2, 0, 0, 0, 3, 0]);
  const updater = createViewerMorphBoundsUpdater({ positions, targets: [target] });
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const first = updater.update(new Float32Array([0.5]), identity);
  const localMin = first.local.min;
  const worldMax = first.world.max;
  const second = updater.update(new Float32Array([-2]), identity);
  assert.equal(second, first);
  assert.equal(second.local.min, localMin);
  assert.equal(second.world.max, worldMax);
  assert.notDeepEqual([...second.local.min, ...second.local.max], [0, 0, 0, 2, 3, 0]);

  assert.throws(() => updater.update(new Float32Array([]), identity), ViewerMorphBoundsError);
  assert.throws(() => updater.update(new Float32Array([17]), identity), ViewerMorphBoundsError);
  assert.throws(() => createViewerMorphBoundsUpdater({ positions, targets: [new Float32Array(3)] }), ViewerMorphBoundsError);
  assert.throws(() => createViewerMorphBoundsUpdater({ positions: new Float32Array([1e7, 0, 0]), targets: [] }), ViewerMorphBoundsError);
  assert.throws(() => createViewerMorphBoundsUpdater({ positions, targets: [new Float32Array([0, 0, 0, 0, Infinity, 0, 0, 0, 0])] }), ViewerMorphBoundsError);
  assert.throws(() => createViewerMorphBoundsUpdater({ positions, targets: [] }, { maxAbsWeight: NaN }), ViewerMorphBoundsError);
  const projective = identity.slice();
  projective[3] = 0.25;
  assert.throws(() => updater.update(new Float32Array([0]), projective), ViewerMorphBoundsError);

  const hugePosition = new Float32Array([3e35, 3e35, 3e35]);
  const hugeTarget = new Float32Array([3e35, 3e35, 3e35]);
  const overflow = createViewerMorphBoundsUpdater(
    { positions: hugePosition, targets: [hugeTarget] },
    { maxAbsPosition: 3.2e35, maxAbsDelta: 3.2e35, maxAbsWeight: 16 },
  );
  const largeScale = new Float32Array([100, 0, 0, 0, 0, 100, 0, 0, 0, 0, 100, 0, 0, 0, 0, 1]);
  assert.throws(() => overflow.update(new Float32Array([16]), largeScale), ViewerMorphBoundsError);
});
