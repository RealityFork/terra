import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerSkinningBoundsUpdater, ViewerSkinningBoundsError } from '../src/terra/viewer/animation/viewer-skinning-bounds.ts';

function matrix(values: readonly number[]): Float32Array {
  assert.equal(values.length, 16);
  return new Float32Array(values);
}

function pack(...matrices: readonly Float32Array[]): Float32Array {
  return new Float32Array(matrices.flatMap((value) => Array.from(value)));
}

function transformPoint(m: ArrayLike<number>, point: readonly number[]): [number, number, number] {
  const [x, y, z] = point;
  return [
    m[0]! * x + m[4]! * y + m[8]! * z + m[12]!,
    m[1]! * x + m[5]! * y + m[9]! * z + m[13]!,
    m[2]! * x + m[6]! * y + m[10]! * z + m[14]!,
  ];
}

function cpuSkinPoint(
  source: { positions: Float32Array; jointIndices0: Uint32Array; weights0: Float32Array },
  vertex: number,
  matrices: ArrayLike<number>,
): [number, number, number] {
  const offset = vertex * 3;
  const p: [number, number, number] = [
    source.positions[offset]!, source.positions[offset + 1]!, source.positions[offset + 2]!,
  ];
  const output: [number, number, number] = [0, 0, 0];
  let sum = 0;
  for (let slot = 0; slot < 4; slot += 1) {
    const influence = vertex * 4 + slot;
    const weight = source.weights0[influence]!;
    if (weight === 0) continue;
    const joint = source.jointIndices0[influence]!;
    const transformed = transformPoint(matrices.subarray(joint * 16, joint * 16 + 16), p);
    output[0] += transformed[0] * weight;
    output[1] += transformed[1] * weight;
    output[2] += transformed[2] * weight;
    sum += weight;
  }
  if (sum > 0 && sum !== 1) {
    output[0] /= sum;
    output[1] /= sum;
    output[2] /= sum;
  }
  return output;
}

function assertInside(
  bounds: { readonly min: ArrayLike<number>; readonly max: ArrayLike<number> },
  point: readonly number[],
  label: string,
): void {
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(bounds.min[axis]! <= point[axis]!, `${label} below min on axis ${axis}: ${bounds.min[axis]} > ${point[axis]}`);
    assert.ok(bounds.max[axis]! >= point[axis]!, `${label} above max on axis ${axis}: ${bounds.max[axis]} < ${point[axis]}`);
  }
}

function transformPalette(
  source: { positions: Float32Array; jointIndices0: Uint32Array; weights0: Float32Array },
  palette: ArrayLike<number>,
  world: ArrayLike<number>,
): [number, number, number][] {
  const points: [number, number, number][] = [];
  for (let vertex = 0; vertex < source.positions.length / 3; vertex += 1) {
    points.push(transformPoint(world, cpuSkinPoint(source, vertex, palette)));
  }
  return points;
}

test('per-joint source boxes produce conservative animated world bounds and reuse output', () => {
  const source = {
    positions: new Float32Array([
      0, 0, 0,
      1, 0, 0,
      0, 1, 0,
      1, 1, 0,
      -0.5, 0.25, 1,
    ]),
    jointIndices0: new Uint32Array([
      0, 0, 0, 0,
      1, 0, 0, 0,
      0, 1, 0, 0,
      1, 2, 0, 0,
      2, 0, 0, 0,
    ]),
    weights0: new Float32Array([
      1, 0, 0, 0,
      1, 0, 0, 0,
      0.2, 0.8, 0, 0,
      0.5, 0.5, 0, 0,
      1, 0, 0, 0,
    ]),
    jointCount: 3,
  };
  const palette = pack(
    matrix([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.5, 0, 0, 1]),
    matrix([1, 0, 0, 0, 0.25, 0.8, 0, 0, 0, 0, 1.1, 0, 0.2, -0.1, 0, 1]),
    matrix([0.9, 0.4, 0, 0, -0.3, 1.2, 0, 0, 0, 0, 0.7, 0, -0.5, 0.3, 0.2, 1]),
  );
  const world = matrix([-2, 0, 0, 0, 0.3, 1.5, 0, 0, 0.1, 0, 0.5, 0, 3, -2, 4, 1]);
  const updater = createViewerSkinningBoundsUpdater(source);
  assert.equal(updater.vertexCount, 5);
  assert.equal(updater.jointCount, 3);
  assert.equal(updater.persistentCpuBytes, 3 * 48 + 18 * 8);

  const first = updater.update(palette, world);
  const firstBounds = { min: [...first.min], max: [...first.max] };
  for (const [index, point] of transformPalette(source, palette, world).entries()) {
    assertInside(first, point, `first pose vertex ${index}`);
  }

  const nextPalette = pack(
    matrix([-1.1, 0.2, 0, 0, 0.1, 0.9, 0, 0, 0, 0, 1, 0, -1, 2, 0.5, 1]),
    matrix([0.8, -0.1, 0, 0, 0.6, 1.4, 0, 0, 0, 0, 0.9, 0, 2, -1, 0, 1]),
    matrix([1.2, 0.1, 0, 0, -0.4, 0.7, 0, 0, 0, 0, 1.3, 0, 0, 1, -0.5, 1]),
  );
  const nextWorld = matrix([0.5, 0, 0, 0, -0.2, 1.25, 0, 0, 0, 0, -1, 0, -4, 2, 3, 1]);
  const second = updater.update(nextPalette, nextWorld);
  assert.equal(second, first, 'update returns a stable AABB record');
  assert.equal(second.min, first.min, 'minimum storage is reused');
  assert.equal(second.max, first.max, 'maximum storage is reused');
  assert.notDeepEqual([...second.min, ...second.max], [...firstBounds.min, ...firstBounds.max]);
  for (const [index, point] of transformPalette(source, nextPalette, nextWorld).entries()) {
    assertInside(second, point, `second pose vertex ${index}`);
  }
});

test('deterministic randomized affine palettes, mixed weights, shear and signed scales stay inside bounds', () => {
  let seed = 0x4f31a2b;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x1_0000_0000;
  };
  const randomAffine = () => matrix([
    (random() < 0.5 ? -1 : 1) * (0.2 + random() * 2), (random() - 0.5) * 0.6, (random() - 0.5) * 0.6, 0,
    (random() - 0.5) * 0.6, (random() < 0.5 ? -1 : 1) * (0.2 + random() * 2), (random() - 0.5) * 0.6, 0,
    (random() - 0.5) * 0.6, (random() - 0.5) * 0.6, (random() < 0.5 ? -1 : 1) * (0.2 + random() * 2), 0,
    (random() - 0.5) * 8, (random() - 0.5) * 8, (random() - 0.5) * 8, 1,
  ]);
  for (let trial = 0; trial < 40; trial += 1) {
    const jointCount = 1 + Math.floor(random() * 5);
    const vertexCount = 3 + Math.floor(random() * 17);
    const positions = new Float32Array(vertexCount * 3);
    const joints = new Uint32Array(vertexCount * 4);
    const weights = new Float32Array(vertexCount * 4);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      positions[vertex * 3] = (random() - 0.5) * 10;
      positions[vertex * 3 + 1] = (random() - 0.5) * 10;
      positions[vertex * 3 + 2] = (random() - 0.5) * 10;
      const influenceCount = 1 + Math.floor(random() * Math.min(4, jointCount));
      const selected = new Set<number>();
      while (selected.size < influenceCount) selected.add(Math.floor(random() * jointCount));
      const selectedJoints = [...selected];
      const rawWeights = selectedJoints.map(() => 0.05 + random());
      const sum = rawWeights.reduce((total, value) => total + value, 0);
      for (let influence = 0; influence < influenceCount; influence += 1) {
        joints[vertex * 4 + influence] = selectedJoints[influence]!;
        weights[vertex * 4 + influence] = rawWeights[influence]! / sum;
      }
    }
    const source = { positions, jointIndices0: joints, weights0: weights, jointCount };
    const sourceSnapshot = [positions.slice(), joints.slice(), weights.slice()];
    const palette = pack(...Array.from({ length: jointCount }, randomAffine));
    const world = randomAffine();
    const updater = createViewerSkinningBoundsUpdater(source);
    const bounds = updater.update(palette, world);
    for (const [index, point] of transformPalette(source, palette, world).entries()) {
      assertInside(bounds, point, `trial ${trial} vertex ${index}`);
    }
    assert.deepEqual(positions, sourceSnapshot[0]);
    assert.deepEqual(joints, sourceSnapshot[1]);
    assert.deepEqual(weights, sourceSnapshot[2]);
  }
});

test('bounds inputs and transforms fail closed on malformed, zero-weight, projective, and over-limit data', () => {
  const base = {
    positions: new Float32Array([0, 0, 0]),
    jointIndices0: new Uint32Array([0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0]),
    jointCount: 1,
  };
  const identity = matrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const updater = createViewerSkinningBoundsUpdater(base);
  assert.throws(() => createViewerSkinningBoundsUpdater({ ...base, weights0: new Float32Array([0, 0, 0, 0]) }), ViewerSkinningBoundsError);
  assert.throws(() => createViewerSkinningBoundsUpdater({ ...base, jointIndices0: new Uint32Array([1, 0, 0, 0]) }), ViewerSkinningBoundsError);
  assert.throws(() => createViewerSkinningBoundsUpdater({ ...base, weights0: new Float32Array([-1, 2, 0, 0]) }), ViewerSkinningBoundsError);
  assert.throws(() => createViewerSkinningBoundsUpdater({ ...base, positions: new Float32Array([NaN, 0, 0]) }), ViewerSkinningBoundsError);
  assert.throws(() => createViewerSkinningBoundsUpdater(base, { maxVertices: 0 }), ViewerSkinningBoundsError);
  assert.throws(() => createViewerSkinningBoundsUpdater(base, { maxJoints: 0 }), ViewerSkinningBoundsError);
  assert.throws(() => updater.update(new Float32Array(0), identity), ViewerSkinningBoundsError);
  const projective = identity.slice();
  projective[3] = 0.1;
  assert.throws(() => updater.update(projective, identity), ViewerSkinningBoundsError);
  assert.throws(() => updater.update(identity, projective), ViewerSkinningBoundsError);
});
