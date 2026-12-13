import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerSkinningBoundsUpdater } from '../src/terra/viewer/animation/viewer-skinning-bounds.ts';
import { createViewerSkinningBoundsController } from '../src/terra/viewer/animation/viewer-skinning-bounds-controller.ts';

function f32(value: number): number {
  return Math.fround(value);
}

function affine(
  a: readonly [number, number, number, number, number, number, number, number, number],
  t: readonly [number, number, number],
): Float32Array {
  return new Float32Array([
    a[0], a[1], a[2], 0,
    a[3], a[4], a[5], 0,
    a[6], a[7], a[8], 0,
    t[0], t[1], t[2], 1,
  ]);
}

function f32Point(matrix: ArrayLike<number>, point: readonly [number, number, number]): [number, number, number] {
  const out: [number, number, number] = [0, 0, 0];
  for (let axis = 0; axis < 3; axis += 1) {
    let sum = f32(f32(matrix[axis]! * point[0]));
    sum = f32(sum + f32(matrix[4 + axis]! * point[1]));
    sum = f32(sum + f32(matrix[8 + axis]! * point[2]));
    out[axis] = f32(sum + matrix[12 + axis]!);
  }
  return out;
}

function f32SkinThenWorld(
  positions: Float32Array,
  joints: Uint32Array,
  weights: Float32Array,
  palette: Float32Array,
  world: Float32Array,
  vertex: number,
): [number, number, number] {
  let total = 0;
  for (let influence = 0; influence < 4; influence += 1) {
    total = f32(total + weights[vertex * 4 + influence]!);
  }
  const blended = new Float32Array(16);
  for (let component = 0; component < 16; component += 1) {
    let sum = 0;
    for (let influence = 0; influence < 4; influence += 1) {
      const weight = weights[vertex * 4 + influence]!;
      if (weight <= 0) continue;
      const jointOffset = joints[vertex * 4 + influence]! * 16;
      sum = f32(sum + f32(palette[jointOffset + component]! * weight));
    }
    blended[component] = f32(sum / total);
  }
  const p: [number, number, number] = [
    positions[vertex * 3]!, positions[vertex * 3 + 1]!, positions[vertex * 3 + 2]!,
  ];
  return f32Point(world, f32Point(blended, p));
}

function assertContains(
  bounds: { readonly min: ArrayLike<number>; readonly max: ArrayLike<number> },
  point: readonly number[],
  label: string,
): void {
  assert.ok(point.every(Number.isFinite), label + ' simulated finite f32 result');
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(bounds.min[axis]! <= point[axis]!, label + ' below bound axis ' + axis);
    assert.ok(bounds.max[axis]! >= point[axis]!, label + ' above bound axis ' + axis);
  }
}

test('tiny positive influences and near-unit sums remain inside outward bounds after f32 weight normalization', () => {
  const positions = new Float32Array([
    2 ** 20, -(2 ** 19), 2 ** 18,
    -(2 ** 17), 2 ** 16, 2 ** 15,
  ]);
  const joints = new Uint32Array([
    0, 1, 2, 3,
    3, 2, 1, 0,
  ]);
  const tiny = 2 ** -24;
  const subnormal = 2 ** -149;
  const weights = new Float32Array([
    1 - 2 * tiny, tiny, tiny, subnormal,
    tiny, 1 - 3 * tiny, tiny, tiny,
  ]);
  const palette = new Float32Array([
    ...affine([1.00000012, 0.00000006, 0, -0.00000003, 0.99999994, 0, 0, 0, 1], [3, -5, 7]),
    ...affine([-2, 0.125, 0, 0.25, 1.5, 0, 0, 0, 0.5], [-1000, 800, -600]),
    ...affine([0.75, -0.3, 0, 0.2, -1.25, 0, 0, 0, 2], [1024, -512, 256]),
    ...affine([1.1, 0, 0.08, 0, -0.9, 0, -0.12, 0, 0.7], [-4096, 2048, 1024]),
  ]);
  const world = affine([-1.25, 0.125, 0, 0.2, 1.75, 0.1, 0, -0.15, 0.5], [2 ** 18, -(2 ** 17), 2 ** 16]);
  const updater = createViewerSkinningBoundsUpdater({ positions, jointIndices0: joints, weights0: weights, jointCount: 4 });
  const bounds = updater.update(palette, world);
  for (let vertex = 0; vertex < positions.length / 3; vertex += 1) {
    assertContains(bounds, f32SkinThenWorld(positions, joints, weights, palette, world, vertex), 'tiny-weight vertex ' + vertex);
  }
});

test('deterministic adversarial affine rounding cases stay inside computed bounds', () => {
  let seed = 0x61c88647;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x1_0000_0000;
  };
  const signedScale = () => (random() < 0.5 ? -1 : 1) * 2 ** (-12 + Math.floor(random() * 28));
  for (let trial = 0; trial < 250; trial += 1) {
    const jointCount = 1 + Math.floor(random() * 4);
    const vertexCount = 1 + Math.floor(random() * 8);
    const positions = new Float32Array(vertexCount * 3);
    const joints = new Uint32Array(vertexCount * 4);
    const weights = new Float32Array(vertexCount * 4);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      positions[vertex * 3] = f32((random() - 0.5) * 2 ** (8 + Math.floor(random() * 24)));
      positions[vertex * 3 + 1] = f32((random() - 0.5) * 2 ** (8 + Math.floor(random() * 24)));
      positions[vertex * 3 + 2] = f32((random() - 0.5) * 2 ** (8 + Math.floor(random() * 24)));
      const active = 1 + Math.floor(random() * Math.min(4, jointCount));
      const selected = new Set<number>();
      while (selected.size < active) selected.add(Math.floor(random() * jointCount));
      const selectedJoints = [...selected];
      const raw = selectedJoints.map(() => random() < 0.4 ? 2 ** -24 : 0.01 + random());
      raw[0] = Math.max(raw[0]!, 0.5);
      const rawSum = raw.reduce((sum, value) => sum + value, 0);
      for (let i = 0; i < active; i += 1) {
        joints[vertex * 4 + i] = selectedJoints[i]!;
        weights[vertex * 4 + i] = raw[i]! / rawSum;
      }
    }
    const palette = new Float32Array(jointCount * 16);
    for (let joint = 0; joint < jointCount; joint += 1) {
      const offset = joint * 16;
      palette.set(affine(
        [signedScale(), (random() - 0.5) * 0.25, (random() - 0.5) * 0.25,
         (random() - 0.5) * 0.25, signedScale(), (random() - 0.5) * 0.25,
         (random() - 0.5) * 0.25, (random() - 0.5) * 0.25, signedScale()],
        [(random() - 0.5) * 2 ** 18, (random() - 0.5) * 2 ** 18, (random() - 0.5) * 2 ** 18],
      ), offset);
    }
    const world = affine(
      [signedScale(), (random() - 0.5) * 0.5, (random() - 0.5) * 0.5,
       (random() - 0.5) * 0.5, signedScale(), (random() - 0.5) * 0.5,
       (random() - 0.5) * 0.5, (random() - 0.5) * 0.5, signedScale()],
      [(random() - 0.5) * 2 ** 14, (random() - 0.5) * 2 ** 14, (random() - 0.5) * 2 ** 14],
    );
    const updater = createViewerSkinningBoundsUpdater({ positions, jointIndices0: joints, weights0: weights, jointCount });
    const bounds = updater.update(palette, world);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      assertContains(bounds, f32SkinThenWorld(positions, joints, weights, palette, world, vertex), 'trial ' + trial + ' vertex ' + vertex);
    }
  }
});

test('per-instance controller fails open on Float32 coordinate overflow and recovers on a valid frame', () => {
  const updater = createViewerSkinningBoundsUpdater({
    positions: new Float32Array([1e20, 0, 0]),
    jointIndices0: new Uint32Array([0, 0, 0, 0]),
    weights0: new Float32Array([1, 0, 0, 0]),
    jointCount: 1,
  });
  const controller = createViewerSkinningBoundsController([{ id: 'overflow', updater }]);
  const world = affine([1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0]);
  const overflowPalette = affine([1e20, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0]);
  const failed = controller.update([{ jointMatrices: overflowPalette, meshWorldMatrix: world }]);
  assert.equal(failed.failOpen, true);
  assert.equal(failed.instances[0]!.unbounded, true);
  assert.equal(failed.bounds.min[0], -Infinity);
  assert.equal(failed.bounds.max[0], Infinity);

  const validPalette = affine([1, 0, 0, 0, 1, 0, 0, 0, 1], [2, 0, 0]);
  const recovered = controller.update([{ jointMatrices: validPalette, meshWorldMatrix: world }]);
  assert.equal(recovered.failOpen, false);
  assert.equal(recovered.instances[0]!.unbounded, false);
  assert.ok(recovered.bounds.min[0]! <= 1e20);
  assert.ok(recovered.bounds.max[0]! >= 1e20);
});
