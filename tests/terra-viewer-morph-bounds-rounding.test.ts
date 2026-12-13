import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerMorphBoundsUpdater } from '../src/terra/viewer/animation/viewer-morph-bounds.ts';

const f32 = Math.fround;

function pointF32(matrix: Float32Array, x: number, y: number, z: number): [number, number, number] {
  const point = [x, y, z] as const;
  const out: [number, number, number] = [0, 0, 0];
  for (let axis = 0; axis < 3; axis += 1) {
    let value = f32(matrix[axis]! * point[0]);
    value = f32(value + f32(matrix[4 + axis]! * point[1]));
    value = f32(value + f32(matrix[8 + axis]! * point[2]));
    out[axis] = f32(value + matrix[12 + axis]!);
  }
  return out;
}

function checkContains(box: { min: ArrayLike<number>; max: ArrayLike<number> }, point: readonly number[], label: string): void {
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(Number.isFinite(point[axis]), label + ' finite axis ' + axis);
    assert.ok(box.min[axis]! <= point[axis]!, label + ' below min axis ' + axis);
    assert.ok(box.max[axis]! >= point[axis]!, label + ' above max axis ' + axis);
  }
}

function affine(random: () => number): Float32Array {
  const scale = () => (random() < 0.5 ? -1 : 1) * 2 ** (-8 + Math.floor(random() * 17));
  return new Float32Array([
    scale(), (random() - 0.5) * 0.75, (random() - 0.5) * 0.75, 0,
    (random() - 0.5) * 0.75, scale(), (random() - 0.5) * 0.75, 0,
    (random() - 0.5) * 0.75, (random() - 0.5) * 0.75, scale(), 0,
    (random() - 0.5) * 2 ** 18, (random() - 0.5) * 2 ** 18, (random() - 0.5) * 2 ** 18, 1,
  ]);
}

test('signed morph interval bounds contain stepwise Float32 shader results under cancellation and affine transforms', () => {
  let seed = 0x7f4a7c15;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x1_0000_0000;
  };

  for (let trial = 0; trial < 200; trial += 1) {
    const vertexCount = 1 + Math.floor(random() * 12);
    const targetCount = 1 + Math.floor(random() * 16);
    const positions = new Float32Array(vertexCount * 3);
    for (let i = 0; i < positions.length; i += 1) {
      positions[i] = f32((random() - 0.5) * 2_000_000);
    }
    const targets = Array.from({ length: targetCount }, (_, target) => {
      const delta = new Float32Array(vertexCount * 3);
      for (let i = 0; i < delta.length; i += 1) {
        const magnitude = (0.25 + random() * 0.75) * 1_000_000;
        const sign = (target & 1) === 0 ? 1 : -1;
        delta[i] = f32(sign * magnitude);
      }
      return delta;
    });
    const weights = new Float32Array(targetCount);
    for (let i = 0; i < targetCount; i += 1) {
      if (i === 0 && trial % 5 === 0) weights[i] = 2 ** -149;
      else if (i === 1 && trial % 7 === 0) weights[i] = -(2 ** -24);
      else weights[i] = f32((random() - 0.5) * 32);
    }
    const world = affine(random);
    const updater = createViewerMorphBoundsUpdater({ positions, targets });
    const bounds = updater.update(weights, world);

    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const p: [number, number, number] = [
        positions[vertex * 3]!, positions[vertex * 3 + 1]!, positions[vertex * 3 + 2]!,
      ];
      for (let target = 0; target < targetCount; target += 1) {
        const delta = targets[target]!;
        for (let axis = 0; axis < 3; axis += 1) {
          const product = f32(delta[vertex * 3 + axis]! * weights[target]!);
          p[axis] = f32(p[axis]! + product);
        }
      }
      checkContains(bounds.local, p, 'trial ' + trial + ' vertex ' + vertex + ' local');
      checkContains(bounds.world, pointF32(world, ...p), 'trial ' + trial + ' vertex ' + vertex + ' world');
    }
  }
});
