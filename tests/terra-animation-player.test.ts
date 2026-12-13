import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4, type mat4 as Mat4 } from '../src/math.ts';
import {
  prepareAnimationSampler,
  type AnimationTargetPath,
} from '../src/terra/animation/animation.ts';
import { AnimationPlayer, AnimationPlayerError } from '../src/terra/animation/animation-player.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function channel(
  targetPath: AnimationTargetPath,
  input: readonly number[],
  output: readonly number[],
) {
  const width = targetPath === 'rotation' ? 4 : targetPath === 'weights' ? 1 : 3;
  return {
    targetPath,
    sampler: prepareAnimationSampler({
      input,
      output,
      targetPath,
      ...(targetPath === 'weights' ? { weightsCount: width } : {}),
    }),
  };
}

function closeMatrix(actual: ArrayLike<number>, expected: ArrayLike<number>, epsilon = 1e-5): void {
  assert.equal(actual.length, 16);
  for (let index = 0; index < 16; index += 1) {
    assert.ok(Math.abs(actual[index]! - expected[index]!) <= epsilon,
      `matrix component ${index}: expected ${expected[index]}, got ${actual[index]}`);
  }
}

function translation(x: number, y: number, z: number): Mat4 {
  const result = mat4.create();
  result[12] = x;
  result[13] = y;
  result[14] = z;
  return result;
}

test('translation animation composes T*R*S and preserves unanimated base rotation and scale', () => {
  const node = new Node('translated');
  const player = new AnimationPlayer({
    node,
    translation: [1, 2, 3],
    rotation: [0, 0, 0, 1],
    scale: [2, 3, 4],
    channels: [channel('translation', [0, 1], [0, 0, 0, 10, 4, -2])],
  });

  player.update(0.5);
  closeMatrix(node.localMatrix, new Float32Array([
    2, 0, 0, 0,
    0, 3, 0, 0,
    0, 0, 4, 0,
    5, 2, -1, 1,
  ]));
});

test('rotation and scale channels produce the expected column-major T*R*S matrix', () => {
  const node = new Node('rotated-scaled');
  const half = Math.SQRT1_2;
  const player = new AnimationPlayer({
    node,
    translation: [1, 2, 3],
    channels: [
      channel('rotation', [0], [0, 0, half, half]),
      channel('scale', [0], [2, 3, 4]),
    ],
  });

  player.update(0);
  closeMatrix(node.localMatrix, new Float32Array([
    0, 2, 0, 0,
    -3, 0, 0, 0,
    0, 0, 4, 0,
    1, 2, 3, 1,
  ]));
});

test('animated child local transform composes correctly through the Node hierarchy', () => {
  const parent = new Node('parent', translation(10, 0, 0));
  const child = new Node('child');
  parent.add(child);
  const player = new AnimationPlayer({
    node: child,
    channels: [channel('translation', [0, 1], [1, 0, 0, 3, 0, 0])],
  });

  player.update(0.5);
  closeMatrix(child.localMatrix, translation(2, 0, 0));
  closeMatrix(child.worldMatrix, translation(12, 0, 0));
});

test('repeated updates rebuild from base values without accumulating transforms', () => {
  const node = new Node('repeat');
  const player = new AnimationPlayer({
    node,
    translation: [4, 5, 6],
    scale: [1, 2, 3],
    channels: [channel('translation', [0, 1], [0, 0, 0, 10, 0, 0])],
  });

  player.update(1);
  closeMatrix(node.localMatrix, new Float32Array([
    1, 0, 0, 0,
    0, 2, 0, 0,
    0, 0, 3, 0,
    10, 0, 0, 1,
  ]));
  player.update(0);
  closeMatrix(node.localMatrix, new Float32Array([
    1, 0, 0, 0,
    0, 2, 0, 0,
    0, 0, 3, 0,
    0, 0, 0, 1,
  ]));
  player.update(1);
  closeMatrix(node.localMatrix, new Float32Array([
    1, 0, 0, 0,
    0, 2, 0, 0,
    0, 0, 3, 0,
    10, 0, 0, 1,
  ]));
});

test('conflicting transform channels and weights channels are rejected', () => {
  const node = new Node('invalid');
  const translationChannel = channel('translation', [0], [0, 0, 0]);
  assert.throws(() => new AnimationPlayer({
    node,
    channels: [
      translationChannel,
      channel('translation', [0], [1, 0, 0]),
    ],
  }), AnimationPlayerError);

  assert.throws(() => new AnimationPlayer({
    node,
    channels: [channel('weights', [0], [0])],
  }), /weights channels are not supported/);
});

test('invalid update times and sampled tuple widths are rejected', () => {
  const node = new Node('invalid-update');
  const player = new AnimationPlayer({ node, channels: [] });
  assert.throws(() => player.update(Number.NaN), /time must be finite/);

  const wrongWidth = {
    targetPath: 'translation' as const,
    sampler: { sample: () => new Float32Array([1, 2]) },
  };
  const malformed = new AnimationPlayer({ node, channels: [wrongWidth] });
  assert.throws(() => malformed.update(0), /exactly 3 components/);
});
