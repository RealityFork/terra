import assert from 'node:assert/strict';
import test from 'node:test';
import { AnimationMixer, type AnimationMixerChannel } from '../src/terra/animation/animation-mixer.ts';
import { prepareAnimationSampler } from '../src/terra/animation/animation.ts';
import { prepareMorphDemoFixture, buildMorphAnimationDemoGLB } from './support/terra/fixtures/gltf-morph-demo.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function channel(
  node: Node,
  targetPath: AnimationMixerChannel['targetPath'],
  input: readonly number[],
  output: readonly number[],
): AnimationMixerChannel {
  return { node, targetPath, sampler: prepareAnimationSampler({ input, output, targetPath }) };
}

function close(actual: number, expected: number): void {
  assert.ok(Math.abs(actual - expected) < 1e-6, `expected ${expected}, got ${actual}`);
}

test('mixes three independent clip clocks with normalized weights and per-path base contribution', () => {
  const node = new Node();
  const mixer = new AnimationMixer([{ node, translation: [2, 0, 0], scale: [-1, 2, 3] }], [
    { clipIndex: 0, startTime: 2, endTime: 4,
      channels: [channel(node, 'translation', [2, 4], [10, 0, 0, 14, 0, 0])] },
    { clipIndex: 1, startTime: 0, endTime: 0,
      channels: [channel(node, 'translation', [0], [20, 0, 0]), channel(node, 'scale', [0], [3, 2, 3])] },
    { clipIndex: 2, startTime: 0, endTime: 0,
      channels: [channel(node, 'scale', [0], [-3, 2, 3])] },
  ]);
  const layers = [
    { clipIndex: 0, elapsedSeconds: 3, weight: 0.25, loop: true },
    { clipIndex: 1, elapsedSeconds: 0, weight: 0.25 },
    { clipIndex: 2, elapsedSeconds: 12, weight: 0.25 },
  ];
  const partial = mixer.sample(layers)[0]!.localMatrix!;
  assert.equal(partial[12], 9);
  assert.equal(partial[0], -0.5);
  assert.equal(partial[5], 2);
  assert.equal(partial[10], 3);

  const normalized = mixer.sample(layers.map((layer, index) => ({ ...layer, weight: [0.8, 0.8, 0.4][index]! })))[0]!.localMatrix!;
  close(normalized[12]!, 13.2);
  close(normalized[0]!, 0.2);
  assert.equal(node.localMatrix[12], 0);
  assert.equal(mixer.sample([])[0]!.localMatrix![12], 2);
  assert.throws(() => mixer.sample([{ ...layers[0]!, weight: -1 }]), /weight/);
  assert.throws(() => mixer.sample([{ ...layers[0]!, clipIndex: 4 }]), /unknown clip/);
});

test('crossfade uses eased shortest-arc TRS interpolation and preserves mirrored scale', () => {
  const node = new Node();
  const mixer = new AnimationMixer([{ node, scale: [-1, 2, 3] }], [{
    clipIndex: 0, startTime: 0, endTime: 0,
    channels: [
      channel(node, 'rotation', [0], [0, 0, -Math.SQRT1_2, -Math.SQRT1_2]),
      channel(node, 'translation', [0], [16, 0, 0]),
    ],
  }]);
  const to = [{ clipIndex: 0, elapsedSeconds: 0, weight: 1 }];
  const amount = 0.15625;
  const angle = amount * Math.PI / 2;
  const matrix = mixer.sampleCrossfade([], to, 0.25)[0]!.localMatrix!;
  assert.equal(matrix[12], 2.5);
  close(matrix[0]!, -Math.cos(angle));
  close(matrix[1]!, -Math.sin(angle));
  close(matrix[4]!, -2 * Math.sin(angle));
  assert.deepEqual(mixer.sampleCrossfade([], to, 0), mixer.sample([]));
  assert.deepEqual(mixer.sampleCrossfade([], to, 1), mixer.sample(to));
  assert.throws(() => mixer.sampleCrossfade([], to, NaN), /progress/);
});

test('mixed imported glTF weights preserve signed values, morph width, and weights-only ownership', () => {
  const fixture = prepareMorphDemoFixture(buildMorphAnimationDemoGLB());
  const node = new Node();
  const sampler = fixture.weightAnimation;
  const clip = {
    startTime: sampler.startTime, endTime: sampler.duration,
    channels: [{ node, targetPath: 'weights' as const, sampler }],
  };
  const baseWeights = fixture.preparedPrimitive.initialWeights.slice();
  const mixer = new AnimationMixer([{ node, weights: baseWeights }], [
    { ...clip, clipIndex: 0 },
    { ...clip, clipIndex: 1 },
  ]);
  const start = [{ clipIndex: 0, elapsedSeconds: 0, weight: 1 }];
  const end = [{ clipIndex: 1, elapsedSeconds: 1, weight: 1 }];
  const early = mixer.sampleCrossfade(start, end, 0.25)[0]!;
  assert.equal(early.localMatrix, undefined);
  assert.deepEqual([...early.weights!], [-0.265625, 0.3671875]);
  early.weights![0] = 100;
  assert.deepEqual([...mixer.sample(start)[0]!.weights!], [-0.5, 0.25]);
  assert.deepEqual(mixer.sample([])[0]!.weights, baseWeights);
});
