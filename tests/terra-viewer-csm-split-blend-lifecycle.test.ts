import assert from 'node:assert/strict';
import test from 'node:test';
import type { TerraViewerCsmPipelineGroup } from '../src/terra/viewer/lighting/viewer-csm-pipeline-builder.ts';
import { TerraViewerCsmSplitBlendLifecycle } from '../src/terra/viewer/lighting/viewer-csm-split-blend-lifecycle.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function group(pattern: 'box9' | 'cross5', overlapFraction: number, label: string): TerraViewerCsmPipelineGroup<string> {
  return {
    pattern,
    overlapFraction: Math.fround(overlapFraction),
    shaderSource: label,
    pipelines: {
      opaque: label + ':opaque',
      mirrored: label + ':mirrored',
      doubleSided: label + ':doubleSided',
      mirroredDoubleSided: label + ':mirroredDoubleSided',
    },
  };
}

test('keeps hard pipeline active until controller commits its matching compiled fraction', async () => {
  const hard = group('box9', 0, 'hard');
  const overlap = group('box9', 0.5, 'overlap');
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(hard);
  const gate = deferred<boolean>();
  const seenFractions: number[] = [];
  const request = lifecycle.request('box9', overlap.overlapFraction, {
    hardSplit: { box9: hard },
    overlap: { fraction: overlap.overlapFraction, byPattern: { box9: overlap } },
  }, fraction => {
    seenFractions.push(fraction);
    return gate.promise;
  });

  await Promise.resolve();
  assert.deepEqual(seenFractions, [overlap.overlapFraction]);
  assert.equal(lifecycle.active.pipeline, hard);
  assert.equal(lifecycle.active.activeFraction, 0);
  assert.equal(lifecycle.pending?.pipeline, overlap);
  gate.resolve(true);
  const result = await request;
  assert.equal(result.status, 'committed');
  assert.equal(lifecycle.active.pipeline, overlap);
  assert.equal(lifecycle.active.activeFraction, overlap.overlapFraction);
  assert.equal(lifecycle.pending, undefined);
});

test('controller refusal retains the old pipeline/config pair', async () => {
  const hard = group('box9', 0, 'hard');
  const overlap = group('box9', 0.5, 'overlap');
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(hard);
  const result = await lifecycle.request('box9', 0.5, {
    hardSplit: { box9: hard },
    overlap: { fraction: overlap.overlapFraction, byPattern: { box9: overlap } },
  }, async () => false);

  assert.equal(result.status, 'failed');
  assert.equal(result.active.pipeline, hard);
  assert.equal(result.active.activeFraction, 0);
  assert.equal(lifecycle.pending, undefined);
});

test('missing overlap candidate falls back to same-pattern hard split and fraction zero', async () => {
  const box9 = group('box9', 0, 'box9-hard');
  const cross5 = group('cross5', 0, 'cross5-hard');
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(box9);
  const seenFractions: number[] = [];
  const result = await lifecycle.request('cross5', 0.5, {
    hardSplit: { box9, cross5 },
  }, async fraction => {
    seenFractions.push(fraction);
    return true;
  });

  assert.deepEqual(seenFractions, []);
  assert.equal(result.status, 'committed');
  assert.equal(lifecycle.active.pipeline, cross5);
  assert.equal(lifecycle.active.activePattern, 'cross5');
  assert.equal(lifecycle.active.activeFraction, 0);
  assert.equal(lifecycle.active.fellBack, true);
});

test('latest request wins and stale reconfigure completion cannot publish an older pipeline', async () => {
  const hard = group('box9', 0, 'hard');
  const overlap = group('box9', 0.5, 'overlap');
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(hard);
  const firstGate = deferred<boolean>();
  const secondGate = deferred<boolean>();
  const first = lifecycle.request('box9', 0.5, {
    hardSplit: { box9: hard },
    overlap: { fraction: 0.5, byPattern: { box9: overlap } },
  }, async () => firstGate.promise);
  const second = lifecycle.request('box9', 0, {
    hardSplit: { box9: hard },
  }, async fraction => {
    assert.equal(fraction, 0);
    return secondGate.promise;
  });

  firstGate.resolve(true);
  assert.equal((await first).status, 'stale');
  assert.equal(lifecycle.active.pipeline, hard);
  secondGate.resolve(true);
  assert.equal((await second).status, 'committed');
  assert.equal(lifecycle.active.pipeline, hard);
  assert.equal(lifecycle.active.activeFraction, 0);
});

test('dispose invalidates pending controller completions', async () => {
  const hard = group('box9', 0, 'hard');
  const overlap = group('box9', 0.5, 'overlap');
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(hard);
  const gate = deferred<boolean>();
  const request = lifecycle.request('box9', 0.5, {
    hardSplit: { box9: hard },
    overlap: { fraction: 0.5, byPattern: { box9: overlap } },
  }, async () => gate.promise);

  lifecycle.dispose();
  gate.resolve(true);
  assert.equal((await request).status, 'disposed');
  assert.equal(lifecycle.active.pipeline, hard);
});
