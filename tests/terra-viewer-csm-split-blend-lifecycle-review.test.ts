import assert from 'node:assert/strict';
import test from 'node:test';
import type { TerraViewerCsmPipelineGroup } from '../src/terra/viewer/lighting/viewer-csm-pipeline-builder.ts';
import { TerraViewerCsmSplitBlendLifecycle } from '../src/terra/viewer/lighting/viewer-csm-split-blend-lifecycle.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => { resolve = resolvePromise; });
  return { promise, resolve };
}

function group(fraction: number, label: string): TerraViewerCsmPipelineGroup<string> {
  return {
    pattern: 'box9',
    overlapFraction: Math.fround(fraction),
    shaderSource: label,
    pipelines: {
      opaque: label + ':opaque',
      mirrored: label + ':mirrored',
      doubleSided: label + ':doubleSided',
      mirroredDoubleSided: label + ':mirroredDoubleSided',
    },
  };
}

test('keeps the render gate active while unavailable-mode fallback restores the active controller fraction', async () => {
  const hard = group(0, 'hard');
  const overlap = group(0.5, 'blend-0.5');
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(hard);
  const blendGate = deferred<void>();
  const restoreGate = deferred<void>();
  const restoreStarted = deferred<void>();
  let controllerFraction = 0;

  const blendRequest = lifecycle.request('box9', 0.5, {
    hardSplit: { box9: hard },
    overlap: { fraction: 0.5, byPattern: { box9: overlap } },
  }, async fraction => {
    await blendGate.promise;
    controllerFraction = fraction;
    return true;
  });
  await Promise.resolve();

  const unavailableRequest = lifecycle.request('cross5', 0.25, {
    hardSplit: {},
  }, async fraction => {
    if (fraction === 0) {
      restoreStarted.resolve();
      await restoreGate.promise;
    }
    controllerFraction = fraction;
    return true;
  });

  blendGate.resolve();
  assert.equal((await blendRequest).status, 'stale');
  await restoreStarted.promise;
  assert.equal(controllerFraction, 0.5);
  assert.equal(lifecycle.active.activeFraction, 0);
  assert.ok(lifecycle.pending,
    'pending must keep the render gate closed until controller maps return to the active pipeline fraction');

  restoreGate.resolve();
  assert.equal((await unavailableRequest).status, 'failed');
  assert.equal(controllerFraction, lifecycle.active.activeFraction);
  assert.equal(lifecycle.pending, undefined);
});

test('serializes controller reconfigure so the latest fraction is committed after an older in-flight request', async () => {
  const hard = group(0, 'hard');
  const firstBlend = group(0.5, 'blend-0.5');
  const latestBlend = group(0.25, 'blend-0.25');
  const lifecycle = new TerraViewerCsmSplitBlendLifecycle(hard);
  const firstGate = deferred<void>();
  const latestGate = deferred<void>();
  const startedFractions: number[] = [];
  let controllerFraction = 0;

  const setsFor = (candidate: TerraViewerCsmPipelineGroup<string>) => ({
    hardSplit: { box9: hard },
    overlap: {
      fraction: candidate.overlapFraction,
      byPattern: { box9: candidate },
    },
  });
  const reconfigureController = async (fraction: number, gate: Promise<void>) => {
    startedFractions.push(fraction);
    await gate;
    controllerFraction = fraction;
    return true;
  };

  const staleRequest = lifecycle.request('box9', 0.5, setsFor(firstBlend),
    fraction => reconfigureController(fraction, firstGate.promise));
  await Promise.resolve();
  const latestRequest = lifecycle.request('box9', 0.25, setsFor(latestBlend),
    fraction => reconfigureController(fraction, latestGate.promise));

  await Promise.resolve();
  const fractionsStartedBeforeFirstSettles = [...startedFractions];
  firstGate.resolve();
  assert.equal((await staleRequest).status, 'stale');
  assert.deepEqual(fractionsStartedBeforeFirstSettles, [0.5],
    'new controller reconfigure must wait while an older commit is in flight');
  assert.deepEqual(startedFractions, [0.5, 0.25]);

  latestGate.resolve();
  assert.equal((await latestRequest).status, 'committed');
  assert.equal(lifecycle.active.pipeline, latestBlend);
  assert.equal(lifecycle.active.activeFraction, 0.25);
  assert.equal(controllerFraction, lifecycle.active.activeFraction,
    'the newest controller fraction and active shader fraction must agree at completion');
});
