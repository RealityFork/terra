import assert from 'node:assert/strict';
import test from 'node:test';
import {
  solveTerraDiffusePatchGiCpu,
  solveTerraDiffusePatchGiCpuSampled,
  TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER,
  type TerraDiffusePatch,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import {
  createTerraPatchGiCpuTemporalAccumulator,
  createTerraPatchGiTemporalSignature,
} from '../src/terra/gi/patch/patch-gi-temporal.ts';

function pairedPatches(): TerraDiffusePatch[] {
  const patches: TerraDiffusePatch[] = [];
  for (let i = 0; i < 8; i += 1) {
    const x = i * 1.25;
    patches.push({
      center: [x, 0, 0], area: 0.8, normal: [0, 1, 0],
      albedo: [0.8, 0.6, 0.4], radiance: [0, 0, 0],
    });
  }
  for (let i = 0; i < 8; i += 1) {
    const x = i * 1.25;
    patches.push({
      center: [x + 0.2, 2, 0], area: 1.1, normal: [0, -1, 0],
      albedo: [0.7, 0.8, 0.9], radiance: [2 + i * 0.2, 1 + i * 0.1, 0.5 + i * 0.05],
    });
  }
  return patches;
}

function sumSquaredError(a: Float32Array, b: Float32Array): number {
  let total = 0;
  for (let index = 0; index < a.length; index += 1) {
    const delta = a[index]! - b[index]!;
    total += delta * delta;
  }
  return total;
}

test('sampled solver is deterministic per seed, bounded, and reports its sampling settings', () => {
  const patches = pairedPatches();
  const first = solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 4, seed: 12345 });
  const repeat = solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 4, seed: 12345 });

  assert.deepEqual(first.radiance, repeat.radiance);
  assert.deepEqual(first.standardError, repeat.standardError);
  assert.equal(first.samplesPerReceiver, 4);
  assert.equal(first.seed, 12345);
  assert.ok(first.standardError);
  assert.ok(first.standardError.every(Number.isFinite));
  assert.ok(first.radiance.every(value => Number.isFinite(value) && value >= 0));
  assert.throws(() => solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 65, seed: 1 }), /samplesPerReceiver/);
  assert.throws(() => solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 2, seed: -1 }), /unsigned/);
  assert.equal(TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER, 64);
});

test('one-patch source set correctly has no non-self samples or bounce', () => {
  const only: TerraDiffusePatch[] = [{
    center: [0, 0, 0], area: 1, normal: [0, 1, 0], albedo: [1, 1, 1], radiance: [12, 4, 2],
  }];
  const result = solveTerraDiffusePatchGiCpuSampled(only, { samplesPerReceiver: 8, seed: 0 });
  assert.deepEqual([...result.radiance], [0, 0, 0]);
  assert.equal(result.samplesPerReceiver, 0);
});

test('with two patches, every sampled source is the one non-self patch', () => {
  const patches: TerraDiffusePatch[] = [
    {
      center: [0, 0, 0], area: 1, normal: [0, 1, 0],
      albedo: [0.8, 0.7, 0.6], radiance: [0, 0, 0],
    },
    {
      center: [0, 1, 0], area: 1, normal: [0, -1, 0],
      albedo: [0.5, 0.5, 0.5], radiance: [2, 1, 0.5],
    },
  ];
  const full = solveTerraDiffusePatchGiCpu(patches);
  for (const seed of [0, 1, 7, 0x7fffffff, 0xffffffff]) {
    const sampled = solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 1, seed });
    assert.deepEqual(sampled.radiance, full, 'the receiver index must never be selected as its own source');
    assert.equal(sampled.standardError, null);
  }
});

test('uniform source sampling excludes the receiver and is unbiased in a reproducible multi-seed mean', (t) => {
  const patches = pairedPatches();
  const reference = solveTerraDiffusePatchGiCpu(patches);
  const seedCount = 2048;
  const total = new Float64Array(reference.length);
  for (let seed = 0; seed < seedCount; seed += 1) {
    const sample = solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 3, seed });
    for (let index = 0; index < total.length; index += 1) total[index] += sample.radiance[index]!;
  }
  let maxRelativeError = 0;
  for (let index = 0; index < total.length; index += 1) {
    const average = total[index]! / seedCount;
    const expected = reference[index]!;
    const relative = Math.abs(average - expected) / Math.max(Math.abs(expected), 1e-4);
    maxRelativeError = Math.max(maxRelativeError, relative);
  }
  assert.ok(maxRelativeError < 0.04, 'seed mean should converge to full solve; max relative error=' + maxRelativeError);
  t.diagnostic('samples=' + seedCount + ' seeds × 3 draws/receiver; max relative mean error=' + maxRelativeError.toFixed(5));
});

test('temporal accumulation reduces measured sample variance for a fixed scene, then resets when its blocker moves', (t) => {
  const patches = pairedPatches();
  const full = solveTerraDiffusePatchGiCpu(patches);
  const blockers = [];
  const signature = createTerraPatchGiTemporalSignature({
    patches, blockers, sourceValues: [4, 2, 0, 1],
  });
  const groups = 1024;
  const frames = 8;
  let rawErrorSquared = 0;
  let accumulatedErrorSquared = 0;
  const accumulatedTotal = new Float64Array(full.length);

  for (let group = 0; group < groups; group += 1) {
    const history = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.55, maxPatches: patches.length });
    let last: Float32Array | undefined;
    for (let frame = 0; frame < frames; frame += 1) {
      const seed = (0x31415926 + Math.imul(group, 0x9e3779b9) + Math.imul(frame, 0x85ebca6b)) >>> 0;
      const sample = solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 2, seed });
      if (frame === 0) rawErrorSquared += sumSquaredError(sample.radiance, full);
      last = history.accumulate(sample.radiance, signature).radiance;
    }
    accumulatedErrorSquared += sumSquaredError(last!, full);
    for (let index = 0; index < accumulatedTotal.length; index += 1) accumulatedTotal[index] += last![index]!;
  }

  const rawRms = Math.sqrt(rawErrorSquared / (groups * full.length));
  const accumulatedRms = Math.sqrt(accumulatedErrorSquared / (groups * full.length));
  let temporalMeanErrorSquared = 0;
  let referenceSquared = 0;
  for (let index = 0; index < full.length; index += 1) {
    const mean = accumulatedTotal[index]! / groups;
    const delta = mean - full[index]!;
    temporalMeanErrorSquared += delta * delta;
    referenceSquared += full[index]! * full[index]!;
  }
  const temporalMeanRelativeRms = Math.sqrt(temporalMeanErrorSquared / Math.max(referenceSquared, 1e-20));
  assert.ok(rawRms > 0, 'sampled estimator should expose measurable variance');
  assert.ok(accumulatedRms < rawRms * 0.85,
    'temporal history should reduce this measured fixed-scene sample variance: raw=' + rawRms + ', accumulated=' + accumulatedRms);
  assert.ok(temporalMeanRelativeRms < 0.08,
    'per-frame seed schedule should preserve the accumulated mean: relative RMS=' + temporalMeanRelativeRms);
  t.diagnostic(groups + ' groups × 8 frames × 2 draws/receiver; raw RMS error=' + rawRms.toFixed(6) +
    ', temporal RMS error=' + accumulatedRms.toFixed(6) +
    ', accumulated mean relative RMS=' + temporalMeanRelativeRms.toFixed(5));

  const history = createTerraPatchGiCpuTemporalAccumulator({ historyWeight: 0.95, maxPatches: patches.length });
  history.accumulate(new Float32Array(full.length).fill(5), signature);
  const movedBlocker = [{
    a: [2, 0.2, -2] as const,
    b: [2, 1.8, -2] as const,
    c: [2, 1, 2] as const,
  }];
  const movedSignature = createTerraPatchGiTemporalSignature({
    patches, blockers: movedBlocker, sourceValues: [4, 2, 0, 1],
  });
  const current = solveTerraDiffusePatchGiCpu(patches, movedBlocker);
  const reset = history.accumulate(current, movedSignature);
  assert.equal(reset.usedHistory, false);
  assert.deepEqual(reset.radiance, current, 'moved blocker must not retain old bright history');
});

test('invalid sample counts, seeds, and hard total work are rejected', () => {
  const patches = pairedPatches();
  assert.throws(() => solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 0, seed: 1 }), /samplesPerReceiver/);
  assert.throws(() => solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 1.5, seed: 1 }), /samplesPerReceiver/);
  assert.throws(() => solveTerraDiffusePatchGiCpuSampled(patches, { samplesPerReceiver: 1, seed: 0x1_0000_0000 }), /unsigned/);
});
