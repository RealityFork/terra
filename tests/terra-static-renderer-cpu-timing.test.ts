import assert from 'node:assert/strict';
import test from 'node:test';
import { createStaticRendererCpuProfiler, measureStaticRendererSetup } from '../src/terra/renderer/static/static-renderer-cpu-timing.ts';

test('CPU timing accumulates synchronous spans and excludes gaps between them', () => {
  let time = 0;
  const profiler = createStaticRendererCpuProfiler({ sampleEvery: 2 }, () => time);
  assert.equal(profiler.beginFrame(), undefined);
  const frame = profiler.beginFrame()!;
  frame.start('prepare');
  time = 2;
  frame.start('shadow');
  time = 5;
  frame.start('prepare');
  time = 6;
  frame.stop();
  time = 100;
  frame.start('color');
  time = 105;
  frame.start('submit');
  time = 106;
  frame.stop();
  time = 400;
  frame.publish({ frameId: 9, mode: 'directional-shadow' });

  assert.deepEqual(profiler.status(9).sample, {
    frameId: 9, mode: 'directional-shadow', unit: 'milliseconds', duration: 12,
    phases: { prepare: 3, shadow: 3, color: 5, submit: 1 },
  });
  assert.equal(profiler.status(8).sample, null);
  assert.equal(profiler.status(undefined).sample, null);
  assert.ok(Object.isFrozen(profiler.status(9).sample!.phases));
});

test('setup timings track elapsed time and outcomes separately from CPU frame samples', async () => {
  let time = 2;
  const profiler = createStaticRendererCpuProfiler({ sampleEvery: 1 }, () => time);
  await assert.rejects(measureStaticRendererSetup(profiler, 'directional-shadow-pipelines', async () => {
    await Promise.resolve();
    time = 19;
    throw new Error('setup was rejected');
  }), /setup was rejected/);
  assert.deepEqual(profiler.status(undefined).setup['directional-shadow-pipelines'], {
    elapsedMilliseconds: 17, attempts: 1, outcome: 'rejected',
  });
  const value = await measureStaticRendererSetup(profiler, 'directional-shadow-pipelines', async () => {
    time = 24;
    return 'ready';
  });
  assert.equal(value, 'ready');
  assert.deepEqual(profiler.status(undefined).setup['directional-shadow-pipelines'], {
    elapsedMilliseconds: 5, attempts: 2, outcome: 'fulfilled',
  });
  assert.equal(profiler.status(undefined).sample, null);
  const original = Promise.resolve(42);
  assert.equal(measureStaticRendererSetup(undefined, 'base-pipelines', () => original), original);
});
