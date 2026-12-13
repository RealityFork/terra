import assert from 'node:assert/strict';
import test from 'node:test';
import {
  commitTerraSpecularIblViewerEnvironment,
  createTerraSpecularIblViewerTransactionQueue,
  decideTerraSpecularIblViewerFrame,
  packTerraSpecularIblViewerDiffuseUniforms,
} from '../src/terra/lighting/environment/specular-ibl-viewer-runtime.ts';

const direct = {
  requested: true,
  prepared: true,
  directionalShadows: false,
  ssao: false,
  clusterDraw: false,
  compactDraw: false,
};

test('compact worker SH is repacked into vec4[9] offsets and padded viewer input stays aligned', () => {
  const compact = Float32Array.from({ length: 27 }, (_, index) => index + 1);
  const packed = packTerraSpecularIblViewerDiffuseUniforms(compact, true);
  assert.equal(packed.length, 40);
  for (let coefficient = 0; coefficient < 9; coefficient += 1) {
    assert.deepEqual(
      Array.from(packed.slice(coefficient * 4, coefficient * 4 + 3)),
      Array.from(compact.slice(coefficient * 3, coefficient * 3 + 3)),
    );
    assert.equal(packed[coefficient * 4 + 3], 0);
  }
  assert.equal(packed[36], 1);
  assert.deepEqual(Array.from(packed.slice(37)), [0, 0, 0]);

  const viewerPacked = new Float32Array(36);
  for (let coefficient = 0; coefficient < 9; coefficient += 1) {
    viewerPacked.set([coefficient + 1, coefficient + 11, coefficient + 21, 0], coefficient * 4);
  }
  const repeated = packTerraSpecularIblViewerDiffuseUniforms(viewerPacked, false);
  assert.deepEqual(Array.from(repeated.slice(0, 36)), Array.from(viewerPacked));
  assert.equal(repeated[36], 0);
  assert.throws(() => packTerraSpecularIblViewerDiffuseUniforms(new Float32Array(28), true), /27 compact RGB or 36 padded/);
});

test('specular commit reads diffuse toggle state after asynchronous candidate preparation', async () => {
  let enabled = false;
  let resolveReady!: () => void;
  const ready = new Promise<void>((resolve) => { resolveReady = resolve; });
  const events: string[] = [];
  const candidate = { id: 7 };
  const commit = ready.then(() => commitTerraSpecularIblViewerEnvironment({
    candidate,
    getDiffuseIblEnabled: () => enabled,
    writeCandidateUniforms: (state, value) => events.push(`candidate:${state.id}:${value}`),
    writeBaselineUniforms: (state, value) => events.push(`baseline:${state.id}:${value}`),
    publish: (state) => events.push(`publish:${state.id}`),
  }));
  enabled = true;
  resolveReady();
  await commit;
  assert.deepEqual(events, ['candidate:7:true', 'baseline:7:true', 'publish:7']);
});

test('specular environment transactions serialize cleanup and coalesce queued requests to latest', async () => {
  const enqueue = createTerraSpecularIblViewerTransactionQueue();
  const events: string[] = [];
  let releaseFirst!: () => void;
  const firstGate = new Promise<void>((resolve) => { releaseFirst = resolve; });
  const first = enqueue(async () => {
    events.push('first-start');
    try {
      await firstGate;
      events.push('first-built');
      return 'stale candidate';
    } finally {
      events.push('first-disposed');
    }
  });
  const staleQueued = enqueue(async () => {
    events.push('stale-queued-start');
    return 'stale queued bytes';
  });
  const latest = enqueue(async () => {
    events.push('latest-start');
    return 'latest candidate';
  });
  assert.equal(await staleQueued, undefined, 'superseded queued request releases its captured input immediately');
  await Promise.resolve();
  assert.deepEqual(events, ['first-start']);
  releaseFirst();
  assert.equal(await first, 'stale candidate');
  assert.equal(await latest, 'latest candidate');
  assert.deepEqual(events, ['first-start', 'first-built', 'first-disposed', 'latest-start']);

  await assert.rejects(enqueue(async () => { throw new Error('setup failed'); }), /setup failed/);
  assert.equal(await enqueue(async () => 'after failure'), 'after failure');
});

test('specular transaction cancellation releases a queued HDR closure without running it', async () => {
  const enqueue = createTerraSpecularIblViewerTransactionQueue();
  const events: string[] = [];
  let releaseActive!: () => void;
  const activeGate = new Promise<void>((resolve) => { releaseActive = resolve; });
  const active = enqueue(async () => {
    events.push('active-start');
    await activeGate;
    events.push('active-end');
  });
  const queued = enqueue(async () => {
    events.push('queued-start');
    return 'must not run';
  });
  enqueue.cancelPending();
  assert.equal(await queued, undefined);
  releaseActive();
  await active;
  assert.deepEqual(events, ['active-start', 'active-end']);
});

test('specular viewer requires opt-in and a complete candidate', () => {
  assert.equal(decideTerraSpecularIblViewerFrame({ ...direct, requested: false }).enabled, false);
  assert.match(decideTerraSpecularIblViewerFrame({ ...direct, prepared: false }).reason, /complete HDR/);
  assert.equal(decideTerraSpecularIblViewerFrame(direct).enabled, true);
});

test('unsupported passes preserve baseline rendering with a specific status reason', () => {
  assert.match(decideTerraSpecularIblViewerFrame({ ...direct, directionalShadows: true }).reason, /turn off directional shadows/);
  assert.match(decideTerraSpecularIblViewerFrame({ ...direct, ssao: true }).reason, /turn off SSAO/);
  assert.match(decideTerraSpecularIblViewerFrame({ ...direct, clusterDraw: true }).reason, /Direct draw mode/);
  assert.match(decideTerraSpecularIblViewerFrame({ ...direct, compactDraw: true }).reason, /Direct draw mode/);
});
