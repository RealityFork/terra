import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerPipelinePublicationOwner } from '../src/terra/viewer/viewer-pipeline-publication-owner.ts';
import { cleanupViewerFailedInitialization } from '../src/terra/viewer/viewer-lifetime.ts';

function setup() {
  const toggle = () => ({ checked: false, disabled: false });
  const status = () => ({ textContent: '' });
  const controls = { pbrUv1: toggle(), pbrUv1Status: status(), normalOcclusion: toggle(), normalOcclusionStatus: status(),
    specular: toggle(), specularStatus: status(), shadowStatus: status(), ssao: toggle(), ssaoStatus: status(),
    skinning: toggle(), skinningStatus: status() };
  const calls: string[] = [];
  const pipeline = {} as GPURenderPipeline;
  let active = true;
  let gate: Promise<void> | undefined;
  let failAuxiliary = false;
  const factory = {
    createPipeline: async (...args: unknown[]) => {
      calls.push('pipeline');
      if (gate) await gate;
      if (failAuxiliary && args[4] === true) throw new Error('required transparent pipeline failed');
      return pipeline;
    },
    createViewerPbrUv1PipelineVariants: async () => { throw new Error('uv1'); },
    createViewerNormalOcclusionPipelineVariants: async () => { throw new Error('normal'); },
    createViewerUnlitPipelineVariants: async () => ({}),
  } as any;
  const owner = createViewerPipelinePublicationOwner({
    device: {} as GPUDevice, format: 'rgba16float', factory, controls,
    isCurrent: () => active, specularAvailable: () => true, hasDiffuseEnvironment: () => false,
    canEnableSpecular: () => false, setSpecularWorker: value => calls.push('worker:' + value),
  });
  return { owner, controls, calls, setGate: (value: Promise<void>) => { gate = value; },
    failAuxiliary: () => { failAuxiliary = true; }, lose: () => { active = false; } };
}

test('publishes required pipelines and optional failures on the original paths', async () => {
  const x = setup();
  assert.equal(await x.owner.bootstrapMain(), true);
  assert.equal(x.owner.state.base?.length, 4);
  assert.equal(x.owner.state.pbrUv1, undefined);
  assert.match(x.controls.pbrUv1Status.textContent, /uv1/);
  assert.ok(x.owner.state.specular);
  assert.ok(x.calls.includes('worker:true'));
  assert.equal(await x.owner.bootstrapAuxiliary(), true);
  assert.equal(x.owner.state.transparent?.length, 4);
  assert.equal(x.owner.state.ssao?.length, 8);
  assert.equal(x.owner.state.skinning?.length, 4);
  x.owner.dispose();
  assert.equal(x.owner.state.base, undefined);
});

test('failed required auxiliary pipeline retires worker and GPU owners before device destruction', async () => {
  const x = setup();
  assert.equal(await x.owner.bootstrapMain(), true);
  assert.ok(x.calls.includes('worker:true'));
  x.failAuxiliary();
  await assert.rejects(x.owner.bootstrapAuxiliary(), /required transparent pipeline failed/);
  let resolveCsm!: () => void;
  const csmFence = new Promise<void>(resolve => { resolveCsm = resolve; });
  const events: string[] = [];
  const cleanup = cleanupViewerFailedInitialization({
    invalidatePipelines: () => { x.owner.invalidate(); events.push('invalidate'); },
    releaseSpecular: () => { events.push('worker disposed'); },
    releasePostprocess: () => { events.push('postprocess released'); },
    retireCsm: () => { events.push('csm retiring'); return csmFence; },
    retireCore: fence => fence.then(() => { events.push('core released'); }),
    destroyDevice: () => { events.push('device destroyed'); },
  });
  assert.equal(x.owner.state.specular, undefined);
  assert.deepEqual(events, ['invalidate', 'worker disposed', 'postprocess released', 'csm retiring']);
  resolveCsm();
  await cleanup;
  assert.deepEqual(events.slice(-2), ['core released', 'device destroyed']);
});

test('device loss or invalidation during async compilation blocks publication', async () => {
  const x = setup();
  let release!: () => void;
  x.setGate(new Promise<void>(resolve => { release = resolve; }));
  const result = x.owner.bootstrapMain();
  x.owner.invalidate();
  x.lose();
  release();
  assert.equal(await result, false);
  assert.equal(x.owner.state.base, undefined);
  assert.equal(x.calls.includes('worker:true'), false);
});
