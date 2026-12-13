import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerSsaoController } from '../src/terra/viewer/effects/viewer-ssao-controller.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function setup() {
  const statuses: string[] = [], binds: any[] = [], pipelines: any[] = [];
  let allocations = 0, failGroup = false;
  const device: any = { createBindGroup(descriptor: any) {
    allocations += 1;
    if (failGroup) throw new Error('shadow group failed');
    return { descriptor };
  } };
  const item = { instance: { visible: true }, material: { alphaMode: 'OPAQUE' as const, hasNormalMap: false } };
  const state: any = { device, modelLayout: {}, visibilityLayout: {}, shadowVisibilityLayout: {},
    requested: true, width: 64, height: 32, animationActive: false, drawItems: [item], shadow: undefined };
  const context: any = { read: () => state, setStatus: (text: string) => statuses.push(text),
    disable: () => { state.requested = false; }, pipelineForDrawItem: () => 'fallback-pipeline' };
  const pass: any = { setBindGroup(index: number, group: any) { binds.push([index, group]); },
    setPipeline(pipeline: any) { pipelines.push(pipeline); } };
  return { state, item, context, pass, statuses, binds, pipelines,
    allocations: () => allocations, failGroup: () => { failGroup = true; } };
}
function candidate(disposed: string[], name: string) {
  return { prepass: { outputTexture: { createView: () => name + '-view' },
    dispose() { disposed.push(name); } }, visibilityBindGroup: name + '-visibility' } as any;
}

test('stale SSAO setup is disposed and cannot overwrite a newer request', async () => {
  const mock = setup(), old = deferred<any>(), next = deferred<any>(), disposed: string[] = [];
  let calls = 0;
  const controller = createViewerSsaoController(mock.context, (() => (++calls === 1 ? old.promise : next.promise)) as any);
  const first = controller.ensure();
  assert.equal(controller.initializing, true);
  controller.release();
  mock.state.width = 128;
  const second = controller.ensure();
  old.resolve(candidate(disposed, 'old'));
  await first;
  assert.deepEqual(disposed, ['old']);
  assert.equal(controller.initializing, true, 'stale completion must not clear the new request');
  next.resolve(candidate(disposed, 'new'));
  await second;
  assert.equal(controller.enabled, true);
  assert.equal(controller.prepass, (await next.promise).prepass);
  controller.release();
  controller.release();
  assert.deepEqual(disposed, ['old', 'new']);
});

test('SSAO status and setup gate unsupported draws and animated scenes', async () => {
  const mock = setup();
  let allocations = 0;
  const controller = createViewerSsaoController(mock.context, (async () => { allocations += 1; return candidate([], 'unused'); }) as any);
  mock.state.animationActive = true;
  await controller.ensure();
  assert.equal(allocations, 0);
  assert.match(mock.statuses.at(-1)!, /animation/);
  mock.state.animationActive = false;
  mock.state.drawItems = [{ instance: { visible: true }, material: { alphaMode: 'MASK', hasNormalMap: false } },
    { instance: { visible: true }, material: { alphaMode: 'OPAQUE', hasNormalMap: true } }];
  await controller.ensure();
  assert.equal(allocations, 0);
  assert.match(mock.statuses.at(-1)!, /No supported OPAQUE/);
  mock.state.requested = false;
  controller.updateStatus();
  assert.match(mock.statuses.at(-1)!, /Disabled/);
});

test('visibility binding is reused per shadow owner and fails back to the direct pipeline', async () => {
  const mock = setup(), disposed: string[] = [];
  const controller = createViewerSsaoController(mock.context, (async () => candidate(disposed, 'ready')) as any);
  await controller.ensure();
  controller.bind(mock.pass, mock.item);
  assert.deepEqual(mock.binds[0], [3, 'ready-visibility']);
  const shadow = { map: { depthView: {}, comparisonSampler: {} } };
  mock.state.shadow = shadow;
  controller.bind(mock.pass, mock.item);
  controller.bind(mock.pass, mock.item);
  assert.equal(mock.allocations(), 1);
  assert.equal(mock.binds[1]![1], mock.binds[2]![1], 'same shadow and prepass reuse their bind group');
  mock.state.shadow = { map: { depthView: {}, comparisonSampler: {} } };
  mock.failGroup();
  controller.bind(mock.pass, mock.item);
  assert.equal(controller.enabled, false);
  assert.equal(mock.state.requested, false);
  assert.deepEqual(mock.pipelines, ['fallback-pipeline']);
  assert.deepEqual(disposed, ['ready']);
  assert.match(mock.statuses.at(-1)!, /baseline rendering continues.*shadow group failed/);
});

test('setup failure disables SSAO and keeps baseline rendering', async () => {
  const mock = setup();
  const controller = createViewerSsaoController(mock.context, (async () => { throw new Error('allocation failed'); }) as any);
  await controller.ensure();
  assert.equal(controller.enabled, false);
  assert.equal(controller.initializing, false);
  assert.equal(mock.state.requested, false);
  assert.match(mock.statuses.at(-1)!, /baseline rendering continues.*allocation failed/);
});
