import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerDirectionalShadowController } from '../src/terra/viewer/lighting/viewer-directional-shadow-controller.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}

function fixture(overrides: Record<string, unknown> = {}) {
  const writes: unknown[] = [];
  const buffer = { destroyed: 0, destroy() { this.destroyed++; } };
  const map = { destroyed: 0, depthView: {}, comparisonSampler: {}, destroy() { this.destroyed++; } };
  const item = {
    instance: { visible: true, node: { worldMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) } },
    material: { alphaMode: 'OPAQUE' },
    primitive: { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 2]) },
  };
  const ctx = {
    terra: { device: { queue: { writeBuffer: (...args: unknown[]) => writes.push(args) } } },
    shadowLayout: {}, shadowUniformBuffer: {}, shadowOpaquePipeline: {}, shadowMirroredPipeline: {},
    shadowDoubleSidedPipeline: {}, shadowMirroredDoubleSidedPipeline: {}, drawItems: [item], requestSequence: 1,
    directionalShadowEnabled: false, directionalShadowUnavailable: '', shadowToggle: { checked: true, disabled: false },
    shadowStatus: { textContent: '' },
  };
  const dependencies = {
    createCasterBuffer: async () => buffer, createMap: async () => map,
    createReceiverBindGroup: async () => ({}), ...overrides,
  };
  const controller = createViewerDirectionalShadowController(ctx as any, dependencies as any);
  return { ctx, controller, buffer, map, writes };
}

test('successful setup owns the caster and map until release', async () => {
  const { ctx, controller, buffer, map, writes } = fixture();
  await controller.prepare([0, 0, 0], 1, false, 1);
  assert.equal(controller.state?.vertexCount, 3);
  assert.equal(ctx.shadowToggle.disabled, false);
  assert.equal(writes.length, 1);
  await controller.release();
  assert.equal(controller.state, undefined);
  assert.equal(buffer.destroyed, 1);
  assert.equal(map.destroyed, 1);
  assert.equal(ctx.shadowToggle.checked, false);
});

test('release detaches synchronously and waits for the GPU fence', async () => {
  const fence = deferred<void>();
  const { ctx, controller, buffer, map } = fixture();
  let fenceCalls = 0;
  (ctx.terra.device.queue as any).onSubmittedWorkDone = () => { fenceCalls++; return fence.promise; };
  await controller.prepare([0, 0, 0], 1, false, 1);
  const callsBeforeRelease = fenceCalls;
  controller.enabled = true;
  const retired = controller.release();
  assert.equal(controller.state, undefined);
  assert.equal(controller.enabled, false);
  assert.equal(fenceCalls, callsBeforeRelease);
  assert.equal(buffer.destroyed, 0);
  fence.resolve(); await retired;
  assert.equal(buffer.destroyed, 1);
  assert.equal(map.destroyed, 1);
});

test('release while setup is pending disposes late candidates and cannot publish them', async () => {
  const pending = deferred<any>();
  const { ctx, controller, buffer, map } = fixture({ createMap: () => pending.promise });
  const setup = controller.prepare([0, 0, 0], 1, false, 1);
  await Promise.resolve();
  const retired = controller.release();
  pending.resolve(map);
  await setup; await retired;
  assert.equal(controller.state, undefined);
  assert.equal(buffer.destroyed, 1);
  assert.equal(map.destroyed, 1);
  assert.equal(ctx.shadowToggle.disabled, true);
});

test('receiver setup error cleans both owned resources and reports fallback', async () => {
  const { ctx, controller, buffer, map } = fixture({ createReceiverBindGroup: async () => { throw Error('bad binding'); } });
  await controller.prepare([0, 0, 0], 1, false, 1);
  assert.equal(controller.state, undefined);
  assert.equal(buffer.destroyed, 1);
  assert.equal(map.destroyed, 1);
  assert.match(ctx.shadowStatus.textContent, /bad binding/);
});

test('animated and no-opaque scenes are rejected before allocating', async () => {
  let allocations = 0;
  const { ctx, controller } = fixture({ createCasterBuffer: async () => { allocations++; return {}; } });
  await controller.prepare([0, 0, 0], 1, true, 1);
  assert.match(ctx.shadowStatus.textContent, /animated/);
  ctx.drawItems[0]!.instance.visible = false;
  await controller.prepare([0, 0, 0], 1, false, 1);
  assert.match(ctx.shadowStatus.textContent, /no visible OPAQUE/);
  assert.equal(allocations, 0);
});
