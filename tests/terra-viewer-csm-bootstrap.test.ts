import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bootstrapViewerCsm } from '../src/terra/viewer/lighting/viewer-csm-bootstrap.ts';

(globalThis as any).GPUBufferUsage = { UNIFORM: 1, COPY_DST: 2 };
(globalThis as any).GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
function fixture() {
  let current = true, uniformDisposed = 0, controllerDisposed = 0, maskDisposed = 0;
  const uniform = { destroy: () => { uniformDisposed++; } };
  const gpu = {
    createBuffer: () => uniform,
    createBindGroupLayout: () => ({}), createBindGroup: () => ({}), createPipelineLayout: () => ({}),
  };
  const controller = { casterMatrixBindGroupLayout: {}, receiverBindGroupLayout: {}, config: {},
    dispose: () => { controllerDisposed++; } };
  const mask = { dispose: () => { maskDisposed++; } };
  const input = { device: gpu, sceneUniformBuffer: {}, diffuseShUniformBuffer: {}, shadowUniformBuffer: {},
    materialLayout: {}, modelLayout: {}, sceneUniformBytes: 112, diffuseShUniformBytes: 160, shadowUniformBytes: 96,
    isCurrent: () => current };
  const factories = { createController: async () => controller, createMaskLifecycle: () => mask };
  return { input, factories, controller, mask, setCurrent: (value: boolean) => { current = value; },
    get uniformDisposed() { return uniformDisposed; }, get controllerDisposed() { return controllerDisposed; },
    get maskDisposed() { return maskDisposed; } };
}

test('complete CSM bootstrap transfers resource ownership to viewer', async () => {
  const f = fixture();
  const result = await bootstrapViewerCsm(f.input as any, f.factories as any);
  assert.equal(result.status, 'ready');
  if (result.status === 'ready') {
    assert.equal(result.resources.controller, f.controller);
    assert.equal(result.resources.maskLifecycle, f.mask);
  }
  assert.equal(f.uniformDisposed, 0);
  assert.equal(f.controllerDisposed, 0);
});

test('stale async bootstrap retires partial resources instead of publishing', async () => {
  const f = fixture();
  const pending = deferred<any>();
  f.factories.createController = () => pending.promise;
  const result = bootstrapViewerCsm(f.input as any, f.factories as any);
  f.setCurrent(false);
  pending.resolve(f.controller);
  assert.equal((await result).status, 'stale');
  assert.equal(f.uniformDisposed, 1);
  assert.equal(f.controllerDisposed, 1);
  assert.equal(f.maskDisposed, 0);
});

test('failed bootstrap waits for mask retirement before releasing controller and uniforms', async () => {
  const f = fixture();
  const pending = deferred<void>();
  f.factories.createMaskLifecycle = () => ({ dispose: () => pending.promise }) as any;
  f.input.device.createPipelineLayout = () => { throw Error('layout failure'); };
  let finished = false;
  const result = bootstrapViewerCsm(f.input as any, f.factories as any).then(value => { finished = true; return value; });
  await Promise.resolve(); await Promise.resolve();
  assert.equal(finished, false);
  assert.equal(f.controllerDisposed, 0);
  assert.equal(f.uniformDisposed, 0);
  pending.resolve();
  assert.equal((await result).status, 'unavailable');
  assert.equal(f.controllerDisposed, 1);
  assert.equal(f.uniformDisposed, 1);
});

test('failure after mask allocation cleans all owned resources', async () => {
  const f = fixture();
  f.input.device.createPipelineLayout = () => { throw Error('layout failure'); };
  const result = await bootstrapViewerCsm(f.input as any, f.factories as any);
  assert.equal(result.status, 'unavailable');
  if (result.status === 'unavailable') assert.match(result.reason, /layout failure/);
  assert.equal(f.uniformDisposed, 1);
  assert.equal(f.controllerDisposed, 1);
  assert.equal(f.maskDisposed, 1);
});
