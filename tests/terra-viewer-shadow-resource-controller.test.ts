import assert from 'node:assert/strict';
import test from 'node:test';
import { ViewerShadowResourceController } from '../src/terra/viewer/lighting/viewer-shadow-resource-controller.ts';

type Resource = { readonly name: string };

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

test('newer model request wins and stale A allocation is disposed once', async () => {
  const disposed: string[] = [];
  const controller = new ViewerShadowResourceController<Resource>((resource) => disposed.push(resource.name));
  const allocationA = deferred<Resource>();
  const allocationB = deferred<Resource>();

  const tokenA = controller.beginRequest();
  const preparedA = controller.prepare(tokenA, () => allocationA.promise);
  const tokenB = controller.beginRequest();
  const preparedB = controller.prepare(tokenB, () => allocationB.promise);

  const resourceA = { name: 'A' };
  allocationA.resolve(resourceA);
  assert.equal(await preparedA, undefined);
  assert.equal(controller.activeResource, undefined);
  assert.deepEqual(disposed, ['A']);

  const resourceB = { name: 'B' };
  allocationB.resolve(resourceB);
  assert.equal(await preparedB, resourceB);
  assert.equal(controller.activeResource, resourceB);
  assert.equal(controller.enable(), true);
  assert.equal(controller.enabled, true);

  controller.beginRequest();
  assert.deepEqual(disposed, ['A', 'B']);
  assert.equal(controller.activeResource, undefined);
});

test('disable during pending allocation invalidates and disposes the candidate', async () => {
  const disposed: string[] = [];
  const controller = new ViewerShadowResourceController<Resource>((resource) => disposed.push(resource.name));
  const allocation = deferred<Resource>();

  const token = controller.beginRequest();
  const prepared = controller.prepare(token, () => allocation.promise);
  controller.disable();

  const candidate = { name: 'cancelled' };
  allocation.resolve(candidate);
  assert.equal(await prepared, undefined);
  assert.equal(controller.activeResource, undefined);
  assert.equal(controller.enabled, false);
  assert.equal(controller.enable(), false);
  assert.deepEqual(disposed, ['cancelled']);
});

test('disable retains a published resource for later enable', async () => {
  const disposed: string[] = [];
  const controller = new ViewerShadowResourceController<Resource>((resource) => disposed.push(resource.name));
  const token = controller.beginRequest();
  const resource = { name: 'prepared' };

  assert.equal(await controller.prepare(token, async () => resource), resource);
  assert.equal(controller.enable(), true);
  controller.disable();

  assert.equal(controller.enabled, false);
  assert.equal(controller.activeResource, resource);
  assert.deepEqual(disposed, []);
  assert.equal(controller.enable(), true);
});

test('device loss disposal releases active and pending resources exactly once', async () => {
  const disposed: string[] = [];
  const controller = new ViewerShadowResourceController<Resource>((resource) => disposed.push(resource.name));
  const activeToken = controller.beginRequest();
  const active = { name: 'active' };
  await controller.prepare(activeToken, async () => active);
  assert.equal(controller.enable(), true);

  const pendingToken = controller.beginRequest();
  const pendingAllocation = deferred<Resource>();
  const pending = controller.prepare(pendingToken, () => pendingAllocation.promise);

  controller.dispose();
  assert.equal(controller.disposed, true);
  assert.equal(controller.activeResource, undefined);
  assert.equal(controller.enabled, false);
  assert.deepEqual(disposed, ['active']);

  const lateCandidate = { name: 'late-after-loss' };
  pendingAllocation.resolve(lateCandidate);
  assert.equal(await pending, undefined);
  assert.deepEqual(disposed, ['active', 'late-after-loss']);

  controller.dispose();
  assert.deepEqual(disposed, ['active', 'late-after-loss']);
  assert.throws(() => controller.beginRequest(), /disposed/);
  assert.equal(controller.enable(), false);
});

test('a stale allocator rejection is ignored while a current rejection propagates', async () => {
  const controller = new ViewerShadowResourceController<Resource>(() => {});
  const staleAllocation = deferred<Resource>();
  const staleToken = controller.beginRequest();
  const stalePreparation = controller.prepare(staleToken, () => staleAllocation.promise);
  controller.beginRequest();

  staleAllocation.reject(new Error('stale allocation failed'));
  assert.equal(await stalePreparation, undefined);

  const cause = new Error('current allocation failed');
  const currentToken = controller.beginRequest();
  await assert.rejects(controller.prepare(currentToken, async () => { throw cause; }), (error) => error === cause);
});

test('throwing disposer cannot leave active state published or prevent idempotent cleanup', async () => {
  let disposeCalls = 0;
  const controller = new ViewerShadowResourceController<Resource>(() => {
    disposeCalls += 1;
    throw new Error('GPU destroy failed');
  });
  const token = controller.beginRequest();
  const resource = { name: 'throws-on-destroy' };

  await controller.prepare(token, async () => resource);
  assert.equal(controller.enable(), true);
  controller.invalidate();

  assert.equal(controller.activeResource, undefined);
  assert.equal(controller.enabled, false);
  assert.equal(disposeCalls, 1);
  controller.invalidate();
  controller.dispose();
  controller.dispose();
  assert.equal(disposeCalls, 1);
  assert.equal(controller.disposed, true);
});

test('shared cached candidates are not disposed while retained or republished', async () => {
  const disposed: string[] = [];
  const controller = new ViewerShadowResourceController<Resource>((resource) => disposed.push(resource.name));
  const token = controller.beginRequest();
  const shared = { name: 'shared' };
  await controller.prepare(token, async () => shared);
  assert.equal(controller.enable(), true);

  const pending = deferred<Resource>();
  const repeatedPreparation = controller.prepare(token, () => pending.promise);
  controller.disable();
  pending.resolve(shared);

  assert.equal(await repeatedPreparation, undefined);
  assert.equal(controller.activeResource, shared);
  assert.equal(controller.enabled, false);
  assert.deepEqual(disposed, []);

  controller.dispose();
  assert.deepEqual(disposed, ['shared']);

  const duplicateDisposed: string[] = [];
  const duplicateController = new ViewerShadowResourceController<Resource>((resource) => duplicateDisposed.push(resource.name));
  const duplicateToken = duplicateController.beginRequest();
  await duplicateController.prepare(duplicateToken, async () => shared);
  assert.equal(await duplicateController.prepare(duplicateToken, async () => shared), shared);
  assert.equal(duplicateController.activeResource, shared);
  assert.deepEqual(duplicateDisposed, []);
  duplicateController.dispose();
  assert.deepEqual(duplicateDisposed, ['shared']);
});
