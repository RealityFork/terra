import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraPatchGiGlbRenderScheduler,
  createTerraPatchGiGlbResourceController,
} from '../src/terra/gi/patch/patch-gi-glb-render-lifecycle.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

test('resource controller keeps old target on failed allocation and destroys stale resize candidates', async () => {
  type Target = { readonly id: string; destroyed: boolean };
  const pending = new Map<string, ReturnType<typeof deferred<Target>>>();
  const destroyed: string[] = [];
  const controller = createTerraPatchGiGlbResourceController<Target>({
    create: (width, height) => {
      const id = width + 'x' + height;
      const task = pending.get(id);
      if (!task) return Promise.resolve({ id, destroyed: false });
      return task.promise;
    },
    destroy: target => { target.destroyed = true; destroyed.push(target.id); },
  });

  const first = await controller.resize(4, 4);
  assert.equal(first?.id, '4x4');
  const failedTask = deferred<Target>();
  pending.set('8x8', failedTask);
  const failedResize = controller.resize(8, 8);
  failedTask.reject(new Error('mock OOM'));
  await assert.rejects(failedResize, /mock OOM/);
  assert.equal(controller.current, first);
  assert.deepEqual(destroyed, []);

  const staleTask = deferred<Target>();
  const latestTask = deferred<Target>();
  pending.set('16x16', staleTask);
  pending.set('32x24', latestTask);
  const staleResize = controller.resize(16, 16);
  const latestResize = controller.resize(32, 24);
  const latest: Target = { id: '32x24', destroyed: false };
  latestTask.resolve(latest);
  assert.equal(await latestResize, latest);
  assert.equal(controller.current, latest);
  assert.equal(first?.destroyed, true);
  staleTask.resolve({ id: '16x16', destroyed: false });
  assert.equal(await staleResize, undefined);
  assert.deepEqual(destroyed, ['4x4', '16x16']);
  assert.equal(controller.current, latest);
  controller.dispose();
  assert.equal(latest.destroyed, true);
  assert.deepEqual(destroyed, ['4x4', '16x16', '32x24']);
});

test('disposed resource controller destroys a candidate that resolves late and cannot resurrect it', async () => {
  type Target = { id: string; destroyed: boolean };
  const task = deferred<Target>();
  const destroyed: string[] = [];
  const controller = createTerraPatchGiGlbResourceController<Target>({
    create: () => task.promise,
    destroy: target => { target.destroyed = true; destroyed.push(target.id); },
  });
  const resizing = controller.resize(10, 10);
  controller.dispose();
  const late: Target = { id: 'late', destroyed: false };
  task.resolve(late);
  assert.equal(await resizing, undefined);
  assert.equal(controller.current, undefined);
  assert.equal(late.destroyed, true);
  assert.deepEqual(destroyed, ['late']);
  await assert.rejects(controller.resize(20, 20), /disposed/);
});

test('render scheduler coalesces slider and scene updates, never overlaps GPU work, and draws latest state next', async () => {
  const first = deferred<void>();
  let sceneVersion = 1;
  let lightX = 0;
  let active = 0;
  let maxActive = 0;
  const renderedSnapshots: string[] = [];
  let invocation = 0;
  const scheduler = createTerraPatchGiGlbRenderScheduler(async () => {
    invocation += 1;
    active += 1;
    maxActive = Math.max(maxActive, active);
    renderedSnapshots.push('scene=' + sceneVersion + ',light=' + lightX);
    if (invocation === 1) await first.promise;
    active -= 1;
  }, error => { throw error; });

  scheduler.request();
  await Promise.resolve();
  sceneVersion = 2;
  lightX = 4;
  scheduler.request();
  lightX = 8;
  scheduler.request();
  first.resolve();
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(invocation, 2);
  assert.equal(maxActive, 1);
  assert.deepEqual(renderedSnapshots, ['scene=1,light=0', 'scene=2,light=8']);
  scheduler.dispose();
});

test('disposing render scheduler while a frame is pending prevents later scene/slider renders', async () => {
  const first = deferred<void>();
  let invocation = 0;
  const scheduler = createTerraPatchGiGlbRenderScheduler(async () => {
    invocation += 1;
    await first.promise;
  }, error => { throw error; });
  scheduler.request();
  await Promise.resolve();
  scheduler.request();
  scheduler.dispose();
  first.resolve();
  await new Promise(resolve => setTimeout(resolve, 0));
  scheduler.request();
  assert.equal(invocation, 1);
});

test('requesting the already-current size cancels an older pending resize', async () => {
  type Target = { id: string; destroyed: boolean };
  const pending = deferred<Target>();
  const destroyed: string[] = [];
  const controller = createTerraPatchGiGlbResourceController<Target>({
    create: (width) => width === 8 ? pending.promise : Promise.resolve({ id: width + 'x4', destroyed: false }),
    destroy: target => { target.destroyed = true; destroyed.push(target.id); },
  });
  const current = await controller.resize(4, 4);
  const staleResize = controller.resize(8, 8);
  assert.equal(await controller.resize(4, 4), current);
  const stale: Target = { id: '8x8', destroyed: false };
  pending.resolve(stale);
  assert.equal(await staleResize, undefined);
  assert.equal(controller.current, current);
  assert.equal(stale.destroyed, true);
  assert.deepEqual(destroyed, ['8x8']);
  controller.dispose();
});
