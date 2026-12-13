import assert from 'node:assert/strict';
import { setImmediate } from 'node:timers/promises';
import test from 'node:test';
import { createApp, type FrameDriver, type RuntimeError, type SystemRef } from '../src/terra/runtime/index.ts';
import { createKeyboardInput } from '../src/terra/modules/input.ts';
import { createTerraEcsModule, createTerraEcsWorld, defineTerraComponent } from '../src/terra/modules/ecs.ts';
import { createTerraRenderModule } from '../src/terra/modules/render.ts';
import { createPresentationBuffer } from '../src/terra/modules/presentation.ts';
import { createRegionStateStore } from '../src/terra/modules/region-state.ts';

test('fixed ticks, deferred graph edits, and pause use the same manual schedule', () => {
  const app = createApp({ fixedStep: .02, maxFrameDt: .2, maxSubSteps: 2 });
  const calls: string[] = [];
  app.use({ id: 'first', install({ system, scope }) {
    system({ id: 'collect', phase: 'collect', run: () => { calls.push('collect'); return undefined; } });
    system({ id: 'tick', phase: 'fixed', run: frame => {
      calls.push('tick' + frame.tickIndex);
      if (!frame.tickIndex) app.defer(scope, () => {
        app.use({ id: 'deferred', install({ system }) {
          system({ id: 'new', phase: 'frame', run: () => { calls.push('new'); return undefined; } });
          return undefined;
        } }, { scope });
        return undefined;
      });
      return undefined;
    } });
    system({ id: 'frame', phase: 'frame', run: frame => {
      calls.push('frame:' + frame.simulationPaused + ':' + frame.alpha.toFixed(2));
      return undefined;
    } });
    for (const phase of ['extract', 'render', 'retire'] as const) system({ id: phase, phase, run: () => {
      calls.push(phase);
      return undefined;
    } });
    return undefined;
  } });
  app.step(.105);
  assert.deepEqual(calls, ['collect', 'tick0', 'tick1', 'frame:false:0.25', 'extract', 'render', 'retire']);
  assert.equal(app.discardedSimulationTime, .06);
  calls.length = 0;
  app.setSimulationPaused(true);
  app.step(.13);
  assert.deepEqual(calls, ['collect', 'frame:true:1.00', 'new', 'extract', 'render', 'retire']);
  app.setSimulationPaused(false);
  calls.length = 0;
  app.step(.02);
  assert.deepEqual(calls.slice(0, 3), ['collect', 'tick2', 'frame:false:0.00']);
  app.dispose();
  assert.throws(() => app.step(0), { code: 'state' });
});

test('module dependencies, cycle validation, and installation rollback release acquired scopes', () => {
  const app = createApp();
  const released: string[] = [];
  const supplierScope = app.root.child('services');
  let supplierRef: SystemRef;
  const supplier = app.use({ id: 'supplier', install({ scope, system }) {
    scope.own({}, () => released.push('supplier'));
    supplierRef = system({ id: 's', phase: 'frame', run: () => undefined });
    return undefined;
  } }, { scope: supplierScope });
  app.use({ id: 'consumer', requires: [supplier], install({ scope, system }) {
    scope.own({}, () => released.push('consumer'));
    system({ id: 's', phase: 'frame', after: [supplierRef!], run: () => undefined });
    return undefined;
  } });
  assert.throws(() => supplierScope.dispose(), { code: 'dependency' });
  assert.equal(supplierScope.closed, false);
  assert.throws(() => app.use({ id: 'cycle', install({ scope, system }) {
    scope.own({}, () => released.push('rollback'));
    system({ id: 'loop', phase: 'frame', before: [supplierRef!], after: [supplierRef!], run: () => undefined });
    return undefined;
  } }), { code: 'system-order' });
  assert.deepEqual(app.inspectModules().map(m => m.id), ['supplier', 'consumer']);
  assert.deepEqual(app.inspectSchedule().frame.map(s => s.moduleId), ['supplier', 'consumer']);
  app.dispose();
  assert.deepEqual(released, ['rollback', 'consumer', 'supplier']);
});

test('closing a scope in a callback skips later systems and cleanup survives a frame error', () => {
  const errors: RuntimeError[] = [];
  const trace: string[] = [];
  const app = createApp({ onError: error => errors.push(error) });
  const session = app.root.child('session');
  app.use({ id: 'session', install({ scope, system }) {
    scope.own({}, () => trace.push('release'));
    system({ id: 'close', phase: 'frame', run: () => {
      session.dispose();
      assert.equal(scope.closed, true);
      trace.push('closed');
      throw new Error('frame broken');
    } });
    system({ id: 'skip', phase: 'frame', run: () => { trace.push('skip'); return undefined; } });
    return undefined;
  } }, { scope: session });
  app.use({ id: 'view', install({ system }) {
    system({ id: 'draw', phase: 'render', run: () => { trace.push('draw'); return undefined; } });
    return undefined;
  } });
  assert.throws(() => app.step(0), { code: 'system' });
  assert.deepEqual(trace, ['closed', 'release']);
  assert.equal(errors[0]?.location.systemId, 'close');
  assert.equal(app.inspectModules().length, 1);
  app.dispose();
});

test('tasks publish in collect, cancelled generations release even after scope closure', async () => {
  const app = createApp();
  const scope = app.root.child('region');
  const applied: number[] = [], released: number[] = [];
  let resolveOld!: (n: number) => void;
  const definition = {
    key: 'asset',
    apply(value: { n: number }) { applied.push(value.n); return undefined; },
    release(value: { n: number }) { released.push(value.n); },
  };
  const old = scope.task({ ...definition, run: () => new Promise(resolve => { resolveOld = n => resolve({ n }); }) });
  await setImmediate();
  scope.task({ ...definition, run: async () => ({ n: 2 }) });
  await setImmediate();
  assert.equal(old.signal.aborted, true);
  assert.deepEqual(applied, []);
  app.step(0);
  assert.deepEqual(applied, [2]);
  scope.dispose();
  resolveOld(1);
  await setImmediate();
  assert.deepEqual(released, [2, 1]);
  assert.deepEqual(applied, [2]);
  app.dispose();
});

test('queued fixed events survive zero-tick frames and commands use a snapshot', () => {
  const app = createApp({ fixedStep: .02 });
  const events = app.channel<number>(app.root, 'fixed');
  const received: number[] = [];
  const commands: number[] = [];
  events.subscribe(app.root, value => {
    received.push(value);
    if (value < 2) events.publish(value + 1);
    return undefined;
  });
  events.publish(1);
  app.command(app.root, () => {
    commands.push(1);
    app.command(app.root, () => { commands.push(2); return undefined; });
    return undefined;
  });
  app.step(.005);
  assert.deepEqual(received, []);
  assert.deepEqual(commands, [1, 2]);
  app.step(.02);
  assert.deepEqual(received, [1]);
  app.step(.02);
  assert.deepEqual(received, [1, 2]);
  app.dispose();
});

test('automatic frame driver is idempotent and restart excludes idle time', () => {
  const pending = new Map<number, (time: number) => void>();
  let next = 0;
  const driver: FrameDriver = {
    request(callback) { pending.set(++next, callback); return next; },
    cancel(id) { pending.delete(id); },
  };
  const run = (now: number) => {
    const [id, callback] = [...pending][0]!;
    pending.delete(id);
    callback(now);
  };
  const trace: number[] = [];
  const app = createApp({ driver });
  app.use({ id: 'clock', install({ system }) {
    system({ id: 'dt', phase: 'frame', run: frame => { trace.push(frame.frameDt); return undefined; } });
    return undefined;
  } });
  app.start(); app.start();
  assert.equal(pending.size, 1);
  assert.throws(() => app.step(0), { code: 'state' });
  run(10); run(30);
  app.stop(); app.start();
  run(600);
  assert.deepEqual(trace, [0, .02, 0]);
  app.dispose();
  assert.equal(pending.size, 0);
});

test('keyboard transitions are consumed once across fixed steps and cleared by pause', () => {
  const target = new EventTarget();
  const input = createKeyboardInput(target);
  const app = createApp({ fixedStep: .02 });
  const events: string[][] = [];
  app.use(input.module);
  app.use({ id: 'player', install({ system }) {
    system({ id: 'input', phase: 'fixed', run: () => { events.push([...input.consumeFixed().pressed]); return undefined; } });
    return undefined;
  } });
  target.dispatchEvent(Object.assign(new Event('keydown'), { code: 'Space' }));
  app.step(.04);
  assert.deepEqual(events, [['Space'], []]);
  assert.equal(input.isDown('Space'), true);
  app.setSimulationPaused(true);
  target.dispatchEvent(Object.assign(new Event('keydown'), { code: 'KeyQ' }));
  app.step(.02);
  app.setSimulationPaused(false);
  app.step(.02);
  assert.deepEqual(events, [['Space'], [], []]);
  app.dispose();
  assert.equal(input.isDown('Space'), false);
});

test('versioned Terra ECS removals and dirty publications keep reused entity IDs separate', () => {
  const app = createApp();
  const session = app.root.child('session');
  const world = createTerraEcsWorld();
  const commits: { creates: number; updates: number; removes: number }[] = [];
  const presentation = createPresentationBuffer<{ x: number }>({
    validate: () => undefined,
    publish: batch => {
      commits.push({ creates: batch.creates.length, updates: batch.updates.length, removes: batch.removes.length });
      return undefined;
    },
  });
  const bridge = createTerraEcsModule({ app, session, world, simulate: () => undefined, read: () => ({ x: 1 }), presentation });
  app.use(bridge.module, { scope: session });
  const a = world.createEntity();
  bridge.bind(a, 'player');
  app.step(0);
  const old = bridge.renderHandle(a)!;
  bridge.command(world => {
    world.destroyEntity(a);
    const b = world.createEntity();
    assert.equal(world.isAlive(a), false);
    assert.equal(b.index, a.index);
    assert.equal(b.generation, a.generation + 1);
    bridge.bind(b, 'player');
    bridge.markDirty(a);
    return undefined;
  });
  app.step(.02);
  assert.equal(presentation.valid(old), false);
  assert.deepEqual(commits, [{ creates: 1, updates: 0, removes: 0 }, { creates: 1, updates: 0, removes: 1 }]);
  app.dispose();
  assert.deepEqual(commits.at(-1), { creates: 0, updates: 0, removes: 1 });
});

test('Terra ECS queries join component stores and snapshots keep stale handles isolated', () => {
  const world = createTerraEcsWorld();
  const other = createTerraEcsWorld();
  const Position = defineTerraComponent<{ x: number }>('position');
  const Active = defineTerraComponent<true>('active');
  const a = world.createEntity(), b = world.createEntity();
  world.set(a, Position, { x: 1 });
  world.set(b, Position, { x: 2 });
  world.set(b, Active, true);
  const snapshot = world.query(Position);
  const all = world.query();
  assert.deepEqual(world.query(Position, Active), [b]);
  assert.deepEqual(world.query(Active, Position, Active), [b]);
  assert.equal(world.get(b, Position)?.x, 2);
  assert.equal(other.isAlive(a), false);
  const destroyed: number[] = [];
  const stop = world.onDestroy(entity => { destroyed.push(entity.index); });
  world.destroyEntity(a);
  assert.deepEqual(world.query(), [b]);
  const recycled = world.createEntity();
  assert.deepEqual(new Set(all), new Set([a, b]));
  assert.deepEqual(new Set(world.query()), new Set([recycled, b]));
  assert.deepEqual(snapshot, [a, b]);
  assert.equal(world.get(a, Position), undefined);
  assert.throws(() => world.set(a, Active, true), /stale/);
  assert.equal(world.has(recycled, Position), false);
  assert.deepEqual(world.query(Position), [b]);
  assert.equal(world.remove(b, Active), true);
  assert.deepEqual(world.query(Position, Active), []);
  stop();
  world.dispose();
  world.dispose();
  other.dispose();
  assert.deepEqual(destroyed, [a.index]);
  assert.throws(() => world.createEntity(), /disposed/);
});

test('render adapter extracts a batch before drawing and submits targets in dependency order', () => {
  const app = createApp();
  const calls: string[] = [];
  const main = { viewProjectionMatrix: [], cameraPosition: [0,0,2] as const };
  const portrait = { viewProjectionMatrix: [], cameraPosition: [0,0,4] as const };
  const opts = { sprites: { hud: [] } };
  app.use(createTerraRenderModule({
    renderer: { render(frame, options) {
      calls.push(frame === portrait ? 'portrait' : 'main');
      if (frame === main) assert.equal(options,opts);
    } },
    submissions() {
      calls.push('extract');
      return [{ frame: portrait }, { frame: main, options: opts }];
    },
  }));
  app.use({ id: 'extract-tail', install({ system }) {
    system({ id: 'record', phase: 'extract', run() { calls.push('extract tail'); return undefined; } });
    return undefined;
  } });
  app.step(0);
  assert.deepEqual(calls, ['extract','extract tail','portrait','main']);
  app.dispose();
});

test('saved logical changes survive region reloads without keeping runtime references', () => {
  const store = createRegionStateStore<{ opened: boolean }>();
  const source = [{ id: 'door', value: { opened: false } }, { id: 'window', value: { opened: false } }];
  const active = store.restore(source);
  active[0]!.value.opened = true;
  store.save('door', active[0]!.value);
  store.remove('window');
  active[0]!.value.opened = false;
  assert.deepEqual(store.restore(source), [{ id: 'door', value: { opened: true } }]);
});
