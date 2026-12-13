import { checkSynchronous, RuntimeScope, type ScopeHost } from './scope.ts';
import {
  phases, RuntimeError, type App, type AppOptions, type AppState, type EventChannel, type FrameContext,
  type FrameDriver, type Module, type ModuleHandle, type Phase, type Scope, type SystemDefinition, type SystemRef,
} from './types.ts';

type System = SystemDefinition & { readonly ref: SystemRef; readonly scope: RuntimeScope };
type Installed = { id: string; handle: ModuleHandle; scope: RuntimeScope; systems: readonly System[]; requires: readonly ModuleHandle[] };
type ScopedCallback = { scope: RuntimeScope; run: () => undefined };
type Schedule = Map<Phase, readonly System[]>;
type Channel = { scope: RuntimeScope; phase: Phase; snapshot(): (frame: FrameContext) => void };

const defaultDriver: FrameDriver = {
  request(callback) { return globalThis.requestAnimationFrame(callback); },
  cancel(id) { globalThis.cancelAnimationFrame(id); },
};
function handle<T>() { return Object.freeze({}) as T; }

function orderSystems(modules: Iterable<Installed>, newSystems: readonly System[]): Schedule {
  const all = [...modules].flatMap(module => module.systems).concat(newSystems);
  const byRef = new Map(all.map(system => [system.ref, system]));
  const prospective = new Set(newSystems);
  const result: Schedule = new Map();
  for (const phase of phases) {
    const systems = all.filter(system => system.phase === phase);
    const incoming = new Map(systems.map(system => [system, 0]));
    const outgoing = new Map(systems.map(system => [system, new Set<System>()]));
    for (const system of systems) {
      const add = (ref: SystemRef, before: boolean) => {
        const other = byRef.get(ref);
        if (!other && !prospective.has(system)) return; // Removed optional ordering constraints are inert.
        if (!other || other.phase !== phase) {
          throw new RuntimeError('system-order', 'System ordering requires a live reference in the same phase',
            { ...system.scope.location, systemId: system.id, phase });
        }
        const [from, to] = before ? [system, other] : [other, system];
        if (!outgoing.get(from)!.has(to)) {
          outgoing.get(from)!.add(to);
          incoming.set(to, incoming.get(to)! + 1);
        }
      };
      for (const ref of system.before ?? []) add(ref, true);
      for (const ref of system.after ?? []) add(ref, false);
    }
    const ordered: System[] = [];
    while (incoming.size) {
      // Map order implements a stable tie-break among currently unblocked systems.
      let next: System | undefined;
      for (const [candidate, count] of incoming) if (!count) { next = candidate; break; }
      if (!next) {
        const blocked = incoming.keys().next().value!;
        throw new RuntimeError('system-order', 'System dependency cycle',
          { ...blocked.scope.location, systemId: blocked.id, phase });
      }
      incoming.delete(next);
      ordered.push(next);
      for (const dependent of outgoing.get(next)!) incoming.set(dependent, incoming.get(dependent)! - 1);
    }
    result.set(phase, ordered);
  }
  return result;
}

export function createApp(options: AppOptions = {}): App {
  return new RuntimeApp(options);
}

class RuntimeApp implements App, ScopeHost {
  readonly root = new RuntimeScope(this, 'root');
  readonly #modules = new Map<ModuleHandle, Installed>();
  readonly #claimed = new WeakMap<object, RuntimeScope>();
  readonly #closures = new Set<RuntimeScope>();
  readonly #channels = new Set<Channel>();
  #schedule = orderSystems([], []);
  #deferred: ScopedCallback[] = [];
  #commands: ScopedCallback[] = [];
  #completed: ScopedCallback[] = [];
  #cleanupQueue: (() => void)[] = [];
  #state: AppState = 'stopped';
  #executing = false;
  #boundary = false;
  #installing = false;
  #finishing = false;
  #raf: number | undefined;
  #lastMs: number | undefined;
  #epoch = 0;
  #paused = false;
  #accumulator = 0;
  #frameIndex = 0;
  #tickIndex = 0;
  #discarded = 0;
  readonly #fixedDt: number;
  readonly #maxFrameDt: number;
  readonly #maxSubSteps: number;
  readonly #driver: FrameDriver;
  readonly #onError: NonNullable<AppOptions['onError']>;

  constructor(options: AppOptions) {
    this.#fixedDt = options.fixedStep ?? 1 / 60;
    this.#maxFrameDt = options.maxFrameDt ?? .1;
    this.#maxSubSteps = options.maxSubSteps ?? 5;
    if (![this.#fixedDt, this.#maxFrameDt].every(n => Number.isFinite(n) && n > 0) ||
        !Number.isSafeInteger(this.#maxSubSteps) || this.#maxSubSteps < 1) {
      throw new RuntimeError('time', 'Invalid frame clock settings');
    }
    this.#driver = options.driver ?? defaultDriver;
    this.#onError = options.onError ?? (error => console.error(error));
  }

  get state() { return this.#state; }
  get discardedSimulationTime() { return this.#discarded; }

  #assertLive() {
    if (this.#state === 'disposed') throw new RuntimeError('state', 'App is disposed');
  }

  #assertGraphBoundary() {
    this.#assertLive();
    if ((this.#executing && !this.#boundary) || this.#installing || this.#finishing) {
      throw new RuntimeError('state', 'Change modules at a frame boundary through app.defer');
    }
  }

  #local(scope: Scope): RuntimeScope {
    if (!(scope instanceof RuntimeScope) || scope.host !== this) throw new RuntimeError('scope', 'Scope belongs to another app');
    return scope;
  }

  use(module: Module, options: { scope?: Scope } = {}): ModuleHandle {
    this.#assertGraphBoundary();
    const parent = this.#local(options.scope ?? this.root);
    parent.assertOpen();
    if (!module.id.trim() || [...this.#modules.values()].some(item => item.id === module.id && !item.scope.closed)) {
      throw new RuntimeError('duplicate', 'Invalid or duplicate module ID', { ...parent.location, moduleId: module.id });
    }
    const requires = Object.freeze([...(module.requires ?? [])]);
    if (new Set(requires).size !== requires.length || requires.some(ref => this.#modules.get(ref)?.scope.closed !== false)) {
      throw new RuntimeError('dependency', 'Module requires a live handle from this app', { ...parent.location, moduleId: module.id });
    }
    const scope = new RuntimeScope(this, parent.id + '/' + module.id, parent, module.id);
    const systems: System[] = [];
    this.#installing = true;
    try {
      checkSynchronous(module.install(Object.freeze({
        scope,
        system: (definition: SystemDefinition): SystemRef => {
          if (!this.#installing || scope.closed || this.#modulesHasScope(scope)) {
            throw new RuntimeError('scope', 'Registration is only valid during install', scope.location);
          }
          const { id, phase, run } = definition;
          const location = { ...scope.location, systemId: id, phase };
          if (!id.trim() || systems.some(system => system.id === id)) throw new RuntimeError('duplicate', 'Invalid or duplicate system ID', location);
          if (!phases.includes(phase) || typeof run !== 'function') throw new RuntimeError('system-order', 'Invalid system definition', location);
          const ref = handle<SystemRef>();
          systems.push({ id, phase, run, ref, scope, before: [...definition.before ?? []], after: [...definition.after ?? []] });
          return ref;
        },
      })), 'Module install', scope);
      scope.assertOpen();
      const liveModules = [...this.#modules.values()].filter(item => !item.scope.closed);
      if (requires.some(ref => !liveModules.some(item => item.handle === ref))) {
        throw new RuntimeError('dependency', 'A required module closed during installation', scope.location);
      }
      const schedule = orderSystems(liveModules, systems);
      const ref = handle<ModuleHandle>();
      this.#modules.set(ref, { id: module.id, handle: ref, scope, requires, systems });
      this.#schedule = schedule;
      return ref;
    } catch (error) {
      this.close(scope);
      if (error instanceof RuntimeError) throw error;
      throw new RuntimeError('install', 'Module install failed', scope.location, error);
    } finally {
      this.#installing = false;
      if (!this.#executing || this.#boundary) this.#flushClosures();
    }
  }

  #modulesHasScope(scope: RuntimeScope) {
    for (const item of this.#modules.values()) if (item.scope === scope) return true;
    return false;
  }

  remove(ref: ModuleHandle): void {
    this.#assertGraphBoundary();
    const module = this.#modules.get(ref);
    if (!module || module.scope.closed) throw new RuntimeError('dependency', 'Stale or foreign module handle');
    this.close(module.scope);
  }

  claim(value: unknown, scope: RuntimeScope): () => void {
    if ((!value || typeof value !== 'object') && typeof value !== 'function') return () => {};
    const object = value as object;
    if (this.#claimed.has(object)) throw new RuntimeError('ownership', 'Value already has an owner in this app', scope.location);
    this.#claimed.set(object, scope);
    return () => { this.#claimed.delete(object); };
  }

  cleanup(scope: RuntimeScope, release: () => void): void {
    const run = () => {
      try {
        const result = release() as unknown;
        if (result && typeof (result as PromiseLike<unknown>).then === 'function') {
          void Promise.resolve(result).catch(error => this.report(new RuntimeError('cleanup', 'Async release failed', scope.location, error)));
        }
      } catch (error) {
        this.report(new RuntimeError('cleanup', 'Release failed', scope.location, error));
      }
    };
    if (this.#executing && !this.#finishing) this.#cleanupQueue.push(run);
    else run();
  }

  close(scope: RuntimeScope): void {
    if (scope.closed) return;
    if (scope === this.root && this.#state !== 'disposed') { this.dispose(); return; }
    const inside = (candidate: RuntimeScope) => {
      for (let parent: RuntimeScope | undefined = candidate; parent; parent = parent.parent) if (parent === scope) return true;
      return false;
    };
    for (const module of this.#modules.values()) {
      if (!module.scope.closed && !inside(module.scope) && module.requires.some(ref => inside(this.#modules.get(ref)!.scope))) {
        throw new RuntimeError('dependency', 'Closing this scope would remove a required module', module.scope.location);
      }
    }
    const closing: RuntimeScope[] = [];
    scope.markClosed(closing);
    this.#closures.add(scope);
    for (const item of closing) item.controller.abort();
    if (!this.#executing && !this.#installing) this.#flushClosures();
  }

  #flushClosures(): void {
    if (this.#finishing) return;
    this.#finishing = true;
    try {
      let rebuild = false;
      while (this.#closures.size || this.#cleanupQueue.length) {
        // Required modules always precede their dependents at installation.
        const closedModules = [...this.#modules.values()].filter(item => item.scope.closed).reverse();
        for (const item of closedModules) {
          this.#modules.delete(item.handle);
          item.scope.finish();
          rebuild = true;
        }
        const closing = [...this.#closures];
        this.#closures.clear();
        for (const scope of closing) scope.finish();
        for (const release of this.#cleanupQueue.splice(0)) release();
      }
      if (rebuild) this.#schedule = orderSystems(this.#modules.values(), []);
      this.#deferred = this.#deferred.filter(item => !item.scope.closed);
      this.#completed = this.#completed.filter(item => !item.scope.closed);
      this.#commands = this.#commands.filter(item => !item.scope.closed);
    } finally { this.#finishing = false; }
  }

  #operation(queue: ScopedCallback[], target: Scope, run: () => undefined) {
    this.#assertLive();
    const scope = this.#local(target);
    scope.assertOpen();
    queue.push({ scope, run });
  }
  defer(scope: Scope, run: () => undefined) { this.#operation(this.#deferred, scope, run); }
  command(scope: Scope, run: () => undefined) { this.#operation(this.#commands, scope, run); }
  collect(scope: RuntimeScope, run: () => undefined) {
    if (!scope.closed) this.#completed.push({ scope, run });
  }

  channel<T>(target: Scope, phase: Phase): EventChannel<T> {
    this.#assertLive();
    const scope = this.#local(target);
    scope.assertOpen();
    if (!phases.includes(phase)) throw new RuntimeError('system-order', 'Invalid event phase', scope.location);
    let queue: T[] = [];
    const subscriptions = new Set<{ scope: RuntimeScope; run: (value: T, frame: FrameContext) => undefined; detach: () => void }>();
    const channel: Channel = { scope, phase, snapshot: () => {
      const events = queue;
      queue = [];
      const handlers = [...subscriptions];
      return frame => {
        for (const event of events) for (const item of handlers) {
          if (scope.closed || item.scope.closed || !subscriptions.has(item)) continue;
          this.#invoke(item.scope, 'Event handler', () => item.run(event, frame), phase);
        }
      };
    } };
    this.#channels.add(channel);
    scope.addCleanup(() => {
      this.#channels.delete(channel);
      for (const item of subscriptions) item.detach();
      subscriptions.clear();
      queue = [];
    });
    return {
      publish(value) { scope.assertOpen(); queue.push(value); },
      subscribe: (targetScope, run) => {
        scope.assertOpen();
        const owner = this.#local(targetScope);
        owner.assertOpen();
        const item = { scope: owner, run, detach: () => { subscriptions.delete(item); } };
        const forget = owner.addCleanup(item.detach);
        item.detach = () => { forget(); subscriptions.delete(item); };
        subscriptions.add(item);
        return item.detach;
      },
    };
  }

  start(): void {
    this.#assertLive();
    if (this.#state === 'running') return;
    if (this.#executing || this.#installing || this.#finishing) throw new RuntimeError('state', 'Cannot start inside a callback');
    this.#state = 'running';
    this.#lastMs = undefined;
    const epoch = ++this.#epoch;
    try { this.#request(epoch); }
    catch (error) {
      this.stop();
      throw new RuntimeError('state', 'Unable to schedule a frame', {}, error);
    }
  }

  #request(epoch: number) {
    this.#raf = this.#driver.request(now => {
      if (this.#state !== 'running' || this.#epoch !== epoch) return;
      this.#raf = undefined;
      try {
        if (!Number.isFinite(now)) throw new RuntimeError('time', 'Invalid frame timestamp');
        const dt = this.#lastMs === undefined ? 0 : (now - this.#lastMs) / 1000;
        this.#lastMs = now;
        this.#execute(dt);
        if (this.#state === 'running' && this.#epoch === epoch) this.#request(epoch);
      } catch (error) {
        if (this.#state === 'running') {
          this.stop();
          this.report(error instanceof RuntimeError ? error : new RuntimeError('state', 'Frame driver failed', {}, error));
        }
      }
    });
  }

  stop(): void {
    if (this.#state !== 'running') return;
    this.#state = 'stopped';
    this.#epoch++;
    this.#lastMs = undefined;
    if (this.#raf !== undefined) this.#driver.cancel(this.#raf);
    this.#raf = undefined;
  }

  step(frameDeltaSeconds: number): void {
    if (this.#state !== 'stopped' || this.#executing || this.#installing || this.#finishing) {
      throw new RuntimeError('state', 'Manual step requires a stopped app outside callbacks');
    }
    this.#execute(frameDeltaSeconds);
  }

  setSimulationPaused(paused: boolean): void {
    this.#assertLive();
    if (paused && !this.#paused) this.#accumulator = 0;
    this.#paused = paused;
  }

  #invoke(scope: RuntimeScope, label: string, run: () => undefined, phase?: Phase): void {
    try { checkSynchronous(run(), label, scope); }
    catch (error) {
      throw new RuntimeError(error instanceof RuntimeError ? error.code : 'callback', label + ' failed',
        { ...scope.location, phase }, error);
    }
  }

  #drain(queue: ScopedCallback[], label: string, phase?: Phase): void {
    const items = queue.splice(0);
    for (const [index, item] of items.entries()) {
      if (item.scope.closed) continue;
      try { this.#invoke(item.scope, label, item.run, phase); }
      catch (error) {
        // The failed callback is consumed. Other work remains ordered if execution resumes.
        for (let i = items.length - 1; i > index; i--) queue.unshift(items[i]!);
        throw error;
      }
    }
  }

  #context(dt: number): FrameContext {
    return Object.freeze({
      frameIndex: this.#frameIndex, tickIndex: this.#tickIndex, frameDt: dt, fixedDt: this.#fixedDt,
      simulationTime: this.#tickIndex * this.#fixedDt, simulationPaused: this.#paused,
      alpha: this.#paused ? 1 : Math.min(1, this.#accumulator / this.#fixedDt),
    });
  }

  #phase(phase: Phase, dt: number): void {
    const context = this.#context(dt);
    const delivery = [...this.#channels].filter(item => item.phase === phase && !item.scope.closed).map(item => item.snapshot());
    for (const deliver of delivery) deliver(context);
    if (phase === 'collect') this.#drain(this.#completed, 'Task result', phase);
    for (const system of this.#schedule.get(phase)!) {
      if (system.scope.closed) continue;
      try { checkSynchronous(system.run(context), 'System run', system.scope); }
      catch (error) {
        throw new RuntimeError(error instanceof RuntimeError ? error.code : 'system', 'System failed',
          { ...system.scope.location, systemId: system.id, phase }, error);
      }
    }
    if (phase === 'collect' || phase === 'fixed' || phase === 'frame') {
      this.#drain(this.#commands, 'Structural command', phase);
    }
  }

  #execute(input: number): void {
    if (!Number.isFinite(input)) throw new RuntimeError('time', 'Frame duration must be finite');
    const dt = Math.max(0, Math.min(input, this.#maxFrameDt));
    this.#executing = true;
    try {
      this.#boundary = true;
      this.#drain(this.#deferred, 'Deferred operation');
      this.#flushClosures();
      this.#boundary = false;
      this.#phase('collect', dt);
      if (!this.#paused && !this.root.closed) this.#accumulator += dt;
      const wholeSteps = () => Math.floor(this.#accumulator / this.#fixedDt + 1e-10);
      for (let step = 0; step < this.#maxSubSteps && !this.#paused && !this.root.closed && wholeSteps() > 0; step++) {
        this.#accumulator = Math.max(0, this.#accumulator - this.#fixedDt);
        this.#phase('fixed', dt);
        this.#tickIndex++;
      }
      const dropped = wholeSteps() * this.#fixedDt;
      this.#accumulator = Math.max(0, this.#accumulator - dropped);
      this.#discarded += dropped;
      this.#phase('frame', dt);
      this.#phase('extract', dt);
      this.#phase('render', dt);
      this.#phase('retire', dt);
      this.#frameIndex++;
    } catch (error) {
      this.stop();
      const failure = error instanceof RuntimeError ? error : new RuntimeError('callback', 'Frame failed', {}, error);
      this.#flushClosures();
      this.report(failure);
      throw failure;
    } finally {
      this.#boundary = false;
      this.#flushClosures();
      this.#executing = false;
    }
  }

  report(error: RuntimeError): void {
    try { this.#onError(error); } catch (handlerError) { console.error(handlerError); }
  }

  inspectSchedule() {
    const result = {} as Record<Phase, ReturnType<App['inspectSchedule']>[Phase]>;
    for (const phase of phases) result[phase] = this.#schedule.get(phase)!.filter(item => !item.scope.closed).map(item =>
      ({ ...item.scope.location, systemId: item.id, phase, ref: item.ref }));
    return result;
  }

  inspectModules() {
    return [...this.#modules.values()].filter(item => !item.scope.closed).map(item =>
      ({ id: item.id, scopeId: item.scope.id, handle: item.handle, requires: item.requires }));
  }

  dispose(): void {
    if (this.#state === 'disposed') return;
    this.stop();
    this.#state = 'disposed';
    this.close(this.root);
  }
}
