import { RuntimeError, type Scope, type TaskDefinition, type TaskHandle } from './types.ts';

export interface ScopeHost {
  close(scope: RuntimeScope): void;
  collect(scope: RuntimeScope, callback: () => undefined): void;
  cleanup(scope: RuntimeScope, callback: () => void): void;
  claim(value: unknown, scope: RuntimeScope): () => void;
  report(error: RuntimeError): void;
}

export function checkSynchronous(value: unknown, label: string, scope: RuntimeScope): void {
  if (value === undefined) return;
  // Observe accidental promises before reporting a contract violation.
  if (value && typeof (value as PromiseLike<unknown>).then === 'function') void Promise.resolve(value).catch(() => {});
  throw new RuntimeError('synchronous-contract', label + ' must return undefined', scope.location);
}

export class RuntimeScope implements Scope {
  readonly controller = new AbortController();
  readonly children = new Set<RuntimeScope>();
  readonly #cleanups = new Set<() => void>();
  readonly #keyed = new Map<string, TaskHandle>();
  #owned = 0;
  #tasks = 0;
  #closed = false;
  #detach?: () => void;

  constructor(readonly host: ScopeHost, readonly id: string, readonly parent?: RuntimeScope, readonly moduleId?: string) {
    if (parent) {
      parent.children.add(this);
      const unlink = parent.addCleanup(() => this.finish());
      this.#detach = () => { unlink(); parent.children.delete(this); };
    }
  }

  get signal() { return this.controller.signal; }
  get closed() { return this.#closed; }
  get location() { return { scopeId: this.id, moduleId: this.moduleId }; }

  assertOpen() {
    if (this.closed) throw new RuntimeError('scope', 'Scope is closed', this.location);
  }

  child(name: string): Scope {
    this.assertOpen();
    if (!name.trim()) throw new RuntimeError('scope', 'Scope requires a name', this.location);
    return new RuntimeScope(this.host, this.id + '/' + name, this, this.moduleId);
  }

  addCleanup(callback: () => void): () => void {
    this.assertOpen();
    this.#cleanups.add(callback);
    return () => { this.#cleanups.delete(callback); };
  }

  own<T>(value: T, release: (value: T) => void): T {
    this.assertOpen();
    const unclaim = this.host.claim(value, this);
    this.#owned++;
    this.addCleanup(() => {
      this.#owned--;
      unclaim();
      return release(value);
    });
    return value;
  }

  task<T>(definition: TaskDefinition<T>): TaskHandle {
    this.assertOpen();
    const key = definition.key;
    if (key !== undefined) this.#keyed.get(key)?.cancel();
    this.assertOpen();
    const controller = new AbortController();
    let current = true;
    let held: { value: T; unclaim: () => void } | undefined;
    this.#tasks++;
    const handle: TaskHandle = Object.freeze({ signal: controller.signal, cancel: () => {
      if (!current) return;
      current = false;
      unlink();
      this.#tasks--;
      if (key !== undefined && this.#keyed.get(key) === handle) this.#keyed.delete(key);
      controller.abort();
      const result = held;
      held = undefined;
      if (result) this.host.cleanup(this, () => {
        result.unclaim();
        return definition.release(result.value);
      });
    } });
    const unlink = this.addCleanup(handle.cancel);
    if (key !== undefined) this.#keyed.set(key, handle);
    void Promise.resolve().then(async () => {
      if (!current || this.closed) return;
      let value: T;
      try {
        value = await definition.run(controller.signal);
      } catch (error) {
        if (current && !this.closed) this.host.collect(this, () => {
          if (!current) return undefined;
          handle.cancel();
          if (definition.onError) checkSynchronous(definition.onError(error), 'Task onError', this);
          else this.host.report(new RuntimeError('task', 'Background task failed', this.location, error));
          return undefined;
        });
        return;
      }
      let unclaim: () => void;
      try { unclaim = this.host.claim(value, this); }
      catch (error) {
        handle.cancel();
        this.host.report(error as RuntimeError);
        return;
      }
      if (!current || this.closed) {
        this.host.cleanup(this, () => {
          unclaim();
          return definition.release(value);
        });
        return;
      }
      held = { value, unclaim };
      this.host.collect(this, () => {
        if (current) {
          try { checkSynchronous(definition.apply(value), 'Task apply', this); }
          catch (error) { handle.cancel(); throw error; }
        }
        return undefined;
      });
    });
    // Closing a scope cancels pending work immediately. Disposal still waits for a safe boundary.
    if (this.signal.aborted) controller.abort();
    else {
      const abort = () => controller.abort();
      this.signal.addEventListener('abort', abort, { once: true });
      const disconnect = () => this.signal.removeEventListener('abort', abort);
      // The listener also leaves as soon as a replaceable task is cancelled.
      controller.signal.addEventListener('abort', disconnect, { once: true });
    }
    return handle;
  }

  inspectResources() { return { owned: this.#owned, tasks: this.#tasks, children: this.children.size }; }

  dispose() { this.host.close(this); }

  markClosed(scopes: RuntimeScope[]) {
    if (this.#closed) return;
    this.#closed = true;
    scopes.push(this);
    for (const child of this.children) child.markClosed(scopes);
  }

  finish() {
    this.#detach?.();
    this.#detach = undefined;
    for (const cleanup of [...this.#cleanups].reverse()) {
      this.#cleanups.delete(cleanup);
      this.host.cleanup(this, cleanup);
    }
  }
}
