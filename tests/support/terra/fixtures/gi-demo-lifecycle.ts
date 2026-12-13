export type TerraDemoLifecycleState = 'initializing' | 'ready' | 'stopped';
export type TerraDemoDisposer = () => void | Promise<void>;

export class TerraDemoLifecycleError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraDemoLifecycleError';
  }
}

/**
 * Owns the terminal state shared by setup rollback, pagehide, runtime failure,
 * and device loss. Device loss during initialization marks the session stopped;
 * the setup catch performs cleanup after any in-flight resource factory returns.
 */
export interface TerraDemoLifecycle {
  readonly state: TerraDemoLifecycleState;
  readonly stopped: boolean;
  markReady(): void;
  /** Idempotently runs registered teardown once and returns the same promise. */
  dispose(): Promise<void>;
  /** Stops immediately; only starts teardown itself after setup reached ready. */
  notifyDeviceLost(): Promise<void>;
  /** Stops on pagehide; defers teardown until setup unwinds if still initializing. */
  notifyPageHidden(): Promise<void>;
}

/** Fail an async setup continuation after pagehide or another terminal event. */
export function assertTerraDemoSetupActive(lifecycle: TerraDemoLifecycle): void {
  if (lifecycle.stopped) throw new TerraDemoLifecycleError('demo setup was interrupted');
}

/** Registers pagehide before invoking async setup, so deferred startup cannot miss teardown intent. */
export function startTerraDemoWithPagehide<T>(
  target: EventTarget,
  onPageHidden: () => void,
  start: () => Promise<T>,
): Promise<T> {
  target.addEventListener('pagehide', onPageHidden, { once: true });
  return start();
}

export function disposeTerraDemoResources(disposers: readonly TerraDemoDisposer[]): Promise<void> {
  return (async () => {
    const failures: unknown[] = [];
    for (const dispose of disposers) {
      try { await dispose(); } catch (error) { failures.push(error); }
    }
    if (failures.length === 1) throw failures[0];
    if (failures.length > 1) {
      throw new AggregateError(failures, 'Multiple Terra demo resources failed to dispose');
    }
  })();
}

export function createTerraDemoLifecycle(
  disposeResources: () => void | Promise<void>,
): TerraDemoLifecycle {
  let state: TerraDemoLifecycleState = 'initializing';
  let disposePromise: Promise<void> | undefined;

  const dispose = (): Promise<void> => {
    if (disposePromise) return disposePromise;
    state = 'stopped';
    disposePromise = Promise.resolve().then(disposeResources);
    return disposePromise;
  };

  return {
    get state() { return state; },
    get stopped() { return state === 'stopped'; },
    markReady(): void {
      if (state !== 'initializing') {
        throw new TerraDemoLifecycleError('cannot mark a stopped or ready demo as ready');
      }
      state = 'ready';
    },
    dispose,
    notifyDeviceLost(): Promise<void> {
      if (state === 'stopped') return disposePromise ?? Promise.resolve();
      const wasReady = state === 'ready';
      state = 'stopped';
      return wasReady ? dispose() : Promise.resolve();
    },
    notifyPageHidden(): Promise<void> {
      if (state === 'stopped') return disposePromise ?? Promise.resolve();
      const wasReady = state === 'ready';
      state = 'stopped';
      return wasReady ? dispose() : Promise.resolve();
    },
  };
}
