export interface ViewerFailedInitializationCleanup {
  invalidatePipelines(): void;
  releaseSpecular(): void;
  releasePostprocess(): void;
  retireCsm(): Promise<unknown>;
  retireCore(fence: Promise<unknown>): Promise<unknown>;
  destroyDevice(): void;
}

/** Detach failed initialization state before retiring its GPU dependencies. */
export async function cleanupViewerFailedInitialization(context: ViewerFailedInitializationCleanup): Promise<void> {
  for (const release of [context.invalidatePipelines, context.releaseSpecular, context.releasePostprocess]) {
    try { release(); } catch { /* Continue independent cleanup. */ }
  }
  let csm: Promise<unknown>;
  try { csm = Promise.resolve(context.retireCsm()); } catch { csm = Promise.resolve(); }
  let core: Promise<unknown>;
  try { core = Promise.resolve(context.retireCore(csm)); } catch { core = Promise.resolve(); }
  await Promise.allSettled([csm, core]);
  try { context.destroyDevice(); } catch { /* Device may already be lost. */ }
}

/** Coordinates async device adoption and frame scheduling during viewer teardown. */
export function createViewerLifetime(requestFrame: (callback: FrameRequestCallback) => number) {
  let closing = false;
  return {
    get closing() { return closing; },
    close(): void { closing = true; },
    schedule(callback: FrameRequestCallback): number | undefined {
      return closing ? undefined : requestFrame(callback);
    },
    adopt<T extends { destroy(): void }>(candidate: T): T | undefined {
      if (!closing) return candidate;
      candidate.destroy();
      return undefined;
    },
  };
}
