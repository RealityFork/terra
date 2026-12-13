export interface TerraPatchGiGlbResourceController<T> {
  readonly current: T | undefined;
  resize(width: number, height: number): Promise<T | undefined>;
  invalidatePending(): void;
  dispose(): void;
}

/**
 * Owns one size-dependent GPU resource. Replacement is transactional: the last
 * successful target stays current if allocation fails; stale async candidates
 * are destroyed instead of becoming active; dispose prevents late resurrection.
 */
export function createTerraPatchGiGlbResourceController<T>(options: {
  readonly create: (width: number, height: number) => Promise<T>;
  readonly destroy: (resource: T) => void;
}): TerraPatchGiGlbResourceController<T> {
  let current: T | undefined;
  let currentWidth = 0;
  let currentHeight = 0;
  let generation = 0;
  let disposed = false;

  const destroySafely = (resource: T): void => {
    try { options.destroy(resource); } catch { /* best-effort cleanup */ }
  };

  return {
    get current() { return current; },
    async resize(width, height): Promise<T | undefined> {
      if (!Number.isSafeInteger(width) || width <= 0 || !Number.isSafeInteger(height) || height <= 0) {
        throw new Error('resource dimensions must be positive safe integers');
      }
      if (disposed) throw new Error('resource controller is disposed');
      // Every request invalidates older pending sizes, including a request to keep the current size.
      const request = ++generation;
      if (current && currentWidth === width && currentHeight === height) return current;
      let candidate: T;
      try {
        candidate = await options.create(width, height);
      } catch (error) {
        // Keep current untouched on allocation/validation/OOM failure.
        throw error;
      }
      if (disposed || request !== generation) {
        destroySafely(candidate);
        return undefined;
      }
      const previous = current;
      current = candidate;
      currentWidth = width;
      currentHeight = height;
      if (previous !== undefined) destroySafely(previous);
      return candidate;
    },
    invalidatePending(): void {
      if (disposed) return;
      generation += 1;
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      generation += 1;
      const previous = current;
      current = undefined;
      currentWidth = 0;
      currentHeight = 0;
      if (previous !== undefined) destroySafely(previous);
    },
  };
}

export interface TerraPatchGiGlbRenderScheduler {
  request(): void;
  dispose(): void;
}

/**
 * Coalesces quick UI/scene updates into serial render requests. The currently
 * running callback may finish, then at most one latest-state rerender is made;
 * callbacks never overlap and dispose prevents any subsequent callback.
 */
export function createTerraPatchGiGlbRenderScheduler(
  renderLatest: () => Promise<void>,
  onError: (error: unknown) => void,
): TerraPatchGiGlbRenderScheduler {
  let running = false;
  let pending = false;
  let disposed = false;

  const pump = async (): Promise<void> => {
    if (running || disposed) return;
    running = true;
    try {
      while (pending && !disposed) {
        pending = false;
        try {
          await renderLatest();
        } catch (error) {
          if (!disposed) onError(error);
          pending = false;
          break;
        }
      }
    } finally {
      running = false;
      // A request can arrive on the final microtask as the previous loop exits.
      if (pending && !disposed) void pump();
    }
  };

  return {
    request(): void {
      if (disposed) return;
      pending = true;
      void pump();
    },
    dispose(): void {
      disposed = true;
      pending = false;
    },
  };
}
