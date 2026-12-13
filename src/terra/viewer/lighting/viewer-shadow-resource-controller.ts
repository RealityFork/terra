/**
 * Testable lifetime coordinator for viewer-owned shadow resources.
 *
 * The controller does not allocate GPU objects. Callers inject an allocator and
 * disposer so stale asynchronous candidates can be discarded before publication.
 */
export interface ViewerShadowRequestToken {
  readonly generation: number;
}

export class ViewerShadowResourceController<T> {
  private generation = 0;
  private currentResource: T | undefined;
  private currentlyEnabled = false;
  private permanentlyDisposed = false;

  constructor(private readonly disposeResource: (resource: T) => void) {}

  get activeResource(): T | undefined {
    return this.currentResource;
  }

  get enabled(): boolean {
    return this.currentlyEnabled && this.currentResource !== undefined && !this.permanentlyDisposed;
  }

  get disposed(): boolean {
    return this.permanentlyDisposed;
  }

  /** Starts a newer scene preparation and releases resources owned by the old scene. */
  beginRequest(): ViewerShadowRequestToken {
    this.assertLive();
    this.generation += 1;
    this.currentlyEnabled = false;
    this.releaseCurrent();
    return Object.freeze({ generation: this.generation });
  }

  /**
   * Allocates asynchronously and publishes only if its token still names the
   * latest request. A stale candidate is disposed exactly once and never exposed.
   */
  async prepare(
    token: ViewerShadowRequestToken,
    allocate: () => Promise<T>,
  ): Promise<T | undefined> {
    if (!this.isCurrent(token)) return undefined;

    let candidate: T;
    try {
      candidate = await allocate();
    } catch (error) {
      if (this.isCurrent(token)) throw error;
      return undefined;
    }

    if (!this.isCurrent(token)) {
      // An allocator may return a shared/cached resource. Never dispose an
      // object that is still published as the retained active resource.
      if (candidate !== this.currentResource) this.disposeSafely(candidate);
      return undefined;
    }

    // Re-preparation may resolve to the same cached resource. Releasing the
    // current slot first would destroy the object we are about to republish.
    if (candidate === this.currentResource) {
      this.currentlyEnabled = false;
      return candidate;
    }

    this.releaseCurrent();
    this.currentResource = candidate;
    this.currentlyEnabled = false;
    return candidate;
  }

  /** Enables an already prepared resource. Returns false while no resource is active. */
  enable(): boolean {
    if (this.permanentlyDisposed || this.currentResource === undefined) return false;
    this.currentlyEnabled = true;
    return true;
  }

  /**
   * Disables immediately and invalidates pending preparation. An already
   * published resource remains available for a later enable.
   */
  disable(): void {
    if (this.permanentlyDisposed) return;
    this.currentlyEnabled = false;
    this.generation += 1;
  }

  /** Invalidates pending candidates and releases the active resource, but permits reuse. */
  invalidate(): void {
    if (this.permanentlyDisposed) return;
    this.generation += 1;
    this.currentlyEnabled = false;
    this.releaseCurrent();
  }

  /** Terminal cleanup, suitable for device loss and viewer teardown. Idempotent. */
  dispose(): void {
    if (this.permanentlyDisposed) return;
    this.generation += 1;
    this.currentlyEnabled = false;
    this.permanentlyDisposed = true;
    this.releaseCurrent();
  }

  private isCurrent(token: ViewerShadowRequestToken): boolean {
    return !this.permanentlyDisposed && token.generation === this.generation;
  }

  private assertLive(): void {
    if (this.permanentlyDisposed) throw new Error('Viewer shadow resource controller is disposed.');
  }

  private releaseCurrent(): void {
    const resource = this.currentResource;
    this.currentResource = undefined;
    if (resource !== undefined) this.disposeSafely(resource);
  }

  private disposeSafely(resource: T): void {
    try {
      this.disposeResource(resource);
    } catch {
      // Keep state invalidation and subsequent resource cleanup reliable.
    }
  }
}
